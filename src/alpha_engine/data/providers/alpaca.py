"""Alpaca Basic historical daily SIP provider for private research."""

from datetime import date, datetime, time, timedelta
from itertools import batched
import json
import math
import os
from pathlib import Path
import re
import shlex
from urllib.parse import urlencode
from urllib.request import Request
from zoneinfo import ZoneInfo

from alpha_engine.data.models import MarketBatch, Price, Security, Source
from alpha_engine.data.providers.transport import HttpClient, ProviderError

URL = "https://data.alpaca.markets/v2/stocks/bars"
ZONE = ZoneInfo("America/New_York")
ADJUSTMENT = "alpaca_sip_raw_ny_daily_vendor_volume"
RATE = 2.5  # 150 requests/minute, below Basic's 200/minute.

def read_headers(path: Path) -> dict[str, str]:
    aliases = {
        "APCA-API-KEY-ID": ("ALPACA_API_KEY_ID", "APCA_API_KEY_ID"),
        "APCA-API-SECRET-KEY": ("ALPACA_API_SECRET_KEY", "APCA_API_SECRET_KEY"),
    }
    names = {name for options in aliases.values() for name in options}
    local = {}
    if path.is_file():
        if path.stat().st_mode & 0o077:
            raise ProviderError("unsafe_env_permissions", "Set owner-only permissions on .env")
        for line in path.read_text().splitlines():
            key, separator, value = line.strip().removeprefix("export ").partition("=")
            key = key.strip()
            if separator and key in names:
                try:
                    parts = shlex.split(value, comments=True)
                except ValueError:
                    raise ProviderError("invalid_credentials", "Invalid Alpaca credential quoting") from None
                if len(parts) != 1 or key in local:
                    raise ProviderError("invalid_credentials", "Expected one value per Alpaca credential")
                local[key] = parts[0]
    headers = {}
    for header, options in aliases.items():
        value = next((local[name] for name in options if name in local), None)
        if value is None:
            value = next((os.environ[name] for name in options if name in os.environ), "")
        if not re.fullmatch(r"[!-~]+", value):
            raise ProviderError("invalid_credentials", "Missing or invalid local Alpaca paper credentials")
        headers[header] = value
    return headers


class AlpacaHTTP(HttpClient):
    """Attach credentials only to the fixed historical bars endpoint."""

    def __init__(self, *args, env_file: Path = Path(".env"), **kwargs):
        super().__init__(*args, **kwargs)
        self._headers = read_headers(env_file)

    def _request(self, url: str) -> Request:
        if not url.startswith(f"{URL}?"):
            raise ProviderError("invalid_alpaca_url", "Expected Alpaca's historical bars endpoint", stop=True)
        return Request(url, headers={**self._headers, "User-Agent": self.user_agent, "Accept-Encoding": "identity"})


def parse_bar(row: dict, start: date, end: date) -> Price:
    try:
        timestamp = datetime.fromisoformat(row["t"])
        if timestamp.tzinfo is None:
            raise ValueError("Missing offset")
        local = timestamp.astimezone(ZONE)
        values = [row[field] for field in ("o", "h", "l", "c", "v")]
        if not start <= local.date() < end or local.time() != time.min:
            raise ValueError("Bar outside New York daily window")
        if not all(type(value) in (int, float) and math.isfinite(value) for value in values):
            raise ValueError("Invalid daily value")
        open_, high, low, close, volume = values
        if not 0 < low <= min(open_, close) <= max(open_, close) <= high:
            raise ValueError("Invalid OHLC")
        # daily_prices.volume uses DOUBLE. Integers above this bound could round on persistence.
        if not 0 <= volume <= 2**53 or volume != int(volume):
            raise ValueError("Invalid or inexact volume")
    except (KeyError, TypeError, ValueError, OverflowError):
        raise ProviderError("invalid_alpaca_bar", "Unexpected timestamp or invalid OHLCV in Alpaca payload", stop=True) from None
    return Price(local.date(), open_, high, low, close, volume, None, "USD", ADJUSTMENT)


class AlpacaProvider:
    name = "alpaca"

    def __init__(self, client: HttpClient, securities: list[Security], group_size: int = 32):
        self.client = client
        self.groups = {row.security_id: group for group in batched(securities, group_size) for row in group}
        self.active = None
        self.loaded: dict[str, MarketBatch] = {}

    def history(self, security: Security, start: date, end: date) -> MarketBatch:
        group = self.groups.get(security.security_id, (security,))
        key = (group, start, end)
        if key != self.active:
            self.loaded = self._load(group, start, end)
            self.active = key
        return self.loaded[security.ticker]

    def _load(self, group: tuple[Security, ...], start: date, end: date) -> dict[str, MarketBatch]:
        symbols = {row.ticker for row in group}
        if len(symbols) != len(group) or any(not re.fullmatch(r"[A-Z0-9.\-]{1,20}", symbol) for symbol in symbols):
            raise ProviderError("ambiguous_alpaca_group", "Duplicate or invalid Alpaca ticker in request", stop=True)
        params = dict(symbols=",".join(sorted(symbols)), feed="sip", timeframe="1Day", adjustment="raw",
                      start=start.isoformat(), end=(end-timedelta(days=1)).isoformat(),
                      asof=end.isoformat(), limit=10000)
        prices: dict[str, dict[date, Price]] = {symbol: {} for symbol in symbols}
        origins: dict[str, dict[date, Source]] = {symbol: {} for symbol in symbols}
        tokens = set()
        for _ in range(96):
            try:
                raw, source = self.client.get(f"{URL}?{urlencode(params)}")
                data = json.loads(raw)
            except ProviderError as error:
                raise ProviderError(error.code, "Alpaca historical bars request failed", stop=True) from None
            except ValueError:
                raise ProviderError("invalid_alpaca_payload", "Invalid JSON", stop=True) from None
            if not isinstance(data, dict):
                raise ProviderError("invalid_alpaca_payload", "Unexpected bars response", stop=True)
            bars = data.get("bars")
            if not isinstance(bars, dict) or not bars.keys() <= symbols or "next_page_token" not in data:
                raise ProviderError("invalid_alpaca_payload", "Unexpected bars response", stop=True)
            for symbol, rows in bars.items():
                if not isinstance(rows, list):
                    raise ProviderError("invalid_alpaca_payload", "Unexpected series type", stop=True)
                for row in rows:
                    price = parse_bar(row, start, end)
                    if price.session in prices[symbol]:
                        raise ProviderError("alpaca_duplicate", "Duplicate daily session across pages", stop=True)
                    prices[symbol][price.session] = price
                    origins[symbol][price.session] = source
            token = data["next_page_token"]
            if token is None:
                return {
                    symbol: MarketBatch(list(prices[symbol].values()), [], source, actions_complete=None,
                                        price_sources=origins[symbol])
                    for symbol in symbols
                }
            if not isinstance(token, str) or not token or token in tokens:
                raise ProviderError("alpaca_pagination", "Invalid or repeating pagination cursor", stop=True)
            tokens.add(token)
            params["page_token"] = token
        raise ProviderError("alpaca_pagination", "Page bound reached before download completed", stop=True)
