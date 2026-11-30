"""Licensed keyless US calendar-day bars from Market History."""

from datetime import date, datetime, time, timedelta
from email.message import Message
from urllib.parse import urlencode
from zoneinfo import ZoneInfo
import re

from alpha_engine.config import market_today
from alpha_engine.data.models import MarketBatch, Price, Security, Source
from alpha_engine.data.providers.transport import HttpClient, ProviderError, decode_json

NAME = "market_history"
MAX_REQUEST_RATE = 1 / 31  # Provider allows one dated request per address per 30 seconds.
BASE = "https://getmarkethistory.com/api/v1/bars/stocks/us"
ZONE = ZoneInfo("America/New_York")
ADJUSTMENT = "market_history_unadjusted_ny_calendar_day_all_sessions"


def validate_window(start: date, end: date) -> None:
    today = market_today()
    day = 28 if (today.month, today.day) == (2, 29) else today.day
    earliest = today.replace(year=today.year - 2, day=day) + timedelta(days=1)
    if not earliest <= start < end <= today:
        raise ProviderError("preview_window", f"Market History keyless daily bars require {earliest} <= start < exclusive end <= {today}", stop=True)


def validate_headers(headers: Message) -> None:
    if headers.get("X-Feed") != "consolidated" or headers.get("X-Session") != "America/New_York 00:00":
        raise ProviderError("unexpected_market_history_feed", "Expected consolidated feed and New York midnight buckets", stop=True)
    if headers.get("X-Next-Cursor"):
        raise ProviderError("unexpected_market_history_page", "Keyless daily response was paginated; use a shorter range")


class MarketHistoryProvider:
    name = NAME

    def __init__(self, client: HttpClient):
        self.client = client

    def history(self, security: Security, start: date, end: date) -> MarketBatch:
        validate_window(start, end)
        ticker = security.ticker
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,14}", ticker):
            raise ProviderError("unsupported_market_history_symbol", f"Unsupported US ticker format for {ticker}")
        params = urlencode({"start": start, "end": end - timedelta(days=1), "format": "json",
                            "feed": "consolidated", "tz": ZONE.key})
        body, source = self.client.get(f"{BASE}/{ticker}/1d?{params}")
        return parse_history(body, source, ticker, start, end)


def parse_history(body: bytes, source: Source, ticker: str, start: date, end: date) -> MarketBatch:
    payload = decode_json(body)
    if payload.get("next_cursor"):
        raise ProviderError("unexpected_market_history_page", "Keyless daily response was paginated; use a shorter range")
    try:
        rows = payload["bars"]
        if not isinstance(rows, list) or type(payload["count"]) is not int or payload["count"] != len(rows):
            raise ValueError("Response count does not match its bar array")
        prices = []
        identity = None
        gaps = 0
        for row in rows:
            if row["symbol"] != ticker:
                raise ValueError("A returned symbol differs from the requested ticker")
            if type(row["is_gap"]) is not bool:
                raise ValueError("Unknown gap flag")
            if row["is_gap"] or row.get("gap_fill_method"):
                gaps += 1
                continue
            symbol_id = row["symbol_id"]
            if type(symbol_id) not in (str, int) or not str(symbol_id).strip():
                raise ValueError("Missing symbol ID")
            if identity is not None and identity != str(symbol_id):
                raise ValueError("Multiple symbol IDs occur in the ticker history")
            identity = str(symbol_id)
            ts = datetime.fromisoformat(row["timestamp"])
            if ts.tzinfo is None:
                raise ValueError("Bar timestamp has no timezone")
            local = ts.astimezone(ZONE)
            if local.time() != time(0, 0) or not start <= local.date() < end:
                raise ValueError("Bar timestamp is outside the requested New York daily buckets")
            values = [float(row[key]) if row[key] is not None else None for key in ("open", "high", "low", "close", "volume")]
            prices.append(Price(local.date(), *values, None, "USD", ADJUSTMENT))
    except (KeyError, ValueError, TypeError, ArithmeticError) as error:
        raise ProviderError("invalid_market_history_payload", f"{ticker}: {error}") from error
    return MarketBatch(prices, [], source, actions_complete=None, provider_identifier=identity, excluded_gap_rows=gaps)
