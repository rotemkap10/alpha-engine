from dataclasses import dataclass, replace
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo
from typing import Callable
import json
import re

import polars as pl

from alpha_engine.config import HttpSettings
from alpha_engine.data.models import Action, MarketBatch, Price, Security, Source, utc_now
from alpha_engine.data.providers.transport import DiskCache, ProviderError, RequestBudget, retry

NAME = "yahoo"
ADJUSTMENT = "yahoo_split_adjusted_ohlc_dividend_and_split_adjusted_close"


@dataclass(frozen=True)
class HttpObservation:
    at: datetime
    method: str
    host: str
    path: str
    status: int | None
    response_bytes: int
    retry_after: str | None = None
    body_signals_rate_limit: bool = False
    transport_error: str | None = None


def classify_http_response(method, url, response):
    location = urlsplit(url)
    retry_after = response.headers.get("Retry-After")
    if retry_after and not re.fullmatch(r"[A-Za-z0-9 :,\-]{1,80}", retry_after):
        retry_after = None
    if retry_after and not retry_after.isdigit():
        try:
            parsedate_to_datetime(retry_after)
        except (TypeError, ValueError, OverflowError):
            retry_after = None
    return HttpObservation(utc_now(), method, location.hostname, location.path, response.status_code,
                           len(response.content), retry_after,
                           len(response.content) <= 1024 and b"too many requests" in response.content.lower())


def normalize_chart(body: bytes, source: Source, start: date, end: date) -> MarketBatch:
    try:
        chart = json.loads(body)["chart"]
        if chart["error"]:
            error = chart["error"]
            code = str(error.get("code", "")).lower()
            if code in {"unauthorized", "forbidden", "too many requests", "429"}:
                raise ProviderError("yahoo_chart_access", str(error), stop=True)
            raise ProviderError("yahoo_chart_error", str(error))
        chart = chart["result"][0]
        meta = chart["meta"]
        timestamps = chart.get("timestamp") or []
        zone = ZoneInfo(meta["exchangeTimezoneName"])
        currency = meta.get("currency")
        quote = chart["indicators"]["quote"][0]
        adjusted = (chart["indicators"].get("adjclose") or [{}])[0].get("adjclose")
        fields = {name: quote.get(name) for name in ("open", "high", "low", "close", "volume")}
        fields["adj_close"] = adjusted
        columns = {name: values if values is not None else [None] * len(timestamps) for name, values in fields.items()}
        prices = pl.DataFrame(
            {"session": [datetime.fromtimestamp(ts, zone).date() for ts in timestamps], **columns},
            schema={"session": pl.Date, **dict.fromkeys(fields, pl.Float64)},
            strict=False,
        ).filter(pl.col("session").is_between(start, end, closed="left"))
        rows = [Price(*row, currency, ADJUSTMENT) for row in prices.iter_rows()]
        events = chart.get("events", {})
        actions = []
        for key, kind in (("dividends", "dividend"), ("splits", "split"), ("capitalGains", "capital_gain")):
            for event in events.get(key, {}).values():
                day = datetime.fromtimestamp(event["date"], zone).date()
                if start <= day < end:
                    if kind == "split":
                        numerator, denominator = event["numerator"], event["denominator"]
                        amount = numerator / denominator if denominator else float("nan")
                        actions.append(Action(day, kind, float(amount), split_numerator=numerator, split_denominator=denominator))
                    else:
                        actions.append(Action(day, kind, float(event["amount"]), currency))
        return MarketBatch(rows, actions, replace(source, payload_sha256=sha256(body).hexdigest()))
    except (KeyError, IndexError, ValueError, TypeError, AttributeError, ArithmeticError, pl.exceptions.PolarsError) as error:
        raise ProviderError("invalid_payload", f"Invalid Yahoo daily chart: {error}") from error


class YahooFinanceProvider:
    name = NAME

    def __init__(self, authorized: bool, settings: HttpSettings, budget: RequestBudget,
                 cache: DiskCache, state_dir: Path, *, refresh: bool = False,
                 observe_http: Callable[[HttpObservation], None] | None = None):
        if not authorized:
            raise ProviderError("yahoo_permission_missing", "Automated Yahoo access requires express permission. Set ALPHA_YAHOO_AUTHORIZED=1 only if you have it", stop=True)
        try:
            import yfinance as yf
            from curl_cffi.requests import Session, RequestsError
        except ImportError as error:
            raise ProviderError("yahoo_dependency_missing", "Install the project with the yahoo extra", stop=True) from error

        class CappedSession(Session):
            chart: tuple[str, bytes] | None = None

            def request(self, method, url, **kwargs):
                budget.before_request()
                kwargs["timeout"] = settings.timeout
                kwargs["allow_redirects"] = False
                try:
                    response = super().request(method, url, **kwargs)
                except RequestsError as error:
                    budget.counters.failed_requests += 1
                    if observe_http:
                        location = urlsplit(url)
                        observe_http(HttpObservation(utc_now(), method, location.hostname, location.path, None, 0,
                                                     transport_error=type(error).__name__))
                    raise ProviderError("connection", str(error), retry=True) from error
                if observe_http:
                    observe_http(classify_http_response(method, url, response))
                budget.counters.download_bytes += len(response.content)
                if response.status_code >= 300:
                    budget.counters.failed_requests += 1
                budget.check_status(response.status_code, response.headers.get("Retry-After"))
                if 300 <= response.status_code < 400:
                    budget.halt("provider_redirect", f"Yahoo returned redirect HTTP {response.status_code}")
                params = kwargs.get("params") or {}
                if response.ok and urlsplit(url).path.startswith("/v8/finance/chart/") and "period1" in params:
                    self.chart = (url, response.content)
                return response

        state_dir.mkdir(parents=True, exist_ok=True)
        yf.set_tz_cache_location(str(state_dir))
        self.yf = yf
        self.session = CappedSession()
        self.settings = settings
        self.budget = budget
        self.cache = cache
        self.refresh = refresh
        self.chart_responses: dict[tuple, tuple[str, bytes]] = {}

    def close(self) -> None:
        self.session.close()

    def history(self, security: Security, start: date, end: date) -> MarketBatch:
        self.budget.check()
        symbol = security.yahoo_symbol
        if not symbol:
            raise ProviderError("missing_yahoo_mapping", f"No Yahoo symbol mapping for {security.security_id}")
        key = f"yahoo-chart-v1:{symbol}:{start}:{end}"
        cached = None if self.refresh else self.cache.get(key)
        if cached is not None:
            at, packed = cached
            url, body = packed.split(b"\n", 1)
            return normalize_chart(body, Source(NAME, url.decode(), at), start, end)
        url, body = retry(lambda: self._get_chart(symbol, start, end), self.settings, self.budget)
        at = utc_now()
        batch = normalize_chart(body, Source(NAME, url, at), start, end)
        if batch.prices or batch.actions:
            self.cache.put(key, at, url.encode() + b"\n" + body)
        return batch

    def _get_chart(self, symbol: str, start: date, end: date) -> tuple[str, bytes]:
        # Store the response before yfinance can fill null volume or consolidate rows.
        # yfinance keeps a small process-local response cache for historical ranges.
        key = (symbol, start, end)
        if key in self.chart_responses:
            return self.chart_responses[key]
        self.session.chart = None
        try:
            self.yf.Ticker(symbol, session=self.session).history(
                start=start.isoformat(), end=end.isoformat(), interval="1d", actions=True,
                auto_adjust=False, back_adjust=False, repair=False, keepna=True,
                timeout=self.settings.timeout, raise_errors=True,
            )
        except self.yf.exceptions.YFRateLimitError:
            self.budget.halt("throttled", "yfinance reported too many requests")
        except ProviderError:
            raise
        except (self.yf.exceptions.YFException, KeyError, IndexError, ValueError, TypeError) as error:
            self.budget.check()
            if self.session.chart is None:
                raise ProviderError("yahoo_history_error", f"{type(error).__name__}: {error}") from error
        self.budget.check()
        if self.session.chart is None:
            raise ProviderError("missing_chart", f"yfinance produced no chart for {symbol} in {start} to {end}")
        if len(self.chart_responses) == 64:
            self.chart_responses.pop(next(iter(self.chart_responses)))
        self.chart_responses[key] = self.session.chart
        return self.session.chart
