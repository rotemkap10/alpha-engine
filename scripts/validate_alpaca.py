"""Run a bounded, read-only Alpaca SIP evaluation and emit aggregate results."""

from dataclasses import asdict
from datetime import date, datetime, time, timedelta
import json
import math
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, build_opener
from zoneinfo import ZoneInfo

import exchange_calendars as xcals

from alpha_engine.config import HttpSettings
from alpha_engine.data.providers.alpaca import read_headers
from alpha_engine.data.calendar import sessions
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, NoRedirect, ProviderError, RequestBudget

ZONE = ZoneInfo("America/New_York")
BAR_URL = "https://data.alpaca.markets/v2/stocks/bars"
BENCHMARKS = ("IWM", "SPY")
REFERENCE = ("AAPL", "AMZN", "TSLA")
CANDIDATES = ("ASO", "CROX", "ELF", "MATX", "MSA", "UFPI")
START = date(2016, 11, 25)
END = date(2026, 11, 25)  # exclusive
FIELDS = ("o", "h", "l", "c", "v")
REFERENCE_FIELDS = ("open", "high", "low", "close", "volume")


class Alpaca:
    def __init__(self, path=Path(".env")):
        self._headers = read_headers(path)
        self.opener = build_opener(NoRedirect())
        self.budget = RequestBudget(2, 26)

    def page(self, params):
        self.budget.before_request()
        try:
            request = Request(f"{BAR_URL}?{urlencode(params)}", headers=self._headers)
            with self.opener.open(request, timeout=20) as response:
                data = response.read(8 * 1024**2 + 1)
            self.budget.counters.download_bytes += len(data)
            if len(data) > 8 * 1024**2:
                raise ProviderError("alpaca_response_size", "Alpaca response exceeded memory bound")
            payload = json.loads(data)
            if not isinstance(payload, dict) or not isinstance(payload.get("bars"), dict):
                raise ProviderError("alpaca_schema", "Unexpected Alpaca response format")
            return payload
        except HTTPError as error:
            self.budget.counters.failed_requests += 1
            with error:
                self.budget.check_status(error.code)  # Never log the response or its headers.
                raise ProviderError("alpaca_http", f"Alpaca HTTP {error.code}") from None
        except (OSError, URLError, ValueError, ProviderError):
            self.budget.counters.failed_requests += 1
            raise ProviderError("alpaca_response", "Connection failure or invalid Alpaca response") from None

    def bars(self, symbols, start, end, *, adjustment="raw", timeframe="1Day"):
        params = dict(symbols=",".join(symbols), start=start, end=end, feed="sip",
                      adjustment=adjustment, timeframe=timeframe, limit=10000, asof=END.isoformat())
        result = {symbol: [] for symbol in symbols}
        tokens = set()
        for _ in range(8):
            page = self.page(params)
            for symbol, rows in page["bars"].items():
                if symbol not in result or not isinstance(rows, list):
                    raise ProviderError("alpaca_schema", "Unexpected symbol or bar series")
                result[symbol].extend(rows)
            token = page.get("next_page_token")
            if not token:
                return result
            if not isinstance(token, str) or token in tokens:
                raise ProviderError("alpaca_page", "Invalid or repeated pagination token")
            tokens.add(token)
            params["page_token"] = token
        raise ProviderError("alpaca_page", "Reached evaluation page bound")


def local_time(row):
    stamp = datetime.fromisoformat(row["t"])
    if stamp.tzinfo is None:
        raise ProviderError("alpaca_timestamp", "Bar timestamp has no offset")
    return stamp.astimezone(ZONE)


def assess_daily(rows, expected):
    expected = tuple(expected)
    expected_set = set(expected)
    days = [local_time(row).date() for row in rows]
    day_set = set(days)
    first, last = (min(days), max(days)) if days else (None, None)
    missing = expected_set - day_set
    return {"rows": len(rows), "first": first, "last": last, "expected_sessions": len(expected),
            "missing_sessions": len(missing),
            "missing_before_first": sum(day < first for day in missing) if first else None,
            "missing_after_last": sum(day > last for day in missing) if last else None,
            "missing_between_first_and_last": sum(first <= day <= last for day in missing) if first else None,
            "off_calendar": len(day_set - expected_set), "duplicate_sessions": len(days)-len(day_set),
            "non_midnight_labels": sum(local_time(row).time() != time(0) for row in rows),
            "invalid_ohlcv": sum(not valid_bar(row) for row in rows)}


def valid_bar(row):
    if any(type(row.get(key)) not in (float, int) or not math.isfinite(row[key]) for key in FIELDS):
        return False
    return 0 < row["l"] <= min(row["o"], row["c"]) <= max(row["o"], row["c"]) <= row["h"] and row["v"] >= 0


def regular_check(daily, rows, opened, closed):
    minute_rows = sorted(((local_time(row), row) for row in rows), key=lambda item: item[0])
    regular = [row for stamp, row in minute_rows if opened <= stamp < closed]
    if (not regular or not valid_bar(daily) or not all(valid_bar(row) for row in rows)
            or len({stamp for stamp, _ in minute_rows}) != len(minute_rows)):
        raise ProviderError("alpaca_session", "Missing or invalid session comparison bars")
    aggregate = {"o": regular[0]["o"], "h": max(row["h"] for row in regular),
                 "l": min(row["l"] for row in regular), "c": regular[-1]["c"],
                 "v": sum(row["v"] for row in regular)}
    boundary = next((row["v"] for stamp, row in minute_rows if stamp == closed), None)
    return {"regular_minutes": len(regular), "expected_minutes": int((closed-opened).total_seconds()/60),
            "daily_minus_regular": {key: round(daily[key]-aggregate[key], 6) for key in FIELDS},
            "daily_volume_excess_pct": round(100*(daily["v"]/aggregate["v"]-1), 4) if aggregate["v"] else None,
            "daily_minus_regular_including_boundary": daily["v"]-aggregate["v"]-boundary if boundary is not None else None,
            "daily_minus_all_sampled_minutes_volume": daily["v"]-sum(row["v"] for row in rows)}


def compare_actions(client):
    actions = {}
    for name, dates in (("split", ("2020-08-28", "2020-08-31")), ("dividend", ("2020-08-06", "2020-08-07"))):
        datasets = [client.bars(("AAPL",), *dates, adjustment=adjustment)["AAPL"] for adjustment in ("raw",name)]
        raw, adjusted = [{local_time(row).date().isoformat(): row for row in rows} for rows in datasets]
        actions[name] = [{"date":day,"close_adjusted_over_raw":round(adjusted[day]["c"]/raw[day]["c"],9),
                          "volume_adjusted_over_raw":round(adjusted[day]["v"]/raw[day]["v"],9)} for day in dates]
    return actions


def compare_reference(daily):
    budget = RequestBudget(1, len(REFERENCE))
    client = HttpClient("eodhd_demo", "alpha-engine/0.1 (market data evaluation)", HttpSettings(attempts=1),
                        budget, DiskCache(Path(), 0, budget), max_bytes=64*1024)
    result = []
    try:
        for symbol in REFERENCE:
            url = f"https://eodhd.com/api/eod/{symbol}.US?api_token=demo&fmt=json&from=2026-11-23&to=2026-11-24"
            raw, _ = client.get(url)
            ours = {local_time(row).date().isoformat():row for row in daily[symbol][-5:]}
            for ref in json.loads(raw):
                if ref["date"] in ours:
                    result.append({"ticker":symbol,"date":ref["date"],"sip_minus_reference":{
                        key:round(ours[ref["date"]][key]-ref[field],6) for key,field in zip(FIELDS,REFERENCE_FIELDS)}})
        return {"results":result,**asdict(budget.counters)}
    except ProviderError as error:
        return {"results":result,"error_code":error.code,**asdict(budget.counters)}


def main():
    report = {"mode":"aggregate_only","feed":"sip","start":START,"end_exclusive":END,
              "raw_rows_retained":0}
    started = perf_counter()
    client = None
    try:
        client = Alpaca()
        expected = sessions(START, END)
        daily = client.bars((*REFERENCE,*CANDIDATES,*BENCHMARKS),START.isoformat(),(END-timedelta(days=1)).isoformat())
        report["daily"] = {symbol:assess_daily(rows,expected) for symbol,rows in daily.items()}
        calendar = xcals.get_calendar("XNYS",start="2025-11-21",end="2026-11-28")
        report["session_comparisons"] = []
        for day,symbols in (("2025-11-28",("AAPL","SPY")),("2026-11-23",("AAPL","CROX","MATX","SPY","IWM"))):
            dt = date.fromisoformat(day)
            minute = client.bars(symbols,datetime.combine(dt,time(4),ZONE).isoformat(),
                                 datetime.combine(dt,time(20),ZONE).isoformat(),timeframe="1Min")
            opened,closed = calendar.session_open(day).to_pydatetime(),calendar.session_close(day).to_pydatetime()
            for symbol in symbols:
                bar = next(row for row in daily[symbol] if local_time(row).date()==dt)
                report["session_comparisons"].append({"date":day,"symbol":symbol,
                    **regular_check(bar,minute[symbol],opened,closed)})
        report["adjustments"] = compare_actions(client)
        report["independent_review"] = compare_reference(daily)
    except ProviderError as error:
        report["error"] = {"code":error.code,"detail":str(error)}
    except (KeyError, ValueError, TypeError, StopIteration, ArithmeticError):
        report["error"] = {"code":"incomplete_evaluation", "detail":"A comparison response was incomplete or malformed"}
    if client is not None:
        report["alpaca_http"] = asdict(client.budget.counters)
    report.update(runtime_seconds=round(perf_counter()-started,4),peak_rss_bytes=peak_rss_bytes())
    print(json.dumps(report,indent=2,default=str))
    return 2 if "error" in report else 0


if __name__ == "__main__":
    raise SystemExit(main())
