"""Compare two historical sessions with minute aggregates and exchange auctions."""

from dataclasses import asdict
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode

import exchange_calendars as xcals

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.alpaca import AlpacaHTTP, URL, ZONE
from alpha_engine.data.providers.transport import DiskCache, ProviderError, RequestBudget
from validate_alpaca import regular_check

HOST = "https://data.alpaca.markets"
AUCTIONS = f"{HOST}/v2/stocks/auctions"
ACTIONS = f"{HOST}/v1/corporate-actions"
SYMBOLS = {"AAPL": "Q", "ASO": "Q", "ELF": "N", "MATX": "N", "SPY": "P", "IWM": "P"}
DAYS = (date(2025, 11, 28), date(2026, 11, 23))


class AuditHTTP(AlpacaHTTP):
    def _request(self, url):
        from urllib.request import Request
        if not any(url.startswith(f"{endpoint}?") for endpoint in (URL, AUCTIONS, ACTIONS)):
            raise ProviderError("invalid_alpaca_url", "Unexpected market data endpoint", stop=True)
        return Request(url, headers=self._headers)


def client(limit):
    budget = RequestBudget(.5, limit)
    return AuditHTTP("alpaca", "alpha-engine/0.1 (private research)", HttpSettings(attempts=1),
                      budget, DiskCache(Path(), 0, budget), max_bytes=3 * 1024**2)


def fetch(http, endpoint, **params):
    rows = {}
    sources = []
    for _ in range(4):
        raw, origin = http.get(f"{endpoint}?{urlencode(params)}")
        data = json.loads(raw)
        sources.append(asdict(origin))
        for key, series in next(data[k] for k in ("bars", "auctions", "corporate_actions") if k in data).items():
            rows.setdefault(key, []).extend(series)
        token = data.get("next_page_token")
        if token is None:
            return rows, sources
        if token == params.get("page_token"):
            break
        params["page_token"] = token
    raise ProviderError("audit_page_limit", "Bounded audit pagination exhausted")


def auction_match(day, side, bar_price, rows, listing_exchange):
    relevant = [row for item in rows if item["d"] == str(day) for row in item.get(side, ())]
    local = [row for row in relevant if row["x"] == listing_exchange]
    return {
        "primary_exchange_records": local,
        "primary_price_matches_bar": any(abs(row["p"] - bar_price) < .000001 for row in local),
        "all_venue_auction_records": len(relevant),
    }


def main():
    started = perf_counter()
    http = client(20)
    audit = {"sessions": [], "corporate_actions": {}, "source_pages": []}
    try:
        symbols = ",".join(SYMBOLS)
        calendar = xcals.get_calendar("XNYS")
        for day in DAYS:
            common = dict(symbols=symbols, feed="sip", limit=10000, asof="2026-11-25")
            daily, origins = fetch(http, URL, start=str(day), end=str(day), adjustment="raw", timeframe="1Day", **common)
            audit["source_pages"].extend(origins)
            opened = calendar.session_open(str(day)).to_pydatetime().astimezone(ZONE)
            closed = calendar.session_close(str(day)).to_pydatetime().astimezone(ZONE)
            minutes, origins = fetch(http, URL, start=opened.isoformat(), end=closed.isoformat(),
                                     adjustment="raw", timeframe="1Min", **common)
            audit["source_pages"].extend(origins)
            auctions, origins = fetch(http, AUCTIONS, symbols=symbols, start=str(day), end=str(day), limit=1000)
            audit["source_pages"].extend(origins)
            for symbol, exchange in SYMBOLS.items():
                bar = daily[symbol][0]
                audit["sessions"].append({
                    "symbol": symbol, "date": day, "session_open": opened, "session_close": closed,
                    "daily_research_bar_vs_regular_minutes": regular_check(bar, minutes[symbol], opened, closed),
                    "open_auction": auction_match(day, "o", bar["o"], auctions.get(symbol, ()), exchange),
                    "close_auction": auction_match(day, "c", bar["c"], auctions.get(symbol, ()), exchange),
                })
        actions, origins = fetch(http, ACTIONS, symbols=",".join((*SYMBOLS, "TSLA")), start="2020-08-01",
                                 end="2020-09-30", types="forward_split,reverse_split,cash_dividend",
                                 data_quality="complete", limit=100)
        audit["source_pages"].extend(origins)
        audit["corporate_actions"] = {"window_basis":"provider_process_date", "records_by_type": actions}
    except (ProviderError, KeyError, TypeError, ValueError, StopIteration) as error:
        audit["error"] = getattr(error, "code", "unexpected_audit_schema")

    probe = client(1)
    now = datetime.now(timezone.utc)
    local = now.astimezone(ZONE)
    result = {"requested_at": now, "meaning": "historical endpoint response at audit time; no finalization timestamp"}
    if local.weekday() < 5 and time(9, 45) <= local.time() < time(16):
        end = now - timedelta(minutes=1)
        try:
            fetch(probe, URL, symbols="SPY", feed="sip", adjustment="raw", timeframe="1Min",
                  limit=100, start=(end-timedelta(minutes=2)).isoformat(), end=end.isoformat())
            result["status"] = "returned_recent_data"
        except ProviderError as error:
            result["status"] = error.code
            result["detail"] = str(error)
    else:
        result["status"] = "outside_probe_hours"
    audit["recent_sip_probe"] = result
    audit["resources"] = {**asdict(http.budget.counters), "recent_probe":asdict(probe.budget.counters),
                          "peak_rss_bytes": peak_rss_bytes(), "runtime_seconds": round(perf_counter()-started, 4)}
    Path("data/reports/phase1d_alpaca_sessions.json").write_text(json.dumps(audit, indent=2, default=str)+"\n")
    return 2 if "error" in audit else 0


if __name__ == "__main__":
    raise SystemExit(main())
