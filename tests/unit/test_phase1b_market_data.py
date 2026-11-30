from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from email.message import Message
from io import BytesIO
from urllib.parse import parse_qs, urlsplit
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alpha_engine.data.ingestion import Window, prices_ingestor, run_targets
from alpha_engine.data.models import Source
from alpha_engine.data.providers.market_history import ADJUSTMENT, MarketHistoryProvider, parse_history, validate_headers, validate_window
from alpha_engine.data.providers.transport import Counters, ProviderError
from scripts.validate_marketparquet import SCHEMA, inspect_day

START = date(2025, 7, 1)
END = date(2025, 7, 4)
SOURCE = Source("market_history", "https://getmarkethistory.com/api/v1/bars/stocks/us/DEMO/1d?start=2025-07-01",
                datetime(2026, 11, 25, tzinfo=timezone.utc), "fixture")


def bar(day=START, *, close=10.0, symbol_id=42, is_gap=False):
    return {"symbol": "DEMO", "symbol_id": symbol_id, "timestamp": f"{day}T04:00:00Z", "open": 10.0,
            "high": 13.0, "low": 9.0, "close": close, "volume": 1200, "is_gap": is_gap, "gap_fill_method": None}


def payload(*rows, cursor=None):
    return json.dumps({"bars": rows, "count": len(rows), "next_cursor": cursor}).encode()


def test_market_history_parses_dates_and_excludes_provider_placeholder():
    result = parse_history(payload(bar(close=None), bar(date(2025, 7, 2), is_gap=True)), SOURCE, "DEMO", START, END)
    assert result.provider_identifier == "42" and result.excluded_gap_rows == 1
    assert result.actions_complete is None and result.actions == []
    assert result.prices[0].session == START and result.prices[0].adjustment == ADJUSTMENT
    assert result.prices[0].adj_close is None and result.prices[0].close is None


@pytest.mark.parametrize("row", [dict(bar(), symbol="OTHER"), dict(bar(), timestamp="2025-07-01T04:00:00"),
                                 dict(bar(), timestamp="2025-07-01T05:00:00Z"), dict(bar(), is_gap=None),
                                 dict(bar(), timestamp="2025-07-04T04:00:00Z")])
def test_market_history_rejects_inconsistent_fields(row):
    with pytest.raises(ProviderError, match="DEMO") as caught:
        parse_history(payload(row), SOURCE, "DEMO", START, END)
    assert caught.value.code == "invalid_market_history_payload"


def test_market_history_detects_identity_changes_and_pagination():
    with pytest.raises(ProviderError, match="Multiple symbol IDs"):
        parse_history(payload(bar(), bar(date(2025, 7, 2), symbol_id=43)), SOURCE, "DEMO", START, END)
    with pytest.raises(ProviderError, match="paginated"):
        parse_history(payload(bar(), cursor="not-complete"), SOURCE, "DEMO", START, END)


def test_market_history_checks_feed_and_session_headers():
    headers = Message()
    headers["x-feed"] = "consolidated"
    headers["x-session"] = "America/New_York 00:00"
    validate_headers(headers)
    headers["x-next-cursor"] = "cursor"
    with pytest.raises(ProviderError, match="paginated"):
        validate_headers(headers)
    del headers["x-next-cursor"]
    headers.replace_header("x-feed", "iex")
    with pytest.raises(ProviderError, match="consolidated") as caught:
        validate_headers(headers)
    assert caught.value.stop


def test_market_history_rejects_dates_outside_free_preview(monkeypatch):
    monkeypatch.setattr("alpha_engine.data.providers.market_history.market_today", lambda: date(2026, 11, 25))
    with pytest.raises(ProviderError, match="2024-11-26"):
        validate_window(date(2024, 11, 25), END)
    validate_window(START, END)


def test_market_history_ingests_overlapping_dates_and_rejects_identity_conflict(store, security, monkeypatch):
    monkeypatch.setattr("alpha_engine.data.providers.market_history.market_today", lambda: date(2026, 11, 25))
    july2, july3 = date(2025, 7, 2), date(2025, 7, 3)
    data = iter([(payload(bar(), bar(july2)), SOURCE),
                 (payload(bar(july2, close=11), bar(july3)), replace(SOURCE, retrieved_at=SOURCE.retrieved_at + timedelta(seconds=31))),
                 (payload(bar(july3, symbol_id=99)), SOURCE)])
    queries = []

    class Client:
        def get(self, url):
            queries.append(parse_qs(urlsplit(url).query))
            return next(data)

    with store.transaction():
        store.save_securities([security])
    ingest = prices_ingestor(store, MarketHistoryProvider(Client()), [security])
    args = (store, "daily_prices", "market_history", [security.security_id])
    first = Window(START, july3)
    assert run_targets(*args, first, ingest, Counters())["succeeded"] == 1
    assert run_targets(*args, first, ingest, Counters())["skipped"] == 1
    assert run_targets(*args, Window(START, END), ingest, Counters(), incremental=True, overlap_days=1)["succeeded"] == 1
    assert run_targets(*args, Window(july3, END), ingest, Counters())["failed"] == 1
    assert [(q["start"][0], q["end"][0]) for q in queries] == [
        ("2025-07-01", "2025-07-02"), ("2025-07-02", "2025-07-03"), ("2025-07-03", "2025-07-03"),
    ]
    assert store.db.execute("SELECT session, close FROM daily_prices ORDER BY session").fetchall() == [(START, 10), (july2, 11), (july3, 10)]
    assert store.db.execute("SELECT count(*) FROM market_revisions").fetchone() == (1,)
    assert store.db.execute("SELECT identifier FROM security_identifiers WHERE scheme='market_history:symbol_id'").fetchone() == ("42",)


def daily_parquet(*rows):
    output = BytesIO()
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), output)
    return output.getvalue()


def test_marketparquet_sample_reports_duplicates_nulls_and_invalid_bars():
    row = {"date": START, "asset_type": "ETF", "symbol": "SPY", "open": 11.0, "high": 10.0,
           "low": 9.0, "close": 10.0, "volume": -9.0}
    _, metrics = inspect_day(daily_parquet(row, dict(row, close=None, volume=None)), "etf", START)
    assert metrics["rows"] == 2 and metrics["unique_symbols"] == 1 and metrics["rows_with_duplicate_keys"] == 2
    assert metrics["invalid_ohlc_rows"] == 2 and metrics["invalid_volume_rows"] == 1
    assert metrics["nulls"]["close"] == 1 and metrics["benchmarks_present"] == ["SPY"]
    with pytest.raises(ProviderError, match="asset class"):
        inspect_day(daily_parquet(row), "stock", START)


def test_marketparquet_sample_rejects_non_parquet():
    with pytest.raises(ProviderError) as caught:
        inspect_day(b"not parquet", "stock", START)
    assert caught.value.code == "invalid_parquet"


def test_marketparquet_follows_only_documented_https_delivery():
    from urllib.request import Request
    from alpha_engine.data.providers.transport import RequestBudget
    from scripts.validate_marketparquet import PublicDownloadRedirect

    budget = RequestBudget(rate=1, limit=2)
    handler = PublicDownloadRedirect(budget)
    request = Request("https://marketparquet.com/api/data/download/stock_daily/sample")
    for url in ("https://marketparquet.com/login", "http://storage.r2.cloudflarestorage.com/sample", "https://unknown.test/sample"):
        assert handler.redirect_request(request, None, 302, "Found", {}, url) is None
    redirect = handler.redirect_request(request, None, 302, "Found", {}, "https://storage.r2.cloudflarestorage.com/sample")
    assert redirect.host == "storage.r2.cloudflarestorage.com" and budget.counters.requests == 1
