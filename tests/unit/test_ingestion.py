from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest

from alpha_engine.data.calendar import sessions
from alpha_engine.data.ingestion import (Outcome, Window, begin_run, filings_ingestor, fundamentals_ingestor,
                                        incremental_window, prices_ingestor, run_targets)
from alpha_engine.data.models import Action, MarketBatch, Price
from alpha_engine.data.providers.sec import SECEdgarProvider, SecBulk
from alpha_engine.data.providers.transport import Counters, ProviderError
from alpha_engine.data.quality import audit, audit_scope, coverage
from alpha_engine.data.storage import Store

START = date(2024, 7, 1)
END = date(2024, 7, 9)


def price(session=START, close=10.0, **changes):
    return replace(Price(session, 10, 12, 8, close, 1000, close, "USD", "known"), **changes)


def test_schema_version_reopen_and_constraints(tmp_path, security):
    with Store(tmp_path) as store:
        assert store.db.execute("SELECT version FROM schema_versions").fetchone() == (1,)
        with store.transaction():
            store.save_securities([security])
    with Store(tmp_path) as store:
        assert store.securities() == [security]
        store.db.execute("INSERT INTO schema_versions VALUES (99, current_timestamp)")
    with pytest.raises(ValueError, match="Unsupported database schema"):
        with Store(tmp_path):
            pytest.fail("Unsupported schema allowed")


def test_market_refresh_and_older_cache_does_not_undo(store, security, market_source):
    first = MarketBatch([price()], [Action(START, "dividend", 0.37, "USD")], market_source)
    dates = [market_source.retrieved_at + timedelta(days=x) for x in (1, 2, 3)]
    unchanged = replace(first, source=replace(market_source, retrieved_at=dates[0]))
    corrected = MarketBatch([price(close=11)], [], replace(market_source, retrieved_at=dates[2]))
    stale = replace(first, source=replace(market_source, retrieved_at=dates[1]))
    for batch in (first, first, unchanged, corrected, stale):
        with store.transaction():
            store.save_market("run", security.security_id, batch, START, END)
    assert store.db.execute("SELECT close, last_seen_at FROM daily_prices").fetchone() == (11, dates[2])
    assert store.db.execute("SELECT count(*) FROM market_revisions").fetchone() == (1,)
    assert store.db.execute("SELECT value FROM corporate_actions").fetchone() == (0.37,)
    assert "missing_from_refresh" in {row["code"] for row in store.query("SELECT code FROM data_quality_issues")}


def test_market_duplicate_policies(store, security, market_source):
    identical = price()
    conflict = price(START + timedelta(days=1))
    batch = MarketBatch([identical, identical, conflict, replace(conflict, close=9)], [], market_source)
    with store.transaction():
        assert store.save_market("run", security.security_id, batch, START, END) == (4, 1)
    assert store.db.execute("SELECT session FROM daily_prices").fetchall() == [(START,)]
    assert store.db.execute("SELECT count(*) FROM data_quality_issues").fetchone() == (3,)


def test_resume_after_throttle_only_retries_incomplete(store):
    visited = []

    def fetch(target, window, run_id):
        visited.append(target)
        if target == "b" and visited.count("b") == 1:
            raise ProviderError("throttled", "HTTP 429", stop=True)
        return Outcome(1)

    window = Window(START, END)
    result = run_targets(store, "demo", "mock", ["a", "b", "c"], window, fetch, Counters())
    assert result["status"] == "paused" and result["pending"] == 1
    result = run_targets(store, "demo", "mock", ["a", "b", "c"], window, fetch, Counters())
    assert result["status"] == "complete" and result["skipped"] == 1
    assert visited == ["a", "b", "b", "c"]


def test_rollback_interruption_and_recovery(store, security):
    def crash(target, window, run_id):
        store.save_securities([security])
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_targets(store, "demo", "mock", ["a"], Window(START, END), crash, Counters())
    assert not store.securities()
    assert store.db.execute("SELECT status FROM ingestion_runs").fetchone() == ("interrupted",)
    old_id = begin_run(store, "demo", "mock", {})
    begin_run(store, "demo", "mock", {})
    assert store.db.execute("SELECT status FROM ingestion_runs WHERE run_id = ?", [old_id]).fetchone() == ("interrupted",)


def test_incremental_preserves_gap_and_uses_overlap():
    oct1, oct10, oct20, oct30 = [date(2024, 10, day) for day in (1, 10, 20, 30)]
    actual = incremental_window([(oct1, oct10), (oct20, oct30)], Window(oct1, oct30), 3)
    assert actual == Window(date(2024, 10, 7), oct30)
    assert incremental_window([(oct20, oct30)], Window(oct1, oct30), 3) == Window(oct1, oct30)


def test_price_entry_point_incremental_and_idempotent(store, security, market_source):
    class Market:
        name = "yahoo"
        windows = []

        def history(self, security, start, end):
            self.windows.append((start, end))
            return MarketBatch([price(session) for session in sessions(start, end)], [], market_source)

    market = Market()
    work = prices_ingestor(store, market, [security])
    target = [security.security_id]
    assert run_targets(store, "prices", "yahoo", target, Window(START, END), work, Counters())["rows_seen"] == 5
    assert run_targets(store, "prices", "yahoo", target, Window(START, END), work, Counters())["skipped"] == 1
    new_end = date(2024, 7, 11)
    run_targets(store, "prices", "yahoo", target, Window(START, new_end), work, Counters(), incremental=True, overlap_days=2)
    assert market.windows == [(START, END), (date(2024, 7, 7), new_end)]
    assert store.db.execute("SELECT count(*) FROM daily_prices").fetchone() == (7,)


def test_sec_persistence_availability_and_restated_observations(store, sec_archives):
    window = Window(date(2019, 1, 1), date(2025, 1, 1))
    for path, dataset, factory in zip(sec_archives, ("filings", "fundamentals"), (filings_ingestor, fundamentals_ingestor), strict=True):
        with SecBulk(path, dataset, 10000, 10000) as bulk:
            execute = factory(store, SECEdgarProvider(bulk))
            for _ in range(2):
                result = run_targets(store, dataset, "sec", ["42"], window, execute, Counters(), resume=False)
                assert result["status"] == "complete"
    assert store.db.execute("SELECT count(*) FROM filings").fetchone() == (4,)
    assert store.db.execute("SELECT count(*) FROM fundamental_facts").fetchone() == (5,)
    assert store.db.execute("SELECT count(*) FROM earnings_events").fetchone() == (0,)
    during = datetime(2024, 3, 10, tzinfo=timezone.utc)
    assert not store.facts_as_of(during)
    cutoff = datetime(2024, 2, 29, 21, 2, 3, 123456, timezone.utc)
    assert not store.facts_as_of(cutoff, allow_acceptance_proxy=True)
    eligible = store.facts_as_of(during, allow_acceptance_proxy=True)
    assert store.facts_as_of(during, allow_acceptance_proxy=True, cik=42) == eligible
    assert not store.facts_as_of(during, allow_acceptance_proxy=True, cik=99)
    with store.fact_batches_as_of(during, allow_acceptance_proxy=True, cik=42) as batches:
        assert [row for batch in batches for row in batch.to_pylist()] == eligible
    assert {row["accession"] for row in eligible} == {"0000000042-24-000001"}
    assert {row["cutoff_method"] for row in eligible} == {"sec_acceptance_proxy"}
    assert {row["cutoff_confidence"] for row in eligible} == {"unverified_proxy"}
    later = store.facts_as_of(datetime(2024, 5, 1, tzinfo=timezone.utc), allow_acceptance_proxy=True)
    assert {row["value_raw"] for row in later} >= {"9223372036854775809", "91234567890"}
    with pytest.raises(ValueError, match="aware cutoff"):
        store.facts_as_of(datetime(2024, 5, 1))


def test_audit_detects_invalid_values_and_ignores_holiday(store, security, market_source):
    july2, july3, july5 = [date(2024, 7, day) for day in (2, 3, 5)]
    assert date(2024, 7, 4) not in sessions(START, END)
    batch = MarketBatch([price(), price(july2, close=30, volume=-1), price(july3, close=None, adj_close=None)],
                        [Action(july5, "split", 1)], market_source)
    with store.transaction():
        store.save_securities([security])
        store.save_market("ingest", security.security_id, batch, START, END)
    window = Window(START, END)
    with audit_scope(store, [security], window):
        rows = coverage(store, window, "yahoo")
        summary = next(row for row in rows if row["dataset"] == "daily_prices")
        assert summary["observations"] == 3 and summary["expected"] == 5
        assert summary["missing_pct"] == 40 and summary["with_positive_close"] == 2
        codes = {row["code"] for row in audit(store, "audit", window, "yahoo", rows)}
        assert codes >= {"missing_sessions", "invalid_ohlc", "invalid_volume", "missing_ohlcv",
                         "large_adjusted_return", "missing_adjusted_close", "action_inconsistency"}
        assert "non_trading_date" not in codes
        summary_other_provider = coverage(store, window, "different")[0]
        assert summary_other_provider["missing_pct"] == 100


def test_market_cap_requires_verified_same_session_inputs(store, security, market_source):
    store.db.execute("INSERT INTO verified_share_counts VALUES ('known', ?, ?, 1000, NULL, 'fixture://shares', 'verified', current_timestamp)",
                     [security.security_id, START])
    with store.transaction():
        store.save_market("first", security.security_id, MarketBatch([price()], [], market_source), START, END)
    assert not store.query("SELECT * FROM historical_security_market_cap")
    source = replace(market_source, retrieved_at=market_source.retrieved_at + timedelta(days=1))
    verified = price(adjustment="unadjusted_verified")
    with store.transaction():
        store.save_market("verify", security.security_id, MarketBatch([verified], [], source), START, END)
    assert store.query("SELECT market_cap FROM historical_security_market_cap") == [{"market_cap": 10_000.0}]


def test_reference_refresh_preserves_sec_confirmed_fund(store, security):
    source = "https://www.sec.gov/Archives/edgar/data/1234/000000000026000099/0000000000-26-000099-index.htm"
    fund = replace(security, security_type="fund", source_url=source)
    store.save_securities([fund])
    directory = replace(
        security, security_type="common_stock",
        source_url="https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
        observed_at=fund.observed_at + timedelta(days=1),
    )
    result, = store.save_securities([directory])
    assert result.security_type == "fund" and result.source_url == source
    retained = store.query("SELECT snapshot FROM security_reference_observations")
    assert len(retained) == 2
