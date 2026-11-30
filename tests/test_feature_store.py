from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest

from alpha_engine.data.calendar import sessions
from alpha_engine.data.models import MarketBatch, Price, Source
from alpha_engine.data.storage import Store
from alpha_engine.features.fundamentals import VERIFIED
from alpha_engine.features.market import MarketSettings
from alpha_engine.features.research import inspect
from alpha_engine.features.source import RAW_BASIS
from alpha_engine.features.store import FeatureSpec, build
from alpha_engine.features.valuation import valuation_values
import alpha_engine.features.store as feature_store

START = date(2020, 1, 1)
MID = date(2022, 10, 1)
END = date(2022, 10, 15)
CLOCK = datetime(2020, 1, 1, tzinfo=UTC)
MARKET = FeatureSpec("exploratory", ("returns", "risk", "trend"), MarketSettings())


def prices(days, offset=0):
    return [Price(day, 30 + i / 10, 31 + i / 10, 29 + i / 10, 30 + i / 10 + offset,
                  100 + i, None, "USD", RAW_BASIS) for i, day in enumerate(days)]


def seed(store, security):
    benchmark = replace(security, security_id="spy", ticker="SPY", benchmark=True, cik=None)
    other = replace(security, security_id="other", ticker="OTHER", cik=44)
    targets = [security, other, benchmark]
    days = sessions(START, END)
    bars = prices(days)
    with store.transaction():
        store.save_securities(targets)
        for target in targets:
            batch = MarketBatch(bars, [], Source("alpaca", f"fixture://{target.ticker}", CLOCK))
            store.save_market("fixture", target.security_id, batch, START, END, first_price_window=True)
    return targets, {"SPY": benchmark}, bars


def run(store, spec, targets, peers, end=END, resume=True):
    return build(store, spec, targets, peers, START, end, disk_floor=0, resume=resume,
                 operation="update-features")


def vectors(store):
    return store.db.execute("""
        SELECT security_id,session,wilder_atr_14,historical_high,relative_return_spy_20,beta_spy_20,reasons,flags
        FROM daily_market_features ORDER BY 1,2
    """).fetchall()


def test_append_full_recomputation_and_idempotence(tmp_path, security):
    with Store(tmp_path, batch_size=2048) as store:
        targets, peers, _ = seed(store, security)
        initial = run(store, MARKET, targets, peers, MID)
        assert initial["market"]["processed"] == 3
        result = run(store, MARKET, targets, peers)
        assert result["market"]["append_targets"] == 3
        assert result["market"]["recursive_state_reused"] == 3
        assert result["market"]["source_detail_rows_loaded"] < result["market"]["source_bars"]
        saved = vectors(store)
        assert len(saved) == initial["market"]["written_rows"] + result["market"]["written_rows"]
        unchanged = run(store, MARKET, targets, peers)
        assert unchanged["market"] == {"skipped_unchanged": 3}
        assert vectors(store) == saved
        run(store, MARKET, targets, peers, resume=False)
        full = vectors(store)
        assert len(full) == len(saved)
        for incremental, rebuilt in zip(saved, full):
            assert incremental[:2] == rebuilt[:2] and incremental[-2:] == rebuilt[-2:]
            for item, reference in zip(incremental[2:6], rebuilt[2:6]):
                assert item == pytest.approx(reference, abs=1e-10, rel=1e-9)


def test_benchmark_revision_invalidates_unselected_caches_and_is_as_of_safe(tmp_path, security):
    with Store(tmp_path, batch_size=2048) as store:
        targets, peers, bars = seed(store, security)
        run(store, MARKET, targets, peers)
        session = bars[-3].session
        before = datetime(2022, 10, 15, tzinfo=UTC)
        after = datetime(2022, 10, 20, tzinfo=UTC)
        original = inspect(store, MARKET, security, peers, session, before, None)
        fixed = replace(bars[-3], close=bars[-3].close + 0.25)
        benchmark = peers["SPY"]
        with store.transaction():
            store.save_market("revision", benchmark.security_id,
                              MarketBatch([fixed], [], Source("alpaca", "fixture://revised", after)), START, END)
            store.db.execute("UPDATE market_revisions SET detected_at=?", [after - timedelta(days=1)])
        historic = inspect(store, MARKET, security, peers, session, before, None)
        latest = inspect(store, MARKET, security, peers, session, after, None)
        assert historic["market"]["features"] == original["market"]["features"]
        assert latest["market"]["features"]["relative_return_spy_1"] != original["market"]["features"]["relative_return_spy_1"]
        assert latest["market"]["features"]["simple_return_1"] == original["market"]["features"]["simple_return_1"]
        assert latest["market"]["available_at"] == after - timedelta(days=1)
        rerun = run(store, MARKET, [security], peers)
        assert rerun["market"]["invalidated_targets"] == 3
        assert store.db.execute("SELECT DISTINCT security_id FROM daily_market_features").fetchall() == [(security.security_id,)]
        strict = inspect(store, replace(MARKET, mode="strict"), security, peers, session, after, None)
        assert all(v["value"] is None for v in strict["market"]["features"].values())


def test_target_transaction_resumes_after_interruption(tmp_path, security, monkeypatch):
    with Store(tmp_path, batch_size=2048) as store:
        targets, peers, _ = seed(store, security)
        original_write = feature_store.write_market
        calls = 0

        def interrupt_after_insert(*args, **kwargs):
            nonlocal calls
            calls += 1
            original_write(*args, **kwargs)
            if calls == 2:
                raise KeyboardInterrupt()

        monkeypatch.setattr(feature_store, "write_market", interrupt_after_insert)
        with pytest.raises(KeyboardInterrupt):
            run(store, MARKET, targets, peers)
        assert store.db.execute("SELECT count(*) FROM feature_checkpoints").fetchone() == (1,)
        assert store.db.execute("SELECT count(DISTINCT security_id) FROM daily_market_features").fetchone() == (1,)
        monkeypatch.setattr(feature_store, "write_market", original_write)
        resumed = run(store, MARKET, targets, peers)
        assert resumed["market"]["skipped_unchanged"] == 1
        assert resumed["market"]["processed"] == 2


def test_historical_valuation_rejects_future_and_proxy_inputs():
    cutoff = CLOCK + timedelta(days=10)
    price = dict(security_id="sec", session=START, currency="USD", close=5, adjustment="unadjusted_verified",
                 available_at=CLOCK)
    shares = dict(security_id="sec", measured_on=START, shares=10, availability_at=CLOCK)
    def fact(value, clock=CLOCK, basis=VERIFIED):
        return dict(value=value, availability_at=clock, clock_basis=basis)
    inputs = dict(ttm_net_income=fact(-25), ttm_revenue=fact(100), ttm_free_cash_flow=fact(20),
                  net_debt=fact(-10))
    values, error = valuation_values(price, shares, inputs, cutoff=cutoff)
    assert error is None
    assert values == dict(market_cap=50, price_to_earnings=None, price_to_sales=0.5, earnings_yield=-0.5,
                          free_cash_flow_yield=0.4, net_debt_to_market_cap=-0.2)
    future = dict(inputs, ttm_revenue=fact(250, cutoff), net_debt=fact(500, basis="sec_acceptance_proxy"))
    later, _ = valuation_values(price, shares, future, cutoff=cutoff)
    assert later["price_to_sales"] is None and later["net_debt_to_market_cap"] is None
    for key in set(values) - {"price_to_sales", "net_debt_to_market_cap"}:
        assert later[key] == values[key]
    blocked, _ = valuation_values(price, dict(shares, shares=30, availability_at=cutoff), inputs, cutoff=cutoff)
    assert all(v is None for v in blocked.values())


def test_sparse_restating_vintage_preserves_prior_snapshot(tmp_path, security):
    from alpha_engine.data.normalization import DDL

    spec = FeatureSpec("exploratory", ("fundamental",), MarketSettings())

    def store_quarter(store, version, fiscal_year, value, as_of, accession, *, comparative=False):
        store.db.execute("""
            INSERT INTO sec_normalized_v1 VALUES (
                ?, ?, 'revenue', ?, 1, 'quarter', ?, ?, 'USD', ?, ?, ?, [],
                'reported_standalone', ?, NULL, ?, ['raw'], ['Revenues'], 1
            )
        """, [version, security.cik, fiscal_year, date(fiscal_year, 1, 1), date(fiscal_year, 3, 31),
              value, accession, "old" if comparative else accession,
              "later_comparative" if comparative else "current_period", as_of])

    def growth_history(store):
        return store.db.execute("""
            SELECT snapshot_id, available_at, computed_at, revenue_yoy_growth
            FROM fundamental_feature_snapshots WHERE revenue_yoy_growth IS NOT NULL ORDER BY available_at
        """).fetchall()

    first_clock = datetime(2021, 4, 26, 15, tzinfo=UTC)
    second_clock = datetime(2022, 4, 26, 15, tzinfo=UTC)
    amended_clock = datetime(2022, 6, 1, 15, tzinfo=UTC)
    with Store(tmp_path, batch_size=10) as store:
        store.db.execute(DDL)
        store.save_securities([security])
        store_quarter(store, "v1", 2021, 100, first_clock, "old")
        store_quarter(store, "v2", 2022, 125, second_clock, "recent")
        run(store, spec, [security], {})
        first = growth_history(store)
        assert len(first) == 1 and first[0][-1] == 0.25

        store_quarter(store, "v3", 2021, 120, amended_clock, "revision", comparative=True)
        outcome = run(store, spec, [security], {})
        assert outcome["fundamental"]["replaced_snapshots"] == 0
        results = growth_history(store)
        assert results[:1] == first
        assert results[1][-1] == pytest.approx(5 / 120)
        before = inspect(store, spec, security, {}, amended_clock.date(), amended_clock, date(2022, 3, 31))
        value = before["fundamental"]["features"]["revenue_yoy_growth"]
        assert value["value"] == 0.25 and set(value["normalized_version_ids"]) == {"v1", "v2"}
        assert run(store, spec, [security], {})["fundamental"] == {"skipped_unchanged": 1}
        assert growth_history(store) == results
