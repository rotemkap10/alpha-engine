from collections import defaultdict
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from alpha_engine.features.fundamentals import Observation
from alpha_engine.features.source import grid
from alpha_engine.features.study import (
    HOLDOUT_START, build_folds, fold_masks, horizon_outcomes, issuer_events, load_protocol,
    path_value, revenue_surprise,
)
from alpha_engine.features.study_stats import BlockInference, Effect, holm, quantile_curves


def test_frozen_protocol_and_purged_expanding_folds():
    protocol, digest = load_protocol()
    assert len(digest) == 64 and protocol["holdout_locked"]
    assert protocol["horizons"] == [5, 10, 20, 30, 60] and protocol["primary_horizon"] == 30
    assert protocol["primary_benchmark"] == "IWM" and protocol["sensitivity_benchmark"] == "SPY"
    calendar = grid(date(2016, 11, 25), HOLDOUT_START)
    days, _, _ = calendar
    folds = build_folds(protocol, days)
    assert len(folds) == 6
    assert len({f["train_start"] for f in folds}) == 1
    assert all(a["train_before"] < b["train_before"] for a, b in zip(folds, folds[1:]))
    first, second = folds[:2]
    assert first["train_before"] == days[days.index(date(2020, 1, 2))-5]
    assert fold_masks(date(2019, 10, 1), first["train_before"], folds)[0] & 1 == 0
    assert fold_masks(date(2020, 4, 1), date(2020, 6, 10), folds)[1] == 1
    assert fold_masks(date(2020, 4, 1), second["validation_start"], folds)[1] == 0
    assert fold_masks(date(2020, 4, 1), date(2020, 5, 1), folds)[0] & 2
    with pytest.raises(ValueError, match="development boundary"):
        fold_masks(date(2022, 11, 1), HOLDOUT_START, folds)


def test_outcome_cannot_access_an_exit_bundle_maturing_in_holdout():
    protocol, _ = load_protocol()
    calendar = grid(date(2016, 11, 25), HOLDOUT_START)
    days, opens, _ = calendar
    folds = build_folds(protocol, days)
    path = np.linspace(10, 18, len(days)), np.ones(len(days), dtype=bool)
    calls = []

    def consume(label, cutoff):
        assert cutoff < datetime(2023, 1, 1, 5, tzinfo=UTC)
        calls.append(label)
        return path

    out = horizon_outcomes(len(days)-14, protocol, calendar, folds, consume)
    assert out["entry_session_5"] == days[-12]
    assert out["exit_session_5"] == days[-7]
    assert out["label_available_at_5"] == opens[-7]
    assert out["iwm_excess_return_5"] == 0
    assert out["iwm_status_30"] == "censored_holdout_boundary" and out["train_fold_mask_30"] == 0
    assert len(calls) == 6
    assert path_value((np.array([1.0, np.nan, 1.3]), np.ones(3, bool)), 0, 2)[1] == "missing_or_ineligible_open"
    assert path_value((np.array([1.0, 1.1, 1.3]), np.array([1, 1, 0], dtype=bool)), 0, 2)[1] == "flagged_discontinuity_or_missing_close"


def test_revenue_surprise_requires_original_and_excludes_same_clock_comparatives():
    history = defaultdict(list)
    first = date(2017, 1, 1)
    pos = 2017 * 4
    for i in range(13):
        start = first + timedelta(days=i * 91)
        end = start + timedelta(days=90)
        observed = datetime.combine(end + timedelta(days=30), datetime.min.time(), tzinfo=UTC)
        name = f"filing-{i}"
        history[pos+i].append(Observation(pos+i, "revenue", i ** 2 + 50., "USD", start, end, name, name, name,
                                          ("Revenues",), "reported_standalone", "current_period", observed,
                                          "sec_acceptance_proxy", observed))
    current = history[pos+12][0]
    event = {"fiscal_year": 2020, "fiscal_quarter": 1, "sec_acceptance_proxy_at": current.clock,
             "event_accession": current.accession, "period_end": current.end}
    value, ids, status = revenue_surprise(history, event)
    assert status == "eligible" and len(ids) == 13
    assert value == pytest.approx(80 / np.std(np.arange(16, 80, 8), ddof=1))
    older = history[pos+8][0]
    history[pos+8].append(replace(older, value=100000, clock=current.clock, version_id="same-clock"))
    assert revenue_surprise(history, event) == (value, ids, status)
    history[pos+8][0] = replace(older, concepts=("OtherRevenue",))
    assert revenue_surprise(history, event)[2] == "incompatible_revenue_quarter_or_concept"
    assert revenue_surprise(history, dict(event, event_accession="different"))[2] == "original_same_filing_revenue_unavailable"


def test_event_sql_preserves_null_sue_and_never_uses_later_snapshot(store, security):
    protocol, _ = load_protocol()
    calendar = grid(date(2020, 1, 1), HOLDOUT_START)
    store.db.execute("""CREATE TABLE fundamental_feature_snapshots(
      cik BIGINT,fiscal_year INTEGER,fiscal_quarter INTEGER,period_end DATE,available_at TIMESTAMPTZ,
      snapshot_id VARCHAR,changed VARCHAR[],sue DOUBLE,revenue_yoy_growth DOUBLE,earnings_acceleration DOUBLE,
      operating_margin_yoy_change DOUBLE,net_margin_yoy_change DOUBLE,event JSON,mode VARCHAR,feature_version VARCHAR)""")
    relevant = datetime(2021, 5, 4, 22, tzinfo=UTC)
    for i, (clock, growth, event) in enumerate((
        (relevant, .05, '{"vintage":"initial_report","clock_basis":"sec_acceptance_proxy","accession":"first"}'),
        (relevant + timedelta(days=1), 8.0, None),
        (datetime(2023, 1, 3, 23, tzinfo=UTC), 10.0, '{"vintage":"initial_report","clock_basis":"sec_acceptance_proxy"}'),
    )):
        store.db.execute("""INSERT INTO fundamental_feature_snapshots VALUES
                (?,2021,1,DATE '2021-03-31',?,?,['sue','revenue_yoy_growth'],NULL,?,NULL,NULL,NULL,?,'exploratory',?)""",
                         [security.cik, clock, f"s{i}", growth, event, protocol["sue_feature_version"]])
    rows = issuer_events(store, [security.cik], protocol, calendar, defaultdict(int))
    assert len(rows[security.cik]) == 1
    _, row = rows[security.cik][0]
    assert row["sue"] is None and row["revenue_yoy_growth"] == .05


def test_issuer_multiplier_carries_persistent_dependence_across_blocks():
    protocol, _ = load_protocol()
    protocol.update(minimum_inference_issuers=2, block_bootstrap_replicates=399)
    daily = np.zeros(220)
    sessions = np.repeat(np.arange(220), 2)
    contributions = np.tile([.5, -.5], 220)
    counts = np.full(220, 2)
    repeated = Effect(daily, sessions, np.tile([0, 1], 220), contributions, counts)
    distinct = Effect(daily, sessions, np.arange(len(sessions)), contributions, counts)
    inference = BlockInference(protocol, np.arange(220), 440)
    one = inference.summarize(repeated, np.ones(220, bool), 30)
    two = inference.summarize(distinct, np.ones(220, bool), 30)
    assert one == inference.summarize(repeated, np.ones(220, bool), 30)
    assert np.ptp(one["interval_95"]) > 5 * np.ptp(two["interval_95"])
    assert one["samples"][0]["issuers"] == 2 and two["samples"][0]["issuers"] == 440


def test_quintiles_describe_curvature_and_holm_keeps_untestable_family_members():
    x = np.arange(10, dtype=float)
    y = (x - 4.5) ** 2
    effect, curve = quantile_curves(x, y, np.zeros(10, int), np.arange(10), 1, np.ones(10, bool), 10)
    assert curve["events_per_bin"] == [2, 2, 2, 2, 2]
    assert curve["tail_mid_curvature"] == 16 and effect.daily[0] == 0
    assert holm({"a": .01, "b": .04, "c": None}) == {"a": .03, "b": .08, "c": None}
