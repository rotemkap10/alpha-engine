from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
import json

import numpy as np
import pytest

from alpha_engine.features.regimes import (
    HOLDOUT_START, SUE_VERSION, breadth_columns, causal_fields, classify, earnings_events, forward_return,
    relationship_report, session_ic, split_guard, summarize_ic,
)
from alpha_engine.features.source import RAW_BASIS, MarketInputs, grid


def test_threshold_only_reads_training_period_and_does_not_label_training_dates():
    dates = [date(2019, 1, 1) + timedelta(days=i) for i in range(90)]
    split = dates[70]
    values = np.arange(90, dtype=float)
    trend = np.ones(90)
    first, count, labels = classify(dates, values, trend, split)
    values[80:] *= 1000
    second, _, changed = classify(dates, values, trend, split)
    assert first == second == np.quantile(np.arange(70), .75)
    assert count == 70 and set(labels[:70]) == {"unclassified"}
    assert np.array_equal(labels[:80], changed[:80])
    assert labels[75] == "above_trend.high_vol"


def test_context_correction_only_applies_after_its_availability():
    calendar = grid(date(2022, 1, 3), date(2022, 1, 14))
    days, opens, _ = calendar
    bars = [dict(session=day, close=100 + i, high=103 + i, low=98 + i, open=100 + i,
                 volume=200, adjustment=RAW_BASIS, currency="USD") for i, day in enumerate(days)]
    clean = MarketInputs(defaultdict(list, x=bars), *(defaultdict(list) for _ in range(4)))
    expected = causal_fields(clean, "x", calendar, ("returns",), ("simple_return_1",))["simple_return_1"]
    changed_bars = [dict(bar) for bar in bars]
    changed_bars[3]["close"] *= 1.05
    detected_at = opens[3] + timedelta(microseconds=1)
    dirty = MarketInputs(
        defaultdict(list, x=changed_bars),
        defaultdict(list, x=[{"session": days[3], "detected_at": detected_at, "before_values": json.dumps(
            {key: value for key, value in bars[3].items() if key != "session"})}]),
        *(defaultdict(list) for _ in range(3)),
    )
    actual = causal_fields(dirty, "x", calendar, ("returns",), ("simple_return_1",))["simple_return_1"]
    np.testing.assert_array_equal(expected[:4], actual[:4])
    assert actual[4] != expected[4]
    np.testing.assert_array_equal(expected[5:], actual[5:])


def test_breadth_reports_coverage_and_sample_dispersion():
    rows = np.array([[.03, -.02, 0], [.01, -.01, .02]])
    share, disp = breadth_columns(np.array([3, 1]), np.array([1, 1]), rows.sum(axis=1),
                                  (rows ** 2).sum(axis=1), minimum=2)
    assert share[0] == pytest.approx(1 / 3)
    assert disp[0] == pytest.approx(np.std(rows[0], ddof=1))
    assert np.isnan(share[1]) and np.isnan(disp[1])


def test_holdout_split_and_outcome_purge(store, security):
    start = date(2022, 12, 1)
    _, opens, _ = grid(start, HOLDOUT_START)
    opens = opens[:-1]
    with pytest.raises(ValueError, match="holdout"):
        split_guard(start, date(2022, 12, 2), date(2023, 1, 2))
    store.db.execute("""CREATE TABLE fundamental_feature_snapshots(
                     cik BIGINT, available_at TIMESTAMPTZ,sue DOUBLE,snapshot_id VARCHAR,
                     mode VARCHAR,feature_version VARCHAR,event JSON)""")
    moments = (opens[1] - timedelta(hours=1), opens[-2] - timedelta(hours=1), datetime(2023, 1, 3, tzinfo=UTC))
    for i, moment in enumerate(moments):
        store.db.execute("INSERT INTO fundamental_feature_snapshots VALUES (?, ?, ?, ?, 'exploratory', ?, ?)",
                         [security.cik, moment, i + .5, str(i), SUE_VERSION,
                          '{"vintage":"initial_report","clock_basis":"sec_acceptance_proxy"}'])
    selected, counts = earnings_events(store, [security], opens, date(2022, 12, 2), HOLDOUT_START)
    assert dict(counts) == {"read_initial_sue": 2, "purged_at_holdout_boundary": 1, "duplicate_security_decision_replaced": 0}
    assert selected[security.security_id] == {1: .5}
    prices = np.arange(100, 110, dtype=float)
    edges = np.ones(10, dtype=bool)
    edges[3] = False
    assert forward_return((prices, edges), 1, 6) is None
    assert forward_return((prices, edges), 3, 8) == pytest.approx(108 / 103 - 1)
    with pytest.raises(ValueError, match="pre-holdout"):
        forward_return((prices, edges), 8, 11)


def test_session_ranks_and_dependence_aware_uncertainty():
    branch = [(n, n) for n in (0, 1, 1, 3, 4)]
    reverse = [(x, -y) for x, y in branch]
    rows = {i: branch if (i // 20) % 2 else reverse for i in range(100)}
    scores, used = session_ic(rows, 100)
    assert scores[0] == pytest.approx(-1)
    assert scores[30] == pytest.approx(1)
    many = summarize_ic(scores, used, np.ones(100, dtype=bool), used)
    assert many["ic_dates"] == 100 and many["events_in_ic"] == 500
    assert len(many["hac_95_intervals"]) == 3
    half_width = many["hac_95_intervals"]["20"][1] - many["mean_daily_rank_ic"]
    assert half_width > .3
    few = summarize_ic(scores, used, np.arange(100) < 10, used)
    assert few["limited_sample"] and not few["hac_95_intervals"]


def test_episode_sensitivity_excludes_outcomes_crossing_start():
    dates = [date(2020, 2, 19) + timedelta(days=i) for i in range(83)]
    ic = [(i, i) for i in range(5)]
    observation = {"sue": {0: ic, 50: ic, 73: ic}}
    labels = np.array(["above_trend.normal_vol"] * len(dates))
    report = relationship_report(observation, dates, labels, date(2020, 1, 1))["sue"]
    assert report["all_development"]["all"]["ic_dates"] == 3
    assert report["inside_covid_acute"]["all"]["ic_dates"] == 1
    assert report["exclude_covid_acute"]["all"]["ic_dates"] == 1
