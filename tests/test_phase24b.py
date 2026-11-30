from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alpha_engine.features.filing_reaction_diagnostics import intervals
from alpha_engine.features.filing_reaction_learning import (
    calibrated_intervals, chronological_folds, issuer_history, permuted_group, scale_on_training,
)

BASE = datetime(2022, 1, 1, tzinfo=UTC)


def test_prior_history_excludes_same_clock_other_issuer_and_unmatured_labels():
    rows = [
        {'cik': 1, 'acceptance_at': BASE, 'maturity_at': BASE + timedelta(days=2)},
        {'cik': 1, 'acceptance_at': BASE + timedelta(days=1), 'maturity_at': BASE + timedelta(days=3)},
        {'cik': 2, 'acceptance_at': BASE, 'maturity_at': BASE + timedelta(days=1)},
        {'cik': 1, 'acceptance_at': BASE + timedelta(days=3), 'maturity_at': BASE + timedelta(days=4)},
        {'cik': 1, 'acceptance_at': BASE + timedelta(days=3, seconds=1), 'maturity_at': BASE + timedelta(days=5)},
        {'cik': 1, 'acceptance_at': BASE + timedelta(days=4, seconds=1), 'maturity_at': BASE + timedelta(days=6)},
    ]
    first, age = issuer_history(rows, [1, 3, 90, 7, 91, 92], {'minimum_count': 2, 'maximum_count': 2})
    assert np.isnan(first[[0, 1, 2, 3], 0]).all()
    assert first[:, 1].tolist() == [0, 0, 0, 1, 2, 2]
    assert first[4:].tolist() == [[2., 2., 0.], [5., 2., 0.]]
    assert age == 1.


def test_fit_and_calibration_each_respect_session_embargo_and_actual_maturity():
    rows = [{'target_index': i, 'acceptance_at': BASE + timedelta(days=i),
             'maturity_at': BASE + timedelta(days=i, hours=4)} for i in range(10)]
    rows[3]['maturity_at'] = rows[5]['acceptance_at']
    rows[6]['maturity_at'] = rows[9]['acceptance_at']
    p = {'evaluation_quarters': ['test'], 'embargo_sessions': 1, 'calibration_sessions': 3,
         'minimum_fit_rows': 1, 'minimum_calibration_rows': 2}
    (_, fit, cal, test), = chronological_folds(rows, ['prior'] * 9 + ['test'], p)
    assert fit.tolist() == [0, 1, 2]
    assert cal.tolist() == [5, 7]
    assert test.tolist() == [9]


def test_preprocessing_uses_only_fit_rows_and_keeps_flags():
    raw = np.array([[1., 0.], [3., 0.], [np.nan, 0.], [300., 1.]])
    names = ['issuer_prior_median', 'issuer_prior_missing']
    fit = [0, 1]
    array = scale_on_training(raw, fit, names)
    np.testing.assert_allclose(array[:, 0], [-1., 1., 0., 1.])
    np.testing.assert_array_equal(array[:, 1], [0., 0., 0., 1.])
    altered = raw.copy()
    altered[3] = [-300., 0.]
    np.testing.assert_allclose(array[:3], scale_on_training(altered, fit, names)[:3])


def test_interval_fallback_order_and_unchanged_point():
    p = {'quantiles': [.1, .5, .9], 'minimum_interval_cell': 3, 'target_floor': .0005}
    points = np.log(np.array([.02, .03, .04]) + p['target_floor'])
    residuals = np.array([.1, .2, .3, -.2, .7, -.5])
    bins = np.array([0, 0, 0, 1, 1, 2])
    tests = [0, 1, 2]
    pooled, _ = calibrated_intervals(points, residuals, bins, tests, p)
    conditional, support = calibrated_intervals(points, residuals, bins, np.asarray(tests), p, conditional=True)
    assert support['0']['used_own_cell'] and not support['1']['used_own_cell']
    np.testing.assert_allclose(conditional[:, 1], [.02, .03, .04])
    np.testing.assert_allclose(conditional[1:], pooled[1:])
    assert conditional[0, 0] == conditional[0, 1] and np.all(np.diff(conditional, axis=1) >= 0)


def test_permutation_keeps_group_vectors_intact_within_each_week():
    original = np.arange(24).reshape(6, 4)
    groups = [[0, 1, 2], [3, 4, 5]]
    shuff = permuted_group(original, [0, 2], groups, np.random.default_rng(23))
    np.testing.assert_array_equal(original[:, [1, 3]], shuff[:, [1, 3]])
    for week in groups:
        assert {tuple(original[i, [0, 2]]) for i in week} == {tuple(shuff[i, [0, 2]]) for i in week}


def test_cluster_bands_preserve_pairing_and_constant_differences():
    issuer = np.array([1, 2, 1, 3])
    blocks = np.array([9, 9, 10, 10])
    value = np.array([-.1, .2, -.3, .4])
    first, reverse, uniform = intervals([value, -value, np.ones(4)], issuer, blocks, 300, 17)
    np.testing.assert_allclose(first, [-reverse[1], -reverse[0]])
    np.testing.assert_allclose(uniform, [1., 1.])


def test_numerical_query_bounds_adjusts_for_iwm_and_refuses_duplicate(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import phase24b_data as data

    prev, decision = date(2022, 12, 28), date(2022, 12, 29)
    row = {'event_id': 'case', 'ticker': 'ABC', 'prev_session': prev, 'decision_session': decision,
           'maturity_at': datetime(2022, 12, 30, 14, 30, tzinfo=UTC)}
    source = tmp_path / '2022-12.parquet'
    bars = [
        {'ticker': ticker, 'session': decision, 'close': close, 'valid_ohlcv': True,
         'valid_window_start': True, 'source_sha256': 'a' * 64, 'volume': 100.}
        for ticker, close in [('ABC', 80.), ('IWM', 105.)]
    ]
    pq.write_table(pa.Table.from_pylist(bars), source)
    monkeypatch.setattr(data, 'pinned_paths', lambda app: [str(source)])
    with duckdb.connect() as db:
        db.execute('CREATE TEMP TABLE conflicts(ticker VARCHAR, session DATE)')
        db.execute('CREATE TEMP TABLE p24_trailing(ticker VARCHAR, session DATE, close DOUBLE)')
        db.executemany('INSERT INTO p24_trailing VALUES (?, ?, ?)', [('ABC', prev, 100.), ('IWM', prev, 100.)])
        assert data.development_targets(None, db, [row])[0] == pytest.approx(abs(np.log(.8) - np.log(1.05)))
        with pytest.raises(ValueError, match='locked historical row'):
            data.development_targets(None, db, [{**row, 'maturity_at': datetime(2023, 1, 3, tzinfo=UTC)}])
        duplicate = tmp_path / 'duplicate' / source.name
        duplicate.parent.mkdir()
        pq.write_table(pa.Table.from_pylist(bars + [bars[0]]), duplicate)
        monkeypatch.setattr(data, 'pinned_paths', lambda app: [str(duplicate)])
        with pytest.raises(ValueError, match='Numerical target mismatch'):
            data.development_targets(None, db, [row])
    with pytest.raises(ValueError, match='outside the registered development window'):
        monkeypatch.setattr(data, 'pinned_paths', lambda app: [str(tmp_path / '2023-01.parquet')])
        data.development_targets(None, None, [row])


def test_grouped_target_endpoint_conflict_stops_before_price_query(monkeypatch, tmp_path):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import phase24b_data as data

    prior, target = date(2022, 12, 28), date(2022, 12, 29)
    sidecar = tmp_path / 'processed/massive_enrichment/development/daily_vwap'
    sidecar.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([
        {'session': target, 'ticker': 'ABC', 'grouped_close_conflict': True}
    ]), sidecar / '2022-12.parquet')
    event = {'event_id': 'case', 'cik': 1, 'ticker': 'ABC', 'trail_start': date(2022, 12, 1),
             'prev_session': prior, 'decision_session': target}
    with duckdb.connect() as db:
        db.execute('CREATE TEMP TABLE p24_trailing(ticker VARCHAR, session DATE, close DOUBLE)')
        with pytest.raises(ValueError, match='conflict touches a target endpoint'):
            data.crosscheck_grouped_closes(SimpleNamespace(data_dir=tmp_path), db, [event])
