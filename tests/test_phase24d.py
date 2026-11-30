from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alpha_engine.features.filing_directional_diagnostics import economics, weighted_rank_correlations
from alpha_engine.features.filing_directional_learning import allocations, normalized_reactions, training_transform


def test_filing_ratio_keeps_sign_and_applies_floor_before_cap():
    ratio, capped, floored = normalized_reactions(
        np.array([.030, -.08, -.010, .0]), np.array([.003, .01, .025, .004]),
        {'denominator_floor_log': .005, 'ratio_absolute_cap': 6.})
    np.testing.assert_allclose(ratio, [6., -6., -.4, 0.])
    np.testing.assert_array_equal(capped, [False, True, False, False])
    np.testing.assert_array_equal(floored, [True, False, False, True])


def test_fold_transform_does_not_fit_on_validation_or_reclip_the_ratio():
    names = {'signed_reaction': 0, 'normalized_reaction': 1, 'additional_reg_fd': 2}
    x = np.array([[.01, -.2, 0], [.02, .1, 0], [.99, 6., 1]])
    train = np.array([0, 1])
    z = training_transform(x, train, names)
    np.testing.assert_allclose(z[:, 0], [-1., 1., 1.])
    assert z[-1, 1] > 30 and z[-1, 2] == 1.
    x[-1] = [-.99, -6., 0]
    np.testing.assert_allclose(training_transform(x, train, names)[:2], z[:2])


def test_weighted_rank_handles_reverse_and_constant_predictions():
    y = np.array([0., 1.5, 1.5, 3.])
    values = np.column_stack([y, -y, np.ones(4)])
    weights = np.array([[1, 1, 1, 1], [2, 5, 1, 3]])
    np.testing.assert_allclose(weighted_rank_correlations(values, y, weights), [[1, -1, 0], [1, -1, 0]])


def test_allocations_resolve_ties_and_equalize_commitments_before_censoring():
    rows = [{'entry_index': i // 5, 'event_id': f'E-{i % 5}',
             'path_status': 'missing' if i % 5 == 0 else 'compatible'} for i in range(10)]
    scores = {name: np.tile(seq, 2) for name, seq in {
        'B': [3., 3., 2., 1., 0.], 'C': [0., 1., 3., 3., 1.], 'D': [0., 1., 1., 3., 3.],
    }.items()}
    observed, _ = allocations(rows, {'validation': np.arange(10), 'scores': scores}, 5, .4)
    np.testing.assert_allclose(observed[:5].sum(axis=0), np.ones(4))
    np.testing.assert_array_equal(np.flatnonzero(observed[:5, 1]), [0, 1])  # Includes the censored first slot.
    np.testing.assert_array_equal(np.flatnonzero(observed[:5, 2]), [2, 3])
    np.testing.assert_array_equal(np.flatnonzero(observed[:5, 3]), [3, 4])


def test_economic_comparison_keeps_the_same_dates_and_charges_every_arm():
    planned = {21: np.array([0, 1]), 22: np.array([2, 3])}
    weights = np.tile(np.array([[.5, 1., 0., 1.], [.5, 0., 1., 0.]]), (2, 1))
    values = np.array([[.04, .01], [.06, .01], [np.nan, np.nan], [.1, .02]])
    settings = {'economic': {'cost_bp': [40, 75, 150]}, 'inherited_contract': {'horizon_sessions': 20},
                'uncertainty': {'calendar_block_sessions': 42, 'bootstrap_draws': 50, 'bootstrap_seed': 4}}
    result, complete = economics(planned, weights, values, np.arange(4), settings)
    assert list(complete) == [21]
    assert result['equal_committed_gross_sleeve_fraction'] == .05
    assert result['arms']['A']['net_spread_bp']['75'] == pytest.approx(325)
    assert result['arms']['C']['net_spread_bp']['150'] == pytest.approx(350)
    assert result['paired_spread_contrasts_bp']['C_minus_B']['estimate'] == pytest.approx(200)


@pytest.fixture
def marks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import phase24d_market as market
    return market


def test_forward_outcome_is_iwm_relative_and_blocks_invalid_windows(marks, monkeypatch, tmp_path):
    start, end = date(2022, 12, 1), date(2022, 12, 29)
    path = tmp_path / '2022-12.parquet'
    parquet = [{'ticker': ticker, 'session': day, 'open': value, 'valid_ohlcv': True, 'valid_window_start': True,
                'volume': 200., 'transaction_count': 3, 'source_sha256': 'a' * 64}
               for day, a, m in [(start, 100., 100.), (end, 120., 110.)] for ticker, value in [('ABC', a), ('IWM', m)]]
    pq.write_table(pa.Table.from_pylist(parquet), path)
    monkeypatch.setattr(marks, 'pinned_paths', lambda app: [str(path)])
    fixture = {'ticker': 'ABC', 'path_status': 'compatible', 'entry_session': start, 'exit_session': end,
               'information_at': datetime(2022, 11, 30, tzinfo=UTC), 'entry_at': datetime(2022, 12, 1, tzinfo=UTC),
               'exit_at': datetime(2022, 12, 29, tzinfo=UTC), 'hold_maturity_at': datetime(2022, 12, 30, tzinfo=UTC)}
    checks = {'verification_forward_numerical_fields': [], 'original_phase24c_gate_still_failed': True, 'ready_paths': 1}
    with duckdb.connect(config={'threads': 1}) as db:
        db.execute('CREATE TABLE conflicts(ticker VARCHAR,session DATE)')
        outcome, hashes, count = marks.subsequent_outcomes(SimpleNamespace(), db, [
            fixture, {'path_status': 'missing'}], checks)
    np.testing.assert_allclose(outcome[0], [.20, .10])
    assert np.isnan(outcome[1]).all() and hashes[1] == (None, None) and count == 4
    with pytest.raises(ValueError, match='unsafe'):
        marks.subsequent_outcomes(None, None, [{**fixture, 'hold_maturity_at': datetime(2023, 1, 1, tzinfo=UTC)}], checks)
    with pytest.raises(ValueError, match='locked month'):
        marks.validate_files([str(path), str(tmp_path / '2023-01.parquet')])
