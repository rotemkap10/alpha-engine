from datetime import date, timedelta
from pathlib import Path
import json

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alpha_engine.features.probabilistic_risk import discrimination, predict, preprocess


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import phase26_data

    return phase26_data


def test_inclusive_breach_uses_entry_open_and_excludes_exit_session(study, tmp_path):
    state = date(2022, 11, 1)
    dates = [state + timedelta(days=n) for n in range(23)]
    rows = [dict(id=i, ticker=t, state=state, entry=dates[1], last_low=dates[20], maturity=dates[22],
                 status='complete_path') for i, t in enumerate(('YES', 'NO'), 1)]
    marks = []
    for r in rows:
        for j in range(1, 22):
            low = (90 if r['ticker'] == 'YES' else 90.01) if j == 20 else (1 if j == 21 else 98)
            marks.append(dict(ticker=r['ticker'], session=dates[j], open=100 if j == 1 else 200, low=low,
                              valid_ohlcv=True, valid_window_start=True, source_sha256='source', volume=100,
                              transaction_count=3))
    path = tmp_path / '2022-11.parquet'
    pq.write_table(pa.Table.from_pylist(marks), path)
    with duckdb.connect() as db:
        db.register('sessions', pa.table({'session': dates}))
        assert study.read_breaches(db, rows, [path], 20, .10) == {1: 1, 2: 0}
        with pytest.raises(ValueError, match='unsealed or censored'):
            study.read_breaches(db, [dict(rows[0], maturity=date(2023, 1, 1))], [], 20, .10)
        with pytest.raises(ValueError, match='unsealed or censored'):
            study.read_breaches(db, [dict(rows[0], status='unresolved_delisting')], [], 20, .10)
        pq.write_table(pa.Table.from_pylist(marks[:-2] + [marks[-3], marks[-1]]), path)
        with pytest.raises(ValueError, match='complete-path manifest'):
            study.read_breaches(db, rows, [path], 20, .10)


def test_path_metadata_retains_censors_and_distinguishes_endpoint_only(study, tmp_path):
    days = [date(2022, 10, d) for d in range(1, 6)]
    rows = [dict(id=i, ticker=t, segment=t, state=days[0], entry=days[1], last_low=days[3], exit=days[4],
                 status='needs_daily_metadata') for i, t in enumerate(('FULL', 'GAP', 'CONFLICT'), 1)]
    raw = tmp_path / '2022-10.parquet'
    marks = [dict(ticker=r['ticker'], session=d, valid_ohlcv=True, valid_window_start=True, source_sha256='source', volume=100,
                  transaction_count=3) for r in rows for d in days[1:] if (r['ticker'], d) != ('GAP', days[2])]
    pq.write_table(pa.Table.from_pylist(marks), raw)
    grouped = tmp_path / 'grouped' / raw.name
    grouped.parent.mkdir()
    pq.write_table(pa.Table.from_pylist([dict(ticker='CONFLICT', session=days[2], grouped_open_conflict=True,
                                             grouped_close_conflict=False)]), grouped)
    identities = pa.Table.from_pylist([dict(ticker=r['ticker'], segment=r['segment'], ref_session=days[0],
                                          end_day=days[4]+timedelta(days=1)) for r in rows])
    with duckdb.connect() as db:
        db.register('identity', identities)
        db.register('close_conflicts', pa.table({'ticker': ['OTHER'], 'session': [days[2]]}))
        study.path_metadata(db, rows, days, [raw], [grouped], 3)
    assert [row['status'] for row in rows] == ['complete_path', 'missing_invalid_or_inactive_daily_marks',
                                             'duplicate_or_cross_source_ohlc_disagreement']
    assert all(r['endpoint_compatible'] for r in rows)
    assert [r['path_marks'] for r in rows] == [3, 2, 2]


def test_fold_purges_at_exclusive_embargo_and_keeps_chronological_validation(study):
    days = [date(2022, 1, 1) + timedelta(days=n) for n in range(70)]
    params = {'fold_starts': [str(days[30]), str(days[60])], 'embargo_sessions': 5}
    rows = [dict(t=t, maturity_index=t+22) for t in range(48)]
    first, second = list(study.fold_masks(rows, days, params))
    assert first == (30, [0, 1, 2], list(range(30, 48)))
    assert second == (60, list(range(33)), [])
    assert rows[first[1][-1]]['maturity_index'] < 25 == rows[first[1][-1]+1]['maturity_index']


def test_training_only_transform_and_tie_aware_scores():
    train = np.column_stack([np.arange(1, 41), np.tile([.10, .25], 20)])
    test = np.array([[1e8, np.nan], [21., .25]])
    _, transformed, median, _ = preprocess(train, test)
    np.testing.assert_allclose(median, [20.5, .175])
    assert transformed[0, 1] == 5 and transformed[0, 2] == 0
    policy = json.loads(Path('config/phase26_probabilistic_risk_v1.json').read_text())
    y = np.arange(40) >= 20
    probabilities, _ = predict(train, y, np.array([[5., .10], [36., .10]]), policy)
    assert probabilities.shape == (2, 4)
    assert probabilities[0, 0] == probabilities[1, 0] == .5
    assert np.all(probabilities[1, 1:] > probabilities[0, 1:])
    result = discrimination(np.array([0, 1, 1, 0]), np.array([.2, .8, .2, .2]))
    assert result == {'auc': .75, 'average_precision': .75}
