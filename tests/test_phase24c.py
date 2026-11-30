from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import phase24c_formation as phase
    return phase


def simple_calendar():
    first = date(2022, 11, 1)
    days = [first + timedelta(days=i) for i in range(70)]
    opens = [datetime(day.year, day.month, day.day, 14, 30, tzinfo=UTC) for day in days]
    closes = [start + timedelta(minutes=390) for start in opens]
    return days, opens, closes


def test_reaction_maturity_entry_exit_are_strictly_ordered(study):
    days, opens, closes = simple_calendar()
    rows = [{'event_id': 'known', 'cik': 1, 'target_index': 1, 'acceptance_at': opens[1] - timedelta(hours=1),
             'maturity_at': opens[2]}]
    policy = {'entry_offset_sessions_from_reaction': 2, 'horizon_sessions': 20, 'maturity_sessions_after_exit': 1,
              'require_full_entry_and_exit_sessions': True}
    (r,), excluded = study.window_schedule(rows, days, opens, closes, policy)
    assert not excluded
    assert r['information_at'] == opens[2]
    assert r['entry_at'] == opens[3]
    assert r['exit_at'] == opens[23]
    assert r['hold_maturity_at'] == opens[24]
    rows[0]['maturity_at'] = r['entry_at']
    with pytest.raises(ValueError, match='clocks overlap'):
        study.window_schedule(rows, days, opens, closes, policy)


def test_related_issuer_episodes_half_sessions_and_holdout(study):
    days, opens, closes = simple_calendar()
    closes[30] -= timedelta(hours=3)

    def event(i, cik):
        return {'event_id': str(i), 'cik': cik, 'target_index': i, 'acceptance_at': opens[i] - timedelta(hours=1),
                'maturity_at': opens[i+1]}

    policy = {'entry_offset_sessions_from_reaction': 2, 'horizon_sessions': 20, 'maturity_sessions_after_exit': 1,
              'require_full_entry_and_exit_sessions': True}
    kept, excluded = study.window_schedule([event(0, 1), event(8, 2), event(21, 1), event(23, 1), event(38, 3)],
                                           days, opens, closes, policy)
    assert [r['event_id'] for r in kept] == ['0', '23']
    assert excluded == {'overlapping_same_issuer_episode': 1, 'short_entry_or_exit_session': 1,
                        'planned_maturity_touches_holdout': 1}


def test_fold_purges_overlap_and_labels_maturing_at_first_forecast(study):
    days, opens, _ = simple_calendar()

    def row(exit_, maturity, info, quarter='2021Q1', status='compatible'):
        return {'cik': 1, 'exit_index': exit_, 'hold_maturity_at': opens[maturity],
                'information_at': opens[info], 'information_index': info, 'entry_quarter': quarter, 'path_status': status}

    rows = [row(5, 6, 1), row(6, 10, 1), row(9, 9, 1), row(7, 8, 1, status='incomplete'),
            row(31, 32, 10, '2021Q2')]
    [(_, fit, test)] = list(study.planned_folds(rows, {'evaluation_quarters': ['2021Q2'], 'embargo_sessions': 1}))
    assert fit == [0]
    assert test == [4]


def test_calendar_concentration_alone_can_keep_future_prices_closed(study):
    base = datetime(2021, 1, 1, tzinfo=UTC)
    rows = [{'entry_quarter': '2021Q1', 'path_status': 'compatible', 'cik': 999, 'entry_index': 1,
             'information_index': 0, 'exit_index': 21, 'information_at': base, 'hold_maturity_at': base}]
    for d, count in [(30, 90), (55, 10)]:
        for i in range(count):
            rows.append({'entry_quarter': '2021Q2', 'path_status': 'compatible', 'cik': i,
                         'entry_index': d, 'information_index': d - 1, 'exit_index': d + 20,
                         'information_at': base + timedelta(days=d), 'hold_maturity_at': base + timedelta(days=d+21)})
    p = {'evaluation_quarters': ['2021Q2'], 'embargo_sessions': 1, 'minimum_events_per_entry_date': 8,
         'feasibility': {'planning_block_sessions': 21, 'rank_gain_assumed_block_sd': .06,
                         'rank_gain_stress_block_sd': .10, 'alpha': .05, 'power': .8,
                         'minimum_fit_events_per_fold': 1, 'minimum_fit_issuers_per_fold': 1,
                         'minimum_validation_events': 100, 'minimum_validation_issuers': 90,
                         'minimum_scored_entry_dates': 2, 'minimum_validation_quarters': 1,
                         'maximum_quarter_share': 1., 'minimum_effective_calendar_units': 1.5}}
    result = study.readiness(rows, p)
    assert result['disjoint_holds'] == 2
    assert result['date_weighted21_session_kish'] == 2.
    assert result['episode_weighted21_session_kish'] == pytest.approx(1 / (.9**2 + .1**2))
    assert not result['passed_exploratory_metadata_gate']
    assert [k for k, v in result['checks'].items() if not v] == ['effective_calendar_units']


def test_path_metadata_ignores_unneeded_price_columns_and_flags_disputes(study, tmp_path):
    from types import SimpleNamespace
    start, end = date(2021, 2, 1), date(2021, 2, 2)
    grouped = tmp_path / 'processed/massive_enrichment/development/daily_vwap'
    grouped.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([
        {'ticker': 'ABC', 'session': end, 'grouped_open_conflict': True, 'grouped_close_conflict': False},
    ]), grouped / '2021-02.parquet')
    market = tmp_path / '2021-02.parquet'

    def mark(ticker, day):
        return {'ticker': ticker, 'session': day, 'valid_ohlcv': True, 'valid_window_start': True,
                'source_sha256': 'a'*64, 'volume': 100., 'transaction_count': 1}

    pq.write_table(pa.Table.from_pylist([mark(s, d) for s in ('ABC', 'IWM') for d in (start, end)]
                                       + [mark('IWM', end)]), market)
    with duckdb.connect(config={'threads': 1}) as db:
        db.register('trading_days', pa.table({'session': [start, end]}))
        db.execute('CREATE TABLE conflicts(ticker VARCHAR, session DATE)')
        result, _ = study.compatible_marks(db, SimpleNamespace(data_dir=tmp_path), [{
            'event_id': 'case', 'ticker': 'ABC', 'information_session': start, 'exit_session': end,
        }], [str(market)])
    assert result == {'case': {'ABC': (2, 0, 1), 'IWM': (1, 1, 0)}}
