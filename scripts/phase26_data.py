"""Dated formation, metadata-only admission, and the one sealed risk label."""
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import pyarrow as pa

from alpha_engine.features.analogue_library import action_maps, archive, attach, conflicts, valid_halt_archive
from alpha_engine.features.analogue_state import BASIS_START, window_indexes
from alpha_engine.features.phase6a_inputs import cited_universe
from alpha_engine.features.research_universe import LOCK
from alpha_engine.features.source import grid


def sources(app):
    _, identity, reference, raw = archive(app)
    grouped_root = app.data_dir / 'processed/massive_enrichment/development/daily_vwap'
    grouped = sorted(grouped_root.glob('????-??.parquet'))
    if not grouped or any(p.stem >= '2023-01' for p in grouped):
        raise ValueError('Grouped files are missing or cross the development boundary')
    return identity, reference, raw, grouped


def membership_files(reference, first_year):
    return [reference / f'membership_{year}.parquet' for year in range(first_year, LOCK.year)]


def terminal_flags(db, app, reference, first_year):
    dated = defaultdict(set)
    rows = db.execute('''SELECT DISTINCT share_class_figi, try_cast(substr(delisted_at_raw,1,10) AS DATE) AS ended
        FROM read_parquet(?) WHERE ref_session < ? AND NOT active_snapshot
        AND share_class_figi IS NOT NULL AND ended < ?''',
        [[str(p) for p in membership_files(reference, first_year)], LOCK, LOCK]).fetchall()
    for figi, ended in rows:
        dated[figi].add(ended)
    official = defaultdict(set)
    for cik, evidence in cited_universe(app).official.items():
        for item in evidence:
            if item.get('market_session') and item.get('basis') == 'cash_per_old_share':
                ended = date.fromisoformat(item['market_session'])
                if ended < LOCK:
                    official[int(cik)].add(ended)
    return dated, official


def formation(db, app, definition, identity, reference):
    start = date.fromisoformat(definition['first_formation_session'])
    horizon = definition['horizon_sessions']
    days, _, _ = grid(BASIS_START, LOCK)
    last = max(day for i, day in enumerate(days) if window_indexes(i, horizon, days))
    features = app.data_dir / 'reports/phase16a/formation.parquet'
    attach(db, identity)
    db.register('close_conflicts', conflicts(app))
    cursor = db.execute('''WITH sampled AS (
       SELECT * FROM read_parquet(?) WHERE state BETWEEN ? AND ?
       QUALIFY row_number() OVER (PARTITION BY state ORDER BY md5(? || segment), segment) <= ?
    ), spans AS (
       SELECT segment, min(ref_session) starts, max(end_day) ends FROM identity GROUP BY segment
    ), anchors AS (
       SELECT s.t, s.segment, count(i.ticker) matches,
           count_if(i.segment=s.segment AND i.cik=s.cik AND i.share_class_figi=s.figi
                    AND i.source_blob_sha256 IS NOT NULL) consistent
       FROM sampled s LEFT JOIN identity i ON i.ticker=s.ticker AND s.state>=i.ref_session AND s.state<i.end_day
       GROUP BY s.t, s.segment
    )
    SELECT row_number() OVER (ORDER BY s.t, s.segment) AS id, s.*, spans.starts, spans.ends,
           anchors.matches, anchors.consistent
    FROM sampled s LEFT JOIN spans USING(segment) JOIN anchors USING(t,segment)
    ORDER BY id''', [str(features), start, last, definition['sampling_salt'], definition['maximum_candidates_per_week']])
    columns = [col[0] for col in cursor.description]
    rows = [dict(zip(columns, r, strict=True)) for r in cursor.fetchall()]
    splits, ordinary, other, issuer_actions = action_maps(app, db, reference, LOCK)
    delistings, cash_terminals = terminal_flags(db, app, reference, start.year)
    halts = valid_halt_archive(app)
    for r in rows:
        t = r['t']
        if not r['state'] == days[t] or t < 20:
            raise ValueError('Formation session and reference grid disagree')
        entry, exit_, maturity = window_indexes(t, horizon, days)
        r.update(entry=days[entry], last_low=days[exit_ - 1], exit=days[exit_], maturity=days[maturity],
                 maturity_index=maturity, trailing_start=days[t-20])
        asset = r['ticker']

        def overlaps(group):
            return any(r['state'] < d <= r['exit'] for d in group)

        if r['matches'] != 1 or r['consistent'] != 1:
            r['status'] = 'ambiguous_or_unverified_dated_identity'
        elif overlaps(delistings[r['figi']] | cash_terminals[r['cik']]):
            r['status'] = 'known_terminal_or_cash_outcome_unresolved'
        elif r['ends'] <= r['exit']:
            r['status'] = 'identity_ended_before_or_at_exit'
        elif overlaps(splits[asset] | other[asset] | issuer_actions[r['cik']]):
            r['status'] = 'known_split_or_other_corporate_action'
        elif overlaps(ordinary[asset]):
            r['status'] = 'known_recurring_cash_ex_date'
        elif overlaps(halts):
            r['status'] = 'documented_broad_halt'
        else:
            r['status'] = 'needs_daily_metadata'
    return rows, days


def batches(rows, fields, raw, grouped, start, end):
    by_year = defaultdict(list)
    for row in rows:
        by_year[row['state'].year].append(row)
    for selected in by_year.values():
        left = min(row[start] for row in selected).isoformat()[:7]
        right = max(row[end] for row in selected).isoformat()[:7]
        if right >= '2023-01':
            raise ValueError('A price read would cross the outcome boundary')
        yield (pa.Table.from_pylist([{k: r[k] for k in fields} for r in selected]),
               [str(p) for p in raw if left <= p.stem <= right],
               [str(p) for p in grouped if left <= p.stem <= right])


def path_metadata(db, rows, days, raw, grouped, horizon):
    """Only keys, quality indicators, activity flags, and historical admission metadata."""
    db.register('sessions', pa.table({'session': list(days)}))
    eligible = [r for r in rows if r['status'] == 'needs_daily_metadata']
    marks = {}
    fields = ('id', 'ticker', 'segment', 'entry', 'last_low', 'exit')
    for windows, paths, group_paths in batches(eligible, fields, raw, grouped, 'entry', 'exit'):
        db.register('windows', windows)
        cursor = db.execute('''WITH raw_valid AS (
           SELECT p.ticker,p.session,count(*) copies,
                  bool_and(p.valid_ohlcv AND p.valid_window_start AND p.source_sha256 IS NOT NULL
                           AND p.volume>0 AND p.transaction_count>0) good
           FROM read_parquet(?) p SEMI JOIN windows w ON p.ticker=w.ticker AND p.session BETWEEN w.entry AND w.exit
           SEMI JOIN sessions USING(session) GROUP BY p.ticker,p.session
        ), disputed AS (
           SELECT DISTINCT ticker,session FROM read_parquet(?) WHERE grouped_open_conflict OR grouped_close_conflict
           UNION SELECT ticker,session FROM close_conflicts
        ), dated AS (
           SELECT w.id,p.session,p.copies,p.good,d.ticker IS NOT NULL disputed,
                  count(i.segment) identity_matches,count_if(i.segment=w.segment) identity_consistent
           FROM windows w JOIN raw_valid p ON p.ticker=w.ticker AND p.session BETWEEN w.entry AND w.exit
           LEFT JOIN disputed d ON d.ticker=p.ticker AND d.session=p.session
           LEFT JOIN identity i ON i.ticker=p.ticker AND p.session>=i.ref_session AND p.session<i.end_day
           GROUP BY ALL
        )
        SELECT w.id,
          count_if(p.copies=1 AND p.good AND NOT p.disputed AND p.identity_matches=1 AND p.identity_consistent=1
                   AND p.session<=w.last_low),
          count_if(p.disputed AND p.session<=w.last_low),
          count_if(p.copies>1 AND p.session<=w.last_low),
          count_if((p.identity_matches<>1 OR p.identity_consistent<>1) AND p.session<=w.last_low),
          count_if(p.copies=1 AND p.good AND NOT p.disputed AND p.identity_matches=1 AND p.identity_consistent=1
                   AND p.session=w.entry),
          count_if(p.copies=1 AND p.good AND NOT p.disputed AND p.identity_matches=1 AND p.identity_consistent=1
                   AND p.session=w.exit)
        FROM windows w LEFT JOIN dated p USING(id) GROUP BY w.id''', [paths, group_paths])
        marks.update({r[0]: r[1:] for r in cursor.fetchall()})
    for r in rows:
        counts = marks.get(r['id'])
        r['endpoint_compatible'] = False
        r['path_marks'] = 0
        if counts is None:
            continue
        n, disputed, duplicates, identity_errors, entry, exit_ = (v or 0 for v in counts)
        r['path_marks'] = n
        r['endpoint_compatible'] = entry == exit_ == 1
        if n == horizon:
            r['status'] = 'complete_path'
        elif identity_errors:
            r['status'] = 'ambiguous_or_changed_identity_on_path'
        elif duplicates or disputed:
            r['status'] = 'duplicate_or_cross_source_ohlc_disagreement'
        else:
            r['status'] = 'missing_invalid_or_inactive_daily_marks'


def describe(rows):
    return {'rows': len(rows), 'issuers': len({r['cik'] for r in rows}),
            'dates': len({r['state'] for r in rows}),
            'first': min((r['state'] for r in rows), default=None),
            'last': max((r['state'] for r in rows), default=None)}


def fold_masks(rows, days, policy):
    indices = {d: i for i, d in enumerate(days)}
    bounds = [indices[date.fromisoformat(d)] for d in policy['fold_starts']] + [len(days)]
    for low, high in zip(bounds[:-1], bounds[1:], strict=True):
        train = [i for i, r in enumerate(rows) if r['maturity_index'] < low - policy['embargo_sessions']]
        test = [i for i, r in enumerate(rows) if low <= r['t'] < high]
        yield low, train, test


def feasibility(rows, days, policy):
    complete = [r for r in rows if r['status'] == 'complete_path']
    endpoints = [r for r in rows if r['endpoint_compatible']]
    folds = []
    for start, train, test in fold_masks(complete, days, policy):
        trained, scored = [[complete[i] for i in index] for index in (train, test)]
        folds.append({'start': days[start], 'train': describe(trained), 'test': describe(scored),
                      'latest_train_maturity': max((r['maturity'] for r in trained), default=None),
                      'train_cutoff_exclusive': days[start-policy['embargo_sessions']]})
    oos = [r for r in complete if r['state'] >= date.fromisoformat(policy['fold_starts'][0])]
    windows = sorted({(r['entry'], r['last_low']) for r in oos})
    last = date.min
    disjoint = 0
    for entry, end in windows:
        if last < entry:
            disjoint += 1
            last = end
    blocks = len({r['t']//42 for r in oos})
    gate = all(f['train']['rows'] >= policy['min_train_rows'] and f['test']['rows'] >= policy['min_fold_rows']
               and f['test']['dates'] >= policy['min_fold_dates'] and f['test']['issuers'] >= policy['min_fold_issuers']
               for f in folds)
    gate &= disjoint >= policy['min_disjoint_validation_windows'] and blocks >= policy['min_validation_blocks_42_sessions']
    return {'formation': describe(rows), 'censor_reasons': dict(Counter(r['status'] for r in rows)), 'folds': folds,
            'oos': describe(oos), 'oos_disjoint_windows': disjoint, 'oos_calendar_blocks_42': blocks,
            'oos_calendar_blocks_63': len({r['t']//63 for r in oos}), 'structural_gate_passed': gate,
            'most_recent_maturity': max(r['maturity'] for r in rows), 'primary_outcome_values_read': 0,
            'target_compatibility': {'20_session_endpoint_quantiles': describe(endpoints),
                '20_session_maximum_adverse_excursion': describe(complete),
                '10_percent_path_breach_probability': describe(complete),
                '20_session_endpoint_expected_shortfall': describe(endpoints)}}


def add_trailing_features(db, rows, raw, grouped):
    fields = ('id', 'ticker', 'trailing_start', 'state')
    by_id = {}
    for windows, paths, group_paths in batches(rows, fields, raw, grouped, 'trailing_start', 'state'):
        db.register('windows', windows)
        data = db.execute('''WITH p AS (
          SELECT p.ticker,p.session,p.close,p.high,p.low
          FROM read_parquet(?) p SEMI JOIN windows w ON p.ticker=w.ticker AND p.session BETWEEN w.trailing_start AND w.state
          SEMI JOIN sessions USING(session) ANTI JOIN close_conflicts USING(ticker,session)
          WHERE p.valid_ohlcv AND p.valid_window_start AND p.source_sha256 IS NOT NULL AND p.volume>0
          QUALIFY count(*) OVER(PARTITION BY p.ticker,p.session)=1
        ), v AS (
          SELECT v.session,v.ticker,v.vwap FROM read_parquet(?) v SEMI JOIN windows w ON v.ticker=w.ticker AND v.session=w.state
          WHERE v.has_flat_file_symbol AND v.positive_grouped_activity AND NOT v.grouped_open_conflict
          AND NOT v.grouped_close_conflict AND v.vwap>0
          QUALIFY count(*) OVER(PARTITION BY v.ticker,v.session)=1
        ), h AS (
          SELECT w.id,w.state,p.session,p.close,p.high,p.low,
                 ln(p.close / lag(p.close) OVER(PARTITION BY w.id ORDER BY p.session)) AS ret
          FROM windows w JOIN p ON p.ticker=w.ticker AND p.session BETWEEN w.trailing_start AND w.state
        )
        SELECT h.id,CASE WHEN count(ret)=20 THEN sqrt(252*avg(pow(least(0,ret),2)) FILTER (WHERE ret IS NOT NULL)) END,
               CASE WHEN count(ret)=20 THEN avg(ln(high/low)) FILTER (WHERE ret IS NOT NULL) END,
               max(ln(close/vwap)) FILTER (WHERE vwap BETWEEN low AND high)
        FROM h JOIN windows w USING(id) LEFT JOIN v ON v.ticker=w.ticker AND v.session=h.state AND h.session=h.state
        GROUP BY h.id''', [paths, group_paths]).fetchall()
        by_id.update({r[0]: r[1:] for r in data})
    for r in rows:
        r['downside_20'], r['mean_log_range_20'], r['vwap_displacement'] = by_id.get(r['id'], (None, None, None))


def read_breaches(db, rows, raw, horizon, threshold):
    """Return precisely one binary indicator per sealed, complete path."""
    if any(r['status'] != 'complete_path' or r['maturity'] >= LOCK for r in rows):
        raise ValueError('An unsealed or censored row reached the outcome reader')
    found = {}
    fields = ('id', 'ticker', 'entry', 'last_low')
    for windows, paths, _ in batches(rows, fields, raw, [], 'entry', 'last_low'):
        db.register('windows', windows)
        data = db.execute('''WITH valid AS (
          SELECT w.id,p.session,w.entry,p.low,CASE WHEN p.session=w.entry THEN p.open END AS entry_open
          FROM read_parquet(?) p JOIN windows w ON p.ticker=w.ticker AND p.session BETWEEN w.entry AND w.last_low
          SEMI JOIN sessions USING(session) WHERE p.valid_ohlcv AND p.valid_window_start AND p.source_sha256 IS NOT NULL
            AND p.volume>0 AND p.transaction_count>0 AND isfinite(p.low) AND p.low>0
        )
        SELECT id,count(*) n,count(DISTINCT session) n_sessions,
          CASE WHEN isfinite(max(entry_open)) AND max(entry_open)>0
               THEN min(low)/max(entry_open) <= 1-? END AS breach
        FROM valid GROUP BY id''', [paths, threshold]).fetchall()
        for key, n, n_sessions, breach in data:
            if n != horizon or n_sessions != horizon or breach is None or key in found:
                raise ValueError('Actual reads disagreed with the frozen complete-path manifest')
            found[key] = int(breach)
    if len(found) != len(rows):
        raise ValueError('Some sealed risk labels were unavailable')
    return found
