"""Reproduce and verify the authorized roster before materializing magnitudes."""
from datetime import timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.storage import Store
from alpha_engine.features.analogue_library import sha
from phase24_formation import LOCK, anchors, calendar, load, pinned_paths, prepare, read_filings, source_audit


def verify_roster(rows, sealed, cal, policy):
    if not rows or len(rows) != len(sealed) or len(rows) != policy['original_roster_events'] or len(rows) > policy['maximum_events']:
        raise ValueError('Reformed eligible roster count differs from the sealed count or exceeds budget')
    indexed = {r['event_id']: r for r in rows}
    if len(indexed) != len(rows) or len({r['event_id'] for r in sealed}) != len(sealed):
        raise ValueError('Duplicate episode in the sealed or reformed roster')
    days = [d.date() for d in cal.sessions]
    opens = [cal.session_open(d).to_pydatetime() for d in cal.sessions]
    closes = [cal.session_close(d).to_pydatetime() for d in cal.sessions]
    for original in sealed:
        r = indexed.get(original['event_id'])
        if not r or any(r.get(k) != v for k, v in original.items()):
            raise ValueError(f'Sealed event provenance changed: {original["event_id"]}')
        j = r['target_index']
        if not (r['figi'] and r['identity_sha256'] and not r['later_action_censor']
                and days[j - 21] == r['trail_start'] and days[j - 1] == r['prev_session']
                and days[j] == r['decision_session'] and days[j + 1] < LOCK
                and closes[j - 1] <= r['acceptance_at'] < opens[j]
                and closes[j] < r['maturity_at'] == opens[j + 1]
                and closes[j - 1] - opens[j - 1] == closes[j] - opens[j] == timedelta(minutes=390)):
            raise ValueError(f'Clock, action or identity guard failed: {r["event_id"]}')
    return [indexed[r['event_id']] for r in sealed], days


def crosscheck_grouped_closes(app, db, rows):
    """Check retained provider discrepancy flags without extracting target closes."""
    root = app.data_dir / 'processed/massive_enrichment/development/daily_vwap'
    files = sorted(p for p in root.glob('????-??.parquet') if '2019-11' <= p.stem < '2023-01')
    if not files:
        raise ValueError('Missing retained Massive close-discrepancy sidecar')
    db.register('close_check_windows', pa.Table.from_pylist([
        {k: r[k] for k in ('event_id', 'cik', 'ticker', 'trail_start', 'prev_session', 'decision_session')} for r in rows
    ]))
    checks = db.execute("""SELECT e.event_id,e.cik,g.ticker,g.session,
                 g.session>=e.prev_session AS endpoint,p.close
           FROM read_parquet(?) g JOIN close_check_windows e
             ON (g.ticker=e.ticker OR g.ticker='IWM') AND g.session BETWEEN e.trail_start AND e.decision_session
           LEFT JOIN p24_trailing p ON p.ticker=g.ticker AND p.session=g.session AND g.session<e.prev_session
           WHERE g.session<DATE '2023-01-01' AND g.grouped_close_conflict
           ORDER BY e.event_id,g.ticker,g.session
    """, [list(map(str, files))]).fetchall()
    if any(endpoint for _, _, _, _, endpoint, _ in checks):
        raise ValueError('An unresolved grouped-feed close conflict touches a target endpoint')
    corroborated = []
    if checks:
        with Store(app.data_dir, app.batch_size, resources=app.storage, read_only=True) as source:
            for event_id, cik, ticker, day, _, close in checks:
                evidence = source.query("""SELECT p.close,p.payload_sha256 FROM daily_prices p
                    JOIN securities_master s USING(security_id)
                    WHERE p.session=? AND p.session < ? AND s.ticker=?
                      AND (s.cik=? OR (s.benchmark AND s.ticker='IWM'))
                      AND p.provider='alpaca' AND p.adjustment='alpaca_sip_raw_ny_daily_vendor_volume'
                """, [day, LOCK, ticker, cik])
                if (close is None or len(evidence) != 1 or not evidence[0]['payload_sha256']
                        or evidence[0]['close'] != close):
                    raise ValueError(f'Unresolved trailing grouped close conflict for {event_id} on {day}')
                corroborated.append({'event_id': event_id, 'ticker': ticker, 'session': day,
                                     'independent_alpaca_payload_sha256': evidence[0]['payload_sha256']})
    return {'monthly_sidecar_sha256': {p.name: sha(p) for p in files},
            'corroborated_trailing_cases': corroborated, 'flagged_target_endpoints': 0}


def verify_and_prepare(app, db, policy, predecessor_policy):
    original = app.data_dir / 'reports/phase24'
    prior = load(original / 'feasibility.json')
    p24 = load(predecessor_policy)
    cal = calendar()
    filings, _ = read_filings(app, p24)
    cases, source_counts = anchors(filings, cal, p24)
    proposed, market = prepare(app, db, cases, cal, p24)
    source = source_audit(app, filings, proposed, p24)
    if (source['exact_raw_archive_sample_matches'] != source['raw_archive_sample_cases']
            or source != prior['source_audit'] or market != prior['market_scope'] or source_counts != prior['source_scope']):
        raise ValueError('Original eligibility counts or raw acceptance audit did not reproduce')
    rows, dates = verify_roster(proposed, pq.read_table(original / 'eligible-episodes.parquet').to_pylist(), cal, policy)
    grouped_close_audit = crosscheck_grouped_closes(app, db, rows)
    db.register('short_lookback', pa.Table.from_pylist([
        {'event_id': r['event_id'], 'ticker': r['ticker'], 'first_date': dates[r['target_index'] - 6],
         'last_date': r['prev_session']} for r in rows
    ]))
    short_volatility = db.execute("""WITH periods AS (
         SELECT k.event_id, a.session, ln(a.close / m.close) AS relative_log_close
         FROM short_lookback k
         JOIN p24_trailing a ON a.ticker=k.ticker AND a.session BETWEEN k.first_date AND k.last_date
         JOIN p24_trailing m ON m.ticker='IWM' AND a.session=m.session
       ), moves AS (
         SELECT event_id,relative_log_close-lag(relative_log_close)
           OVER (PARTITION BY event_id ORDER BY session) AS reaction
         FROM periods
       )
       SELECT event_id,stddev_samp(reaction) FROM moves GROUP BY event_id HAVING count(reaction)=5
    """).fetchall()
    volatility = dict(short_volatility)
    for r in rows:
        v = volatility.get(r['event_id'])
        if v is None or not np.isfinite(v) or any(x is None or not np.isfinite(x) for x in r['features'].values()):
            raise ValueError(f'Missing finite pre-event inputs for {r["event_id"]}')
        r['features']['vol_excess5'] = v
    return rows, {
        'roster_events_verified': len(rows), 'exact_acceptance_archive_samples': source['archive_sample'],
        'known_separate_public_minutes_on_roster': source['matched_eligible_known_public_minutes'],
        'formation_exclusions': dict(market['excluded']), 'filing_clock_and_repeated_episode_exclusions':
        dict(source_counts['clock_and_duplicate_exclusions']), 'market_month_paths': [Path(f).name for f in pinned_paths(app)],
        'target_source': 'Massive raw daily valid bars, unique per ticker and XNYS session',
        'last_target_session': max(r['decision_session'] for r in rows),
        'last_label_maturity': max(r['maturity_at'] for r in rows),
        'first_target_session': min(r['decision_session'] for r in rows),
        'earliest_filing_acceptance': min(r['acceptance_at'] for r in rows),
        'max_prior_close_session': max(r['prev_session'] for r in rows),
        'missing_core_features': 0, 'no_restated_financial_predictors': True,
        'grouped_close_audit': grouped_close_audit,
    }


def development_targets(app, db, rows):
    files = pinned_paths(app)
    if not files or any(not '2019-11' <= Path(p).stem < '2023-01' for p in files):
        raise ValueError('Unexpected numerical source file outside the registered development window')
    if not rows or any(not r['prev_session'] < r['decision_session'] < r['maturity_at'].date() < LOCK for r in rows):
        raise ValueError('Incompatible label maturity or locked historical row')
    episodes = pa.Table.from_pylist([{k: r[k] for k in ('event_id', 'ticker', 'prev_session', 'decision_session')} for r in rows])
    db.register('verified_episodes', episodes)
    response = db.execute("""WITH keys AS (
        SELECT ticker,decision_session AS session FROM verified_episodes
        UNION SELECT 'IWM',decision_session FROM verified_episodes
      ), raw_marks AS (
        SELECT p.ticker,p.session,p.close,p.valid_ohlcv,p.valid_window_start,p.source_sha256,p.volume
        FROM read_parquet(?) p SEMI JOIN keys k USING(ticker,session)
        ANTI JOIN conflicts c USING(ticker,session)
        WHERE p.session>=DATE '2020-01-01' AND p.session<DATE '2023-01-01'
      ), valid_marks AS (
        SELECT ticker,session,min(close) AS close
        FROM raw_marks GROUP BY ticker,session
        HAVING count(*)=1 AND bool_and(valid_ohlcv AND valid_window_start
            AND source_sha256 IS NOT NULL AND volume>0 AND isfinite(close) AND close>0)
      )
      SELECT e.event_id,abs(ln(n.close / a.close) - ln(m.close / b.close)) AS magnitude
      FROM verified_episodes e
      JOIN valid_marks n ON n.ticker=e.ticker AND n.session=e.decision_session
      JOIN valid_marks m ON m.ticker='IWM' AND m.session=e.decision_session
      JOIN p24_trailing a ON a.ticker=e.ticker AND a.session=e.prev_session
      JOIN p24_trailing b ON b.ticker='IWM' AND b.session=e.prev_session
    """, [files]).fetchall()
    by_event = dict(response)
    if len(response) != len(rows) or len(by_event) != len(rows):
        raise ValueError(f'Numerical target mismatch: {len(by_event)} valid and unique for {len(rows)} certified episodes')
    target = np.array([by_event[r['event_id']] for r in rows])
    if not np.isfinite(target).all() or np.any(target < 0):
        raise ValueError('Invalid absolute reaction magnitude')
    return target
