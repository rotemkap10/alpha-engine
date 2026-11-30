"""Verified development-only initial reaction and future endpoint projections."""
from pathlib import Path
import re

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from phase24_formation import LOCK, load, pinned_paths
from phase24b_data import verify_and_prepare
from phase24c_formation import form, planned_folds


def verify_formation(app, db, policy, original_policy):
    prepared = verify_and_prepare(app, db, load(Path('config/phase24b_exploratory_v1.json')),
                                  Path('config/phase24_filing_reaction_v1.json'))
    c = load(original_policy)
    root = app.data_dir / 'reports/phase24c'
    original = load(root / 'feasibility.json')
    rows, evidence = form(app, db, c, prepared=prepared)
    if rows != pq.read_table(root / 'formation.parquet').to_pylist():
        raise ValueError('Phase 24C window, identity, feature or censor rows did not reproduce exactly')
    for k in ('path_status_counts', 'readiness', 'scheduler_screens', 'grouped_forward_metadata_sha256', 'catalyst_overlap'):
        if evidence[k] != original[k]:
            raise ValueError(f'Phase 24C outcome-blind evidence changed: {k}')
    if not rows or len(rows) > policy['bounded_computation']['maximum_formation_rows']:
        raise ValueError('Empty or unbounded Phase 24C roster')
    h = policy['inherited_contract']
    if any(not (r['magnitude_fit_last_maturity'] < r['acceptance_at'] < r['maturity_at'] == r['information_at']
                < r['entry_at'] < r['exit_at'] < r['hold_maturity_at'] and r['hold_maturity_at'].date() < LOCK
                and r['target_index'] + h['reaction_available_sessions'] == r['information_index']
                and r['entry_index'] - r['target_index'] == h['entry_offset_sessions']
                and r['exit_index'] - r['entry_index'] == h['horizon_sessions']) for r in rows):
        raise ValueError('An information clock or holding endpoint fails the temporal contract')
    inherited_features = {r['event_id']: r for r in prepared[0]}
    raw = []
    for r in rows:
        prior = inherited_features[r['event_id']]
        volatility = prior['features']['vol_excess']
        items = {v.strip() for v in prior['items'].split(',')}
        if not np.isfinite(volatility) or volatility <= 0 or not np.isfinite(r['expected_magnitude_log']):
            raise ValueError('Missing essential pre-acceptance scale input')
        raw.append({
            'momentum': r['past_20_session_stock_log_momentum'],
            'log_expected_magnitude': np.log(r['expected_magnitude_log']),
            'log_excess_volatility': np.log(volatility),
            'additional_reg_fd': '7.01' in items, 'additional_substantive_item': bool(items - {'', '2.02', '7.01', '9.01'}),
            'after_close': r['time_bucket'] == 'after_close', 'non_session': r['time_bucket'] == 'non_session',
        })
    folds = list(planned_folds(rows, c))
    if any(len(fit) != prior['fit_events'] or len(test) != prior['planned_validation_events']
           for (_, fit, test), prior in zip(folds, original['readiness']['folds'], strict=True)):
        raise ValueError('The original expanding-window purges did not reproduce')
    return rows, raw, folds, {
        'original_phase24c_formation_rows_reproduced': len(rows),
        'original_phase24c_gate_still_failed': True,
        'ready_paths': evidence['path_status_counts']['compatible'],
        'path_status_counts': evidence['path_status_counts'],
        'source_acceptance_samples_verified': evidence['phase24_original_sec_samples_verified'],
        'last_hold_maturity': evidence['last_hold_maturity'],
        'verification_forward_numerical_fields': [],
        'prior_effective_calendar_units': evidence['readiness']['effective_information_for_planning'],
        'frozen_rank_date_count': evidence['readiness']['scored_entry_dates'],
        'frozen_primary_validation_count': evidence['readiness']['validation_events_on_common_rank_dates'],
        'four_catalyst_families_overlap': evidence['catalyst_overlap'],
        'baseline_risk_denominator': policy['inherited_contract']['prediction_magnitude'],
    }


def validate_files(files):
    dates = [Path(p).stem for p in files]
    if (not dates or len(set(dates)) != len(dates)
            or any(not re.fullmatch(r'\d{4}-(0[1-9]|1[0-2])', d) or not '2019-11' <= d < '2023-01' for d in dates)):
        raise ValueError('Archive selection includes a missing, duplicate or locked month')
    return files


def verified_raw_marks(db, files, keys, column):
    if column not in ('open', 'close'):
        raise ValueError('Unexpected projection')
    db.register('p24d_mark_keys', pa.Table.from_pylist([{'ticker': t, 'session': d} for t, d in sorted(keys)]))
    sql = f"""SELECT p.ticker,p.session,min(p.{column}),min(p.source_sha256)
        FROM read_parquet(?) p SEMI JOIN p24d_mark_keys k USING(ticker,session)
        ANTI JOIN conflicts c USING(ticker,session)
        WHERE p.session>=DATE '2019-11-01' AND p.session<DATE '2023-01-01'
        GROUP BY p.ticker,p.session
        HAVING count(*)=1 AND bool_and(p.valid_ohlcv AND p.valid_window_start AND p.volume>0
            AND p.transaction_count>0 AND p.source_sha256 IS NOT NULL
            AND isfinite(p.{column}) AND p.{column}>0)"""
    marked = {(ticker, day): (value, digest) for ticker, day, value, digest in db.execute(sql, [validate_files(files)]).fetchall()}
    if set(marked) != keys:
        raise ValueError(f'Eligible {column} mark mismatch: {len(marked)} unique positive marks for {len(keys)} keys')
    return marked


def signed_initial_reactions(app, db, rows):
    if any(not r['prev_session'] < r['decision_session'] < r['information_at'].date() < LOCK for r in rows):
        raise ValueError('Initial price projection crosses a forbidden date')
    closes = verified_raw_marks(db, pinned_paths(app), {(ticker, r['decision_session']) for r in rows
                                                       for ticker in (r['ticker'], 'IWM')}, 'close')
    keys = {(ticker, r['prev_session']) for r in rows for ticker in (r['ticker'], 'IWM')}
    db.register('p24d_prior_keys', pa.Table.from_pylist([{'ticker': t, 'session': d} for t, d in sorted(keys)]))
    raw_previous = db.execute("""SELECT p.ticker,p.session,p.close FROM p24_trailing p
        SEMI JOIN p24d_prior_keys k USING(ticker,session) WHERE p.session<DATE '2023-01-01'
    """).fetchall()
    prior = {(ticker, day): value for ticker, day, value in raw_previous}
    if len(raw_previous) != len(keys) or set(prior) != keys:
        raise ValueError('Initial reaction lacks a uniquely verified preceding price')
    reaction = np.array([
        np.log(closes[r['ticker'], r['decision_session']][0] / prior[r['ticker'], r['prev_session']])
        - np.log(closes['IWM', r['decision_session']][0] / prior['IWM', r['prev_session']]) for r in rows
    ])
    evidence = pq.read_table(app.data_dir / 'reports/phase24b/out-of-sample.parquet',
                             columns=['event_id', 'magnitude_log']).to_pylist()
    magnitude = {r['event_id']: r['magnitude_log'] for r in evidence}
    original = np.array([magnitude[r['event_id']] for r in rows])
    if not np.isfinite(reaction).all() or not np.allclose(abs(reaction), original, atol=1e-12, rtol=0):
        raise ValueError('Signed initial reaction does not reconcile to the sealed Phase 24B magnitude')
    return reaction, len(keys) + len(closes)


def subsequent_outcomes(app, db, rows, integrity):
    """Only preverified endpoints and all stages strictly before the holdout."""
    if integrity['verification_forward_numerical_fields'] or not integrity['original_phase24c_gate_still_failed']:
        raise ValueError('Required outcome-blind checks or predecessor decision are missing')
    valid = [r for r in rows if r['path_status'] == 'compatible']
    if not valid or len(valid) != integrity['ready_paths']:
        raise ValueError('Compatible path count disagrees with the integrity receipt')
    if any(not r['information_at'] < r['entry_at'] < r['exit_at'] < r['hold_maturity_at']
           or r['hold_maturity_at'].date() >= LOCK for r in valid):
        raise ValueError('At least one prospective endpoint is unsafe')
    keys = {(ticker, r[k]) for r in valid for ticker in (r['ticker'], 'IWM') for k in ('entry_session', 'exit_session')}
    marks = verified_raw_marks(db, pinned_paths(app), keys, 'open')
    labels, provenance = [], []
    for r in rows:
        if r['path_status'] != 'compatible':
            labels.append([np.nan, np.nan])
            provenance.append((None, None))
            continue
        start, end = r['entry_session'], r['exit_session']
        a, b = marks[r['ticker'], start], marks[r['ticker'], end]
        ma, mb = marks['IWM', start], marks['IWM', end]
        if a[1] != ma[1] or b[1] != mb[1]:
            raise ValueError('Issuer and benchmark endpoint vintages differ')
        labels.append([b[0] / a[0] - 1, mb[0] / ma[0] - 1])
        provenance.append((a[1], b[1]))
    return np.array(labels), provenance, len(keys)
