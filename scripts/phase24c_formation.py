"""Outcome-blind formation and source checks for the Phase 24C trial."""
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.features.analogue_library import action_maps, archive, cited_universe, sha, valid_halt_archive
from alpha_engine.features.filing_reaction_diagnostics import intervals
from phase19_formation import kish, link_identities
from phase24_formation import LOCK, calendar, load, pinned_paths, quarter
from phase24b_data import verify_and_prepare


def phase24b_predictions(data):
    root = data / 'reports/phase24b'
    folds = {r['quarter']: datetime.fromisoformat(r['fit_last_maturity'])
             for r in load(root / 'results.json')['folds']}
    rows = pq.read_table(root / 'out-of-sample.parquet',
                         columns=['event_id', 'cik', 'form', 'quarter', 'acceptance_at', 'decision_session',
                                  'maturity_at', 'magnitude_log', 'B', 'D']).to_pylist()
    if len({r['event_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate out-of-fold forecast case')
    if any(not folds[r['quarter']] < r['acceptance_at'] < r['maturity_at'] or r['maturity_at'].date() >= LOCK
           for r in rows):
        raise ValueError('An inherited prediction is unpurged or crosses the historical boundary')
    return rows, folds


def window_schedule(rows, days, opens, closes, policy):
    excluded = Counter()
    roster = []
    last = {}
    for r in sorted(rows, key=lambda r: (r['target_index'], r['acceptance_at'], r['event_id'])):
        t = r['target_index']
        known = t + 1
        enter = t + policy['entry_offset_sessions_from_reaction']
        exit_ = enter + policy['horizon_sessions']
        maturity = exit_ + policy['maturity_sessions_after_exit']
        if maturity >= len(days) or days[maturity] >= LOCK:
            excluded['planned_maturity_touches_holdout'] += 1
            continue
        if policy['require_full_entry_and_exit_sessions'] and any(
                closes[j] - opens[j] != timedelta(minutes=390) for j in (enter, exit_)):
            excluded['short_entry_or_exit_session'] += 1
            continue
        if known <= last.get(r['cik'], -1):
            excluded['overlapping_same_issuer_episode'] += 1
            continue
        if not (r['maturity_at'] == opens[known] and closes[t] < opens[known] < opens[enter] < opens[exit_] < opens[maturity]):
            raise ValueError(f'Events and execution clocks overlap for {r["event_id"]}')
        last[r['cik']] = exit_
        roster.append({
            **r, 'information_index': known, 'entry_index': enter, 'exit_index': exit_,
            'information_at': opens[known], 'entry_at': opens[enter], 'exit_at': opens[exit_],
            'hold_maturity_at': opens[maturity], 'entry_session': days[enter], 'exit_session': days[exit_],
            'information_session': days[known], 'entry_quarter': quarter(days[enter]),
        })
    return roster, dict(excluded)


def dated_terminal_flags(db, app, reference):
    membership = [str(reference / f'membership_{year}.parquet') for year in (2020, 2021, 2022)]
    flags = defaultdict(set)
    for figi, day in db.execute("""SELECT DISTINCT share_class_figi,try_cast(substr(delisted_at_raw,1,10) AS DATE)
          FROM read_parquet(?) WHERE ref_session<DATE '2023-01-01' AND active_snapshot=false
          AND share_class_figi IS NOT NULL AND try_cast(substr(delisted_at_raw,1,10) AS DATE)<DATE '2023-01-01'
    """, [membership]).fetchall():
        flags[figi].add(day)
    official = defaultdict(set)
    for cik, sources in cited_universe(app).official.items():
        for value in sources:
            if value.get('market_session') and value.get('basis') == 'cash_per_old_share':
                day = date.fromisoformat(value['market_session'])
                if day < LOCK:
                    official[int(cik)].add(day)
    return flags, official


def compatible_marks(db, app, rows, paths, *, lower_bound=date(2021, 1, 1)):
    """Summarize forward path metadata without selecting numerical prices."""
    keys = ('event_id', 'ticker', 'information_session', 'exit_session')
    db.register('p24c_path_windows', pa.Table.from_pylist([{k: r[k] for k in keys} for r in rows]))
    root = app.data_dir / 'processed/massive_enrichment/development/daily_vwap'
    grouped = sorted(str(p) for p in root.glob('????-??.parquet') if lower_bound.isoformat()[:7] <= p.stem < '2023-01')
    if not grouped:
        raise ValueError('The retained grouped-market conflict flags are unavailable')
    rows = db.execute("""WITH ranges AS (
         SELECT event_id,ticker,information_session,exit_session FROM p24c_path_windows
         UNION ALL SELECT event_id,'IWM',information_session,exit_session FROM p24c_path_windows
       ), quality AS (
         SELECT p.ticker,p.session,count(*) AS copies,
                bool_and(p.valid_ohlcv AND p.valid_window_start AND p.source_sha256 IS NOT NULL
                         AND p.volume>0 AND p.transaction_count>0) AS valid
         FROM read_parquet(?) p SEMI JOIN ranges r
           ON p.ticker=r.ticker AND p.session BETWEEN r.information_session AND r.exit_session
         SEMI JOIN trading_days ON trading_days.session=p.session
         ANTI JOIN conflicts c USING(ticker,session)
         WHERE p.session>=? AND p.session<DATE '2023-01-01'
         GROUP BY p.ticker,p.session
       ), disputed AS (
         SELECT ticker,session FROM read_parquet(?) WHERE session>=?
           AND session<DATE '2023-01-01' AND (grouped_open_conflict OR grouped_close_conflict)
       )
       SELECT r.event_id,r.ticker,count_if(q.copies=1 AND q.valid),
              count_if(q.copies>1),count_if(d.ticker IS NOT NULL)
       FROM ranges r LEFT JOIN quality q ON q.ticker=r.ticker AND q.session BETWEEN r.information_session AND r.exit_session
       LEFT JOIN disputed d ON d.ticker=q.ticker AND d.session=q.session
       GROUP BY r.event_id,r.ticker
    """, [paths, lower_bound, grouped, lower_bound]).fetchall()
    evidence = {}
    for event, ticker, good, duplicate, disputed in rows:
        evidence.setdefault(event, {})[ticker] = (good, duplicate, disputed)
    return evidence, {Path(p).name: sha(p) for p in grouped}


def vet_future_paths(app, db, rows, *, lower_bound=date(2021, 1, 1)):
    _, _, reference, _ = archive(app)
    linked = link_identities(db, rows)
    splits, regular, other, official = action_maps(app, db, reference, LOCK)
    terminal, official_terminals = dated_terminal_flags(db, app, reference)
    halts = valid_halt_archive(app)
    candidates = []
    for r in rows:
        identity = linked.get(r['event_id'])
        if not identity or any(identity[k] != r[k] for k in ('figi', 'ticker', 'identity_sha256')):
            raise ValueError(f'Original dated security identity changed for {r["event_id"]}')
        start, end = r['decision_session'], r['exit_session']
        ticker = r['ticker']

        def within(dates):
            return any(start < day <= end for day in dates)

        r['ordinary_ex_date'] = within(regular[ticker] | regular['IWM'])
        r['identity_segment'] = identity['segment']
        if within(terminal[r['figi']] | official_terminals[r['cik']]):
            r['path_status'] = 'known_terminal_listing_or_cash_action'
        elif identity['identity_end'] <= end:
            r['path_status'] = 'identity_not_continuous_through_exit'
        elif within(splits[ticker] | splits['IWM'] | other[ticker] | other['IWM'] | official[r['cik']] | halts):
            r['path_status'] = 'known_split_special_action_or_halt'
        else:
            candidates.append(r)
    flags, grouped_hashes = (compatible_marks(db, app, candidates, pinned_paths(app), lower_bound=lower_bound)
                             if candidates else ({}, {}))
    for r in candidates:
        statuses = flags.get(r['event_id'], {})
        needed = r['exit_index'] - r['information_index'] + 1
        asset, market = (statuses.get(ticker, (0, 0, 0)) for ticker in (r['ticker'], 'IWM'))
        if asset[2] or market[2]:
            r['path_status'] = 'disputed_grouped_open_or_close'
        elif asset[1] or market[1]:
            r['path_status'] = 'duplicate_market_or_issuer_mark'
        elif market[0] != needed:
            r['path_status'] = 'incomplete_iwm_active_path'
        elif asset[0] != needed:
            r['path_status'] = 'incomplete_issuer_active_path'
        else:
            r['path_status'] = 'compatible'
    return grouped_hashes


def planned_folds(rows, policy):
    for q in policy['evaluation_quarters']:
        validation = [i for i, r in enumerate(rows) if r['entry_quarter'] == q]
        if not validation:
            yield q, [], []
            continue
        cut = min(rows[i]['information_at'] for i in validation)
        first = min(rows[i]['information_index'] for i in validation)
        embargo = policy['embargo_sessions']
        fit = [i for i, r in enumerate(rows) if r['path_status'] == 'compatible'
               and r['entry_quarter'] < q and r['exit_index'] + embargo < first and r['hold_maturity_at'] < cut]
        yield q, fit, validation


def readiness(rows, policy):
    gates = policy['feasibility']
    dates = Counter(r['entry_index'] for r in rows if r['path_status'] == 'compatible'
                    and r['entry_quarter'] in policy['evaluation_quarters'])
    score = [r for r in rows if r['path_status'] == 'compatible' and r['entry_quarter'] in policy['evaluation_quarters']
             and dates[r['entry_index']] >= policy['minimum_events_per_entry_date']]
    periods = Counter(r['entry_quarter'] for r in score)
    groups = Counter(r['cik'] for r in score)
    blocks = Counter(r['entry_index'] // gates['planning_block_sessions'] for r in score)
    last = -1
    disjoint = 0
    for entry, exit_ in sorted({(r['entry_index'], r['exit_index']) for r in score}):
        if entry > last:
            disjoint += 1
            last = exit_
    effective = min(kish(list(groups.values())), kish(list(blocks.values())), disjoint)
    normal = NormalDist()
    level = normal.inv_cdf(1 - gates['alpha'] / 2) + normal.inv_cdf(gates['power'])
    folds = [{'quarter': q, 'fit_events': len(train), 'fit_issuers': len({rows[i]['cik'] for i in train}),
              'planned_validation_events': len(test),
              'compatible_validation_events': sum(rows[i]['path_status'] == 'compatible' for i in test)}
             for q, train, test in planned_folds(rows, policy)]
    largest = max(periods.values(), default=0) / max(len(score), 1)
    checks = {
        'all_fold_fit_sample_sizes': all(q['fit_events'] >= gates['minimum_fit_events_per_fold']
                                         and q['fit_issuers'] >= gates['minimum_fit_issuers_per_fold'] for q in folds),
        'validation_events': len(score) >= gates['minimum_validation_events'],
        'validation_issuers': len(groups) >= gates['minimum_validation_issuers'],
        'validation_dates': len({r['entry_index'] for r in score}) >= gates['minimum_scored_entry_dates'],
        'validation_quarters': len(periods) >= gates['minimum_validation_quarters'],
        'quarter_concentration': largest <= gates['maximum_quarter_share'],
        'effective_calendar_units': effective >= gates['minimum_effective_calendar_units'],
    }
    return {
        'passed_exploratory_metadata_gate': all(checks.values()), 'checks': checks,
        'validation_events_on_common_rank_dates': len(score), 'validation_issuers_on_common_rank_dates': len(groups),
        'eligible_entry_dates': len(dates), 'scored_entry_dates': len({r['entry_index'] for r in score}),
        'validation_events_by_entry_quarter': dict(periods), 'peak_quarter_share': largest,
        'raw21_session_blocks': len(blocks), 'issuer_kish': kish(list(groups.values())),
        'episode_weighted21_session_kish': kish(list(blocks.values())),
        'date_weighted21_session_kish': kish(list(Counter(j // gates['planning_block_sessions']
                                      for j in dates if dates[j] >= policy['minimum_events_per_entry_date']).values())),
        'disjoint_holds': disjoint, 'effective_information_for_planning': effective,
        'hypothetical_rank_ic_gain_mde': level * gates['rank_gain_assumed_block_sd'] / sqrt(effective) if effective else None,
        'hypothetical_stress_rank_ic_gain_mde': level * gates['rank_gain_stress_block_sd'] / sqrt(effective) if effective else None,
        'folds': folds,
    }


def risk_calibration(predicted, session_indices, policy):
    threshold = policy['risk_calibration']['predicted_q90_thresholds_log']
    out = {}
    y = np.array([r['magnitude_log'] for r in predicted])
    ix = np.array([session_indices[r['decision_session']] for r in predicted])
    issuers = np.array([r['cik'] for r in predicted])
    options = policy['uncertainty']
    for arm in policy['risk_calibration']['arms']:
        low = np.array([r[arm]['q10'] for r in predicted])
        high = np.array([r[arm]['q90'] for r in predicted])
        groups = np.searchsorted(threshold, high, side='right')
        out[arm] = {}
        for key, mask in [('overall', np.ones(len(y), dtype=bool)), *[(k, groups == i)
                           for i, k in enumerate(('lower', 'middle', 'upper'))]]:
            if not mask.any():
                out[arm][key] = {'events': 0}
                continue
            below = (y[mask] < low[mask]).astype(float)
            above = (y[mask] > high[mask]).astype(float)
            covered = 1. - below - above
            bounds = intervals([covered, above, below], issuers[mask], ix[mask] // 21,
                               options['bootstrap_draws'], options['bootstrap_seed'])
            out[arm][key] = {
                'events': int(mask.sum()), 'issuers': len(set(issuers[mask])), 'dates': len(set(ix[mask])),
                'blocks': len(set(ix[mask] // 21)), 'central_interval_coverage': float(covered.mean()),
                'coverage_ci95': bounds[0], 'upper_exceedance': float(above.mean()), 'upper_exceedance_ci95': bounds[1],
                'lower_exceedance': float(below.mean()), 'lower_exceedance_ci95': bounds[2],
                'mean_width_bp': float((high[mask] - low[mask]).mean() * 10000),
            }
    return out


def verified_family_overlap(data, predicted, selected, rows):
    root = data / 'reports'
    corrected = load(root / 'phase23/phase23-source-corrections-v1/corrections-and-recount.json')
    if corrected['human_audit_passed'] or corrected['independent_attestation'] or corrected['first_order_price_gate']['numeric_gate_passed']:
        raise ValueError('Earlier independent audit or first-order decision differs from the pinned state')
    rejected = {r['event_id'] for r in corrected['insider_corrections']} | {corrected['aar_correction']['event_id']}
    cpi = 889348, '0001387131-22-009506'
    positives = defaultdict(set)
    scope_changes = set()
    for r in load(root / 'phase19/reconstructed-events.json') + load(root / 'phase19b/rpo-events.json'):
        key = int(r['cik']), r['accession']
        if (not r['positive'] or r['status'] != 'source_verified' or r['id'] in rejected or key == cpi
                or not r.get('acceptance_at') or datetime.fromisoformat(r['acceptance_at']).date() >= LOCK):
            continue
        positives[r['family']].add(key)
        if r.get('acquisition_scope_missing') or r['id'] == corrected['primoris_scope']['event_id']:
            scope_changes.add(key)

    def keys(events):
        return {(r['cik'], r['event_id'].split(':', 1)[1]) for r in events}

    p, s = keys(predicted), keys(selected)
    eligible = keys(r for r in rows if r['path_status'] == 'compatible')
    return {family: {
        'source_supported_positive_exact_filing_keys': len(positives[family]),
        'overlap_all_phase24b_out_of_fold': len(positives[family] & p),
        'overlap_item202_pool': len(positives[family] & s),
        'overlap_compatible_20_session_roster': len(positives[family] & eligible),
        'scope_change_or_unknown_positive_keys': len(positives[family] & scope_changes),
    } for family in ('guidance', 'commercial', 'acceleration', 'insider')}


def form(app, db, policy, *, prepared=None):
    data = app.data_dir
    if prepared is None:
        prepared = verify_and_prepare(app, db, load(Path('config/phase24b_exploratory_v1.json')),
                                      Path('config/phase24_filing_reaction_v1.json'))
    original, source = prepared
    original = {r['event_id']: r for r in original}
    forecast, fit_clocks = phase24b_predictions(data)
    proposed = []
    for current in forecast:
        if current['form'] != '8-K':
            continue
        r = original[current['event_id']]
        if (r['form'] != current['form'] or '2.02' not in r['items'].replace(' ', '').split(',')
                or r['cik'] != current['cik'] or r['acceptance_at'] != current['acceptance_at']
                or r['decision_session'] != current['decision_session'] or r['maturity_at'] != current['maturity_at']
                or not np.isfinite(current['B']['q50']) or current['B']['q50'] <= 0):
            raise ValueError(f'Incompatible original Item 2.02 metadata or magnitude preforecast for {r["event_id"]}')
        keep = ('event_id', 'cik', 'accession', 'form', 'acceptance_at', 'prev_session', 'decision_session',
                'target_index', 'maturity_at', 'ticker', 'figi', 'identity_sha256', 'source_url',
                'payload_sha256', 'time_bucket')
        proposed.append({
            **{k: r[k] for k in keep}, 'form_symbol': None, 'past_20_session_stock_log_momentum': r['features']['momentum'],
            'expected_magnitude_log': current['B']['q50'], 'magnitude_fit_last_maturity': fit_clocks[current['quarter']],
        })
    if len(proposed) > policy['feasibility']['maximum_original_item_events']:
        raise ValueError('Original Item 2.02 metadata budget would be exceeded')
    cal = calendar()
    days = [d.date() for d in cal.sessions]
    opens = [cal.session_open(d).to_pydatetime() for d in cal.sessions]
    closes = [cal.session_close(d).to_pydatetime() for d in cal.sessions]
    rows, screens = window_schedule(proposed, days, opens, closes, policy)
    hashes = vet_future_paths(app, db, rows)
    ix = {day: i for i, day in enumerate(days)}
    ready = readiness(rows, policy)
    return rows, {
        'all_frozen_oof_predictions': len(forecast), 'original_item202_oof_predictions': len(proposed),
        'original_item202_issuers': len({r['cik'] for r in proposed}), 'scheduler_screens': screens,
        'roster_after_boundary_and_dedup': len(rows),
        'path_status_counts': dict(Counter(r['path_status'] for r in rows)),
        'ordinary_dividend_compatible_windows': sum(r['ordinary_ex_date'] and r['path_status'] == 'compatible' for r in rows),
        'last_hold_maturity': max(r['hold_maturity_at'] for r in rows),
        'phase24_original_sec_samples_verified': len(source['exact_acceptance_archive_samples']),
        'forward_price_columns_read': [], 'numerical_subsequent_outcomes_accessed': 0,
        'locked_outcome_rows_accessed': 0,
        'grouped_forward_metadata_sha256': hashes, 'readiness': ready,
        'catalyst_overlap': verified_family_overlap(data, forecast, proposed, rows),
        'risk_calibration_phase24b': risk_calibration(forecast, ix, policy),
    }
