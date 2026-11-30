"""Outcome-blind 20-session price support for source-confirmed earnings releases."""
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import date, datetime, time, timedelta
from math import sqrt
from statistics import NormalDist

import pyarrow as pa

from alpha_engine.features.analogue_library import archive, attach, conflicts
from alpha_engine.insider.rules import NY
from phase19_formation import kish, link_identities
from phase24_formation import LOCK, calendar, quarter
from phase24c_formation import vet_future_paths

LOWEST_ARCHIVE_DATE = date(2019, 11, 1)


def event_windows(rows, policy):
    cal = calendar()
    days = [d.date() for d in cal.sessions]
    opens = [cal.session_open(d).to_pydatetime() for d in cal.sessions]
    closes = [cal.session_close(d).to_pydatetime() for d in cal.sessions]
    marks = []
    exclusions = Counter()
    handled = set()
    horizon = policy['evaluation_if_identifiable']['window_sessions']
    for release in sorted(rows, key=lambda r: (r['conservative_available_at'], r['cik'], r['event_id'])):
        basis = release['clock_basis']
        visible = release['conservative_available_at']
        prior_time = (datetime.combine(release['release_date'], time.min, NY) if basis == 'conservative_sec_availability_proxy'
                      else visible - timedelta(minutes=1))
        earlier = bisect_left(closes, prior_time) - 1
        start = earlier - 20
        j = bisect_right(opens, visible + timedelta(minutes=30))
        while j < len(opens) and closes[j] - opens[j] != timedelta(minutes=390):
            j += 1
        end = j + horizon
        mature = end + 1
        if mature >= len(days) or days[mature] >= LOCK:
            exclusions['maturity_touches_holdout'] += 1
            continue
        if start < 1 or days[start - 1] < LOWEST_ARCHIVE_DATE:
            exclusions['earliest_pre_event_momentum_beyond_market_archive'] += 1
            continue
        if (release['cik'], j) in handled:
            exclusions['same_issuer_and_entry_duplicate'] += 1
            continue
        handled.add((release['cik'], j))
        marks.append({**release, 'form_symbol': None, 'decision_session': days[start-1],
                      'information_session': days[start], 'information_index': start, 'exit_index': end,
                      'entry_index': j, 'entry_session': days[j], 'exit_session': days[end],
                      'entry_at': opens[j], 'hold_maturity_at': opens[mature], 'prior_market_cutoff': prior_time,
                      'latest_momentum_session': days[earlier], 'earliest_momentum_session': days[start],
                      'entry_quarter': quarter(days[j])})
    return marks, exclusions, days


def market_feasibility(db, app, releases, policy):
    rows, excluded, days = event_windows(releases, policy)
    _, identity_source, _, _ = archive(app)
    attach(db, identity_source)
    db.register('conflicts', conflicts(app))
    db.register('trading_days', pa.table({'session': days}))
    linked = link_identities(db, rows)
    comparable = []
    for r in rows:
        i = linked.get(r['event_id'])
        if (not i or not i['figi'] or not i['identity_sha256'] or i['identity_start'] > r['decision_session']
                or i['ticker'] in ('IWM', 'SPY')):
            r['path_status'] = 'no_unique_dated_identity_through_start'
            continue
        r.update({key: i[key] for key in ('ticker', 'figi', 'identity_sha256')})
        comparable.append(r)
    if comparable:
        pins = vet_future_paths(app, db, comparable, lower_bound=LOWEST_ARCHIVE_DATE)
    else:
        pins = {}
    priceable = [r for r in rows if r['path_status'] == 'compatible']
    joint = [r for r in priceable if not r['scope_risk'] and {'revenue', 'operating_income'} <= r['release_surprises'].keys()]
    count = Counter(r['entry_session'] for r in joint)
    minimum = policy['evaluation_if_identifiable']['minimum_common_names_per_entry_date']
    date_counts = Counter(r['entry_quarter'] for r in joint if count[r['entry_session']] >= minimum)
    fit_quarters = ['2021Q2', '2021Q3', '2021Q4', '2022Q1', '2022Q2', '2022Q3', '2022Q4']
    support = len(joint) > 0 and all(date_counts[q] for q in fit_quarters)
    blocks = Counter(r['entry_index'] // 21 for r in joint)
    disjoint = 0
    covered = -1
    for e, x in sorted({(r['entry_index'], r['exit_index']) for r in joint}):
        if e > covered:
            disjoint += 1
            covered = x
    effective = min(kish(list(blocks.values())), kish(list(Counter(r['cik'] for r in joint).values())), disjoint)
    normal = NormalDist()
    planning_gain = (normal.inv_cdf(.975) + normal.inv_cdf(.8)) * .06 / sqrt(effective) if effective else None
    return rows, {
        'schedule_exclusions': dict(excluded),
        'scheduled_market_windows': len(rows), 'market_status': dict(Counter(r['path_status'] for r in rows)),
        'path_compatible_releases': len(priceable), 'joint_required_surprises_and_compatible_market': len(joint),
        'joint_issuers': len({r['cik'] for r in joint}), 'joint_entry_dates': len(count),
        'largest_common_cross_section': max(count.values(), default=0), 'minimum_frozen_rankable_cross_section': minimum,
        'rankable_common_entry_dates': sum(n >= minimum for n in count.values()),
        'rankable_common_events_by_entry_quarter': dict(date_counts),
        'joint_quarters_by_entry': dict(Counter(r['entry_quarter'] for r in joint)),
        'disjoint_joint_market_windows': disjoint, 'effective_units_from_outcome_blind_metadata': effective,
        'diagnostic_mde_rank_ic_at_assumed_point06_block_sd': planning_gain,
        'pricing_partitions_sha256': pins, 'numerical_forward_columns_read': [],
        'directional_comparison_status': 'required_support_present' if support else 'unidentified_on_frozen_common_rank_and_fold_support',
    }
