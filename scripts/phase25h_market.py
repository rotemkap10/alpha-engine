"""Conservative date-level insider windows, predecision features and information bounds."""
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from math import ceil, erfc, sqrt
from statistics import NormalDist

import exchange_calendars
import pyarrow as pa

from alpha_engine.features.analogue_library import action_maps, archive, attach, cited_universe, conflicts, valid_halt_archive
from alpha_engine.insider.rules import NY, behavior
from phase11_data import dated_industry
from phase19_formation import kish, link_identities
from phase24_formation import quarter
from phase24c_formation import compatible_marks

LOCK = date(2023, 1, 1)


def make_calendar():
    cal = exchange_calendars.get_calendar('XNYS', start='2012-07-01', end='2023-02-01')
    days = [s.date() for s in cal.sessions]
    opens = [cal.session_open(d).to_pydatetime() for d in cal.sessions]
    usable = [cal.session_close(d).to_pydatetime() - opens[i] == timedelta(minutes=390) for i,d in enumerate(cal.sessions)]
    return days, opens, usable


def make_window(day, cal, horizon):
    days, opens, full = cal
    waiting = bisect_right(days, day)
    while waiting < len(days) and not full[waiting]:
        waiting += 1
    entry = waiting + 1
    end = entry + horizon
    if waiting < 61 or end + 1 >= len(days) or days[end+1] >= LOCK:
        return None
    cut = datetime.combine(days[entry], time(8,30), NY)
    if not day < days[waiting] < days[entry] or cut >= opens[entry]:
        raise ValueError('The admitted public-day wait and entry overlap')
    return {'waiting_session': days[waiting], 'decision_at': cut, 'decision_session': days[entry],
            'information_index': waiting-60, 'information_session': days[waiting-60],
            'last_trailing_session': days[waiting-1], 'entry_session': days[entry],
            'entry_index': entry, 'exit_index': end, 'exit_session': days[end],
            'hold_maturity_at': opens[end+1], 'exit_at': opens[end]}


def compress(cases, cal, day_key, policy):
    exclusions = Counter()
    rows = []
    last = {}
    seen = set()
    for r in sorted((r for r in cases if r[day_key]), key=lambda x: (x[day_key],x['event_id'])):
        date_key = r[day_key]
        w = make_window(date_key, cal, policy['publication']['horizon_sessions'])
        if not w:
            exclusions['unavailable_mature_hold_or_trailing_grid'] += 1
            continue
        if any(a < w['decision_session'] for a in r.get('known_matching_amendment_dates', ())):
            exclusions['prior_visible_amendment_unresolved'] += 1
            continue
        fingerprints = {(r['cik'], r.get('owner_cik'), key) for key in r.get('economic_purchase_fingerprints', ())}
        if fingerprints & seen:
            exclusions['repeated_original_economic_purchase'] += 1
            continue
        seen.update(fingerprints)
        if w['entry_index'] - last.get(r['cik'], -1000) < policy['ownership']['episode_sessions']:
            exclusions['repeated_issuer_within_5_sessions'] += 1
            continue
        last[r['cik']] = w['entry_index']
        rows.append({**r, **w})
    return rows, dict(exclusions)


def summarized_predictors(db, rows, days, files):
    entries = []
    for r in rows:
        start = r['information_index']
        entries.extend({'event_id': r['event_id'],'ticker':r['ticker'],'session':days[i],
                        'is_momentum_start': i==start+39} for i in range(start,start+60))
    db.register('phase25h_predictor_keys', pa.Table.from_pylist(entries))
    return {r[0]:r[1:] for r in db.execute("""WITH bars AS (
      SELECT k.event_id,k.is_momentum_start,p.session,p.close,p.volume,p.valid_ohlcv,p.valid_window_start,
             p.source_sha256,p.transaction_count,count(*) OVER(PARTITION BY k.event_id,p.session) AS n
      FROM read_parquet(?) p JOIN phase25h_predictor_keys k USING(ticker,session)
      ANTI JOIN conflicts c USING(ticker,session)
      WHERE p.session>=? AND p.session<=? AND p.session<DATE '2023-01-01'
    ), returns AS (
      SELECT *,ln(close/lag(close) OVER (PARTITION BY event_id ORDER BY session)) AS variation
      FROM bars WHERE n=1 AND valid_ohlcv AND valid_window_start
           AND close>0 AND volume>0 AND transaction_count>0 AND source_sha256 IS NOT NULL
    )
    SELECT event_id,count(*),last(close ORDER BY session),median(close*volume),
           ln(last(close ORDER BY session)/max(close) FILTER(WHERE is_momentum_start)),stddev_samp(variation)
    FROM returns GROUP BY event_id
    """,[files,min(x['session'] for x in entries),max(x['session'] for x in entries)]).fetchall()}


def administrative_behavior(r, strict_or_proxy_history, cal):
    items = []
    for source in strict_or_proxy_history[r['cik'],r['owner_cik']]:
        filed = source['available_at'].astimezone(NY).date() - timedelta(days=1)
        window = make_window(filed, cal, 0)
        if window:
            items.append({**source,'available_at':window['decision_at']})
    return behavior(r['decision_session'].year, items, archive_years_complete=range(2013,2023))


def design_shape(rows):
    count=len(rows)
    issuer=Counter(r['cik'] for r in rows)
    blocks21=Counter(r['entry_index']//21 for r in rows)
    blocks42=Counter(r['entry_index']//42 for r in rows)
    last=-1
    disjoint=0
    for a,b in sorted({(r['entry_index'],r['exit_index']) for r in rows}):
        if a>last:
            disjoint+=1
            last=b
    return {'episodes':count,'issuers':len(issuer),'entry_dates':len({r['entry_session'] for r in rows}),
            'calendar_quarters':dict(Counter(quarter(r['entry_session']) for r in rows)),
            'disjoint_20_session_holds':disjoint,'issuer_kish':kish(list(issuer.values())),
            'occupied_21_session_blocks':len(blocks21),
            'calendar21_kish':kish(list(blocks21.values())),'calendar42_kish':kish(list(blocks42.values())),
            'effective_information_for_design':min(disjoint,kish(list(issuer.values())),kish(list(blocks21.values())))}


def resolution(units, spec):
    normal=NormalDist()
    level=normal.inv_cdf(.975)
    rows=[]
    for sigma in spec['working_block_sd_bp']:
        required=ceil((level*sigma/spec['maximum_working_likelihood_half_width_bp'])**2)
        for tau in spec['prior_true_effect_sd_bp']:
            info = {'effective_units':units,'working_block_sd_bp':sigma,'skeptical_prior_sd_bp':tau,
                    'minimum_effective_units_for_75bp_likelihood_half_width':required}
            if units>0:
                se=sigma/sqrt(units)
                shrink=tau*tau/(tau*tau+se*se)
                post_sd=se*sqrt(shrink)
                cutoff=level*post_sd/shrink
                info.update({'likelihood_95pct_half_width_bp':level*se,'likelihood_80pct_power_mde_bp':
                     (level+normal.inv_cdf(.8))*se,'posterior_95pct_half_width_bp':level*post_sd,
                     'posterior_sample_weight':shrink,'conditional_assurance_posterior_lower_bound_gt_zero':
                     {str(truth):.5*erfc((cutoff-truth)/(sqrt(2)*se)) for truth in spec['practical_gross_effect_bp']},
                     'two_sided_prior_predictive_assurance':erfc(cutoff/sqrt(2*(se*se+tau*tau)))})
            rows.append(info)
    return rows


def market_metadata(db, app, rows, history, cal, policy):
    days, _, _=cal
    _, identity, reference, files=archive(app)
    attach(db, identity)
    db.register('conflicts', conflicts(app))
    db.register('trading_days', pa.table({'session':days}))
    linked=link_identities(db,rows)
    split,ordinary,other,official=action_maps(app,db,reference,LOCK)
    terminal=defaultdict(set)
    membership=[str(reference/f'membership_{year}.parquet') for year in range(2016,2023)]
    for figi, day in db.execute("""SELECT DISTINCT share_class_figi,try_cast(substr(delisted_at_raw,1,10) AS DATE)
          FROM read_parquet(?) WHERE ref_session<DATE '2023-01-01' AND active_snapshot=false
          AND share_class_figi IS NOT NULL AND try_cast(substr(delisted_at_raw,1,10) AS DATE)<DATE '2023-01-01'
    """,[membership]).fetchall():
        terminal[figi].add(day)
    cash_exits=defaultdict(set)
    for cik, sources in cited_universe(app).official.items():
        for r in sources:
            if r['basis']=='cash_per_old_share' and r.get('market_session'):
                day=date.fromisoformat(r['market_session'])
                if day<LOCK:
                    cash_exits[int(cik)].add(day)
    halts=valid_halt_archive(app)
    pending=[]
    for r in rows:
        r['structured_history_diagnostic']=administrative_behavior(r,history,cal)
        hit=linked.get(r['event_id'])
        if not hit or not hit['figi'] or hit['identity_start']>r['information_session'] or hit['identity_end']<=r['exit_session']:
            r['status']='dated_share_class_missing_or_incomplete_through_exit'
            continue
        ticker=hit['ticker']
        r.update({'ticker':ticker,'figi':hit['figi'],'dated_identity_sha256':hit['identity_sha256']})
        if any(r['information_session']<=d<=r['exit_session'] for d in terminal[hit['figi']]|cash_exits[r['cik']]):
            r['status']='terminal_listing_or_cash_event_known'
            continue
        if any(r['information_session']<=d<=r['exit_session'] for d in
                 split[ticker]|split['IWM']|other[ticker]|other['IWM']|official[r['cik']]|halts):
            r['status']='known_split_special_action_or_halt'
            continue
        r['ordinary_ex_date']=any(r['entry_session']<d<=r['exit_session'] for d in ordinary[ticker]|ordinary['IWM'])
        pending.append(r)
    files=[str(p) for p in files]
    if pending:
        predictor=summarized_predictors(db,pending,days,files)
    else:
        predictor={}
    source=[]
    for r in pending:
        actual=predictor.get(r['event_id'])
        if not actual or actual[0]!=60 or actual[3] is None or actual[4] is None:
            r['status']='incomplete_trailing_predictor_marks'
        elif actual[1]<policy['controls']['minimum_prior_close'] or actual[2]<policy['controls']['minimum_trailing_dollar_volume']:
            r['status']='below_price_or_liquidity_floor'
        else:
            r['prior_daily_market_inputs']={'prior_close':actual[1],'median_dollar_volume60':actual[2],
                   'log_momentum20':actual[3],'daily_volatility60':actual[4]}
            source.append(r)
    if source:
        quality, _ = compatible_marks(db,app,source,files,lower_bound=min(r['information_session'] for r in source))
    else:
        quality={}
    for r in source:
        marks=quality.get(r['event_id'],{})
        needed=r['exit_index']-r['information_index']+1
        expected=(needed,0,0)
        if any(marks.get(k)!=expected for k in (r['ticker'],'IWM')):
            r['status']='ambiguous_or_incomplete_holding_path_metadata'
        else:
            r['status']='compatible_path_metadata'
    return [r for r in rows if r['status']=='compatible_path_metadata']


def control_metadata(db, ready):
    """Count dated identity and industry control possibilities; no return values."""
    if not ready:
        return {'compatible_identity_and_sic_upper_bound_dates':0,'case_counts':{},'verified_matched_controls':0}
    days=sorted({r['last_trailing_session'] for r in ready})
    allowed=db.execute("SELECT DISTINCT cik FROM identity WHERE cik IS NOT NULL").fetchnumpy()['cik'].tolist()
    industry,_=dated_industry(set(allowed), days)
    positions={d:i for i,d in enumerate(days)}
    controls={}
    for r in ready:
        idx=positions[r['last_trailing_session']]
        code=industry[r['cik']][idx] if r['cik'] in industry else 0
        if not code:
            controls[r['event_id']]=0
            continue
        known={x['cik'] for x in ready if x['decision_at']<=r['decision_at'] and
               0<=r['entry_index']-x['entry_index']<5}
        codes=[cik for cik,line in industry.items() if line[idx]==code and cik not in known and cik!=r['cik']]
        candidates=db.execute("""WITH spans AS (
             SELECT segment,min(ref_session) lo,max(end_day) hi FROM identity GROUP BY segment
           )
           SELECT count(*) FROM (
             SELECT cik FROM identity i JOIN spans USING(segment)
             WHERE cik IN (SELECT unnest(?::BIGINT[])) AND i.ref_session<=? AND i.end_day>?
               AND spans.lo<=? AND spans.hi>? AND i.share_class_figi IS NOT NULL
             GROUP BY cik HAVING count(*)=1)
        """,[codes,r['entry_session'],r['entry_session'],r['information_session'],r['exit_session']]).fetchone()[0]
        controls[r['event_id']]=candidates
    return {'compatible_identity_and_sic_upper_bound_dates':len({r['entry_session'] for r in ready if controls[r['event_id']]}),
            'case_counts':controls,'verified_matched_controls':0,
            'scope':'Administrative date diagnostic. This upper bound does not test matched liquidity, corporate actions, or future returns.'}
