"""Freeze prospective comparator eligibility before entry and settle only mature local marks."""
from collections import defaultdict
from datetime import date, timedelta
from math import isfinite, log, sqrt
from pathlib import Path
from statistics import mean, median, stdev
import json

from .context import Context, clock
from .journal import digest

POLICY=Path('config/phase23_prospective_references_v1.json')
ACTION='phase23_control_outcome'


def policy():
    p=json.loads(POLICY.read_bytes())
    if p['horizons']!=[20,40] or p['cost_bps']!=[40,75,150] or p['benchmarks']!=['IWM','SPY']:
        raise ValueError('Phase 23 references must share the existing time and price basis')
    return p


def development_keys(event):
    """Exact economic anchors only. Ambiguous narratives do not establish duplication."""
    out=set()
    if event.get('economic_fingerprint'):
        out.add(digest(['commercial',event['economic_fingerprint']]))
    for family in event.get('families',[]):
        name=family['family']; rows=family['observations']
        if not isinstance(rows,list):
            continue
        for r in rows:
            if name=='business_acceleration' and r.get('dates') and r.get('current') is not None and (
               r.get('previous_original') or {}).get('matches_new_report_comparative'):
                out.add(digest([name,r['metric'],r['dates'],r.get('basis'),r.get('currency'),r['current']]))
            elif name=='guidance_revision' and r.get('new_range') and r.get('comparison') in ('raised','lowered','reiterated'):
                window=r.get('period') or r.get('fiscal_period')
                if window:
                    out.add(digest([name,r.get('metric'),window,r.get('currency'),r.get('accounting_basis'),
                                    r.get('scope'),r['new_range']]))
            elif name=='insider_buying' and r.get('status')=='verified_direct_open_market':
                if all(r.get(k) is not None for k in ('owner_cik','trade_date','shares','price')):
                    out.add(digest([name,r['owner_cik'],r['trade_date'],r['shares'],r['price']]))
    return sorted(out)


def eligible_source_scope(scope,cutoff):
    if not scope or scope.get('stop_reason') or scope.get('errors'):
        return None
    for day in scope.get('indexes',[]):
        receipt=day.get('source') or {}
        observed=clock(receipt.get('observed_at'))
        if day['day']==scope.get('expected_day') and receipt.get('sha256') and observed and observed<=cutoff:
            return {'day':day['day'],'index_sha256':receipt['sha256'],'index_observed_at':observed,
                    'scope':'no event observed in the retained discovery scope; unreviewed disclosures remain possible'}
    return None


def positive(value):
    if value is None:
        return False
    return isfinite(float(value)) and float(value)>0


def select_control(ctx,identity,view,p,excluded,scope):
    if not scope:
        return {'status':'verified_control_discovery_scope_unavailable'}
    market=view['quantitative']['market']
    cap=view['provenance'].get('valuation_share_basis') or {}
    cap_at=clock(cap.get('shares_availability_at'))
    liq=market.get('median_20_session_dollar_volume')
    vol=market.get('daily_volatility_20_annualized')
    event_cap=cap.get('market_cap')
    if not (ctx.days and str(market.get('latest_session'))==str(ctx.days[-1]) and cap_at and cap_at<=ctx.cutoff and
            all(positive(x) for x in (event_cap,liq,vol))):
        return {'status':'event_missing_contemporaneous_size_liquidity_or_volatility','scope':scope}
    industries=ctx.industry_groups()
    match=next(((k,m) for k,m in industries.items() if any(x['cik']==identity['cik'] for x in m)),None)
    if not match:
        return {'status':'event_missing_dated_industry','scope':scope}
    sic,members=match; rule=p['control']
    pool=[r['security_id'] for r in members if r['cik'] not in excluded]
    if not pool:
        return {'status':'no_same_industry_non_event_scope_candidates','scope':scope}
    sized=ctx.db.query("""SELECT c.security_id,c.market_cap,c.shares_availability_at,c.shares_observation_id,
        c.shares_source_url,s.cik,s.ticker,s.observed_at,s.source_url
        FROM historical_security_market_cap c JOIN securities_master s USING(security_id)
        WHERE c.session=? AND c.price_provider='alpaca' AND c.shares_availability_at<=? AND s.observed_at<=?
          AND s.security_type='common_stock' AND s.listing_status='listed_observed' AND NOT s.benchmark
          AND (s.listing_date IS NULL OR s.listing_date<=?) AND (s.delisting_date IS NULL OR s.delisting_date>?)
          AND c.market_cap BETWEEN ? AND ? AND c.security_id IN (SELECT unnest(?::VARCHAR[]))
        QUALIFY count(*) OVER(PARTITION BY c.security_id)=1 AND count(*) OVER(PARTITION BY s.cik)=1
        ORDER BY abs(ln(c.market_cap / ?)),c.security_id LIMIT ?""",
        [ctx.days[-1],ctx.cutoff,ctx.cutoff,ctx.days[-1],ctx.days[-1],float(event_cap)/rule['market_cap_ratio'],
         float(event_cap)*rule['market_cap_ratio'],pool,float(event_cap),rule['maximum_candidates']])
    days=ctx.days[-21:]; matches=[]
    for s in sized:
        current=ctx.identity(s['cik'],[s['ticker']])
        if current.get('security_id')!=s['security_id'] or len(days)<21:
            continue
        if any(days[0]<d<=days[-1] for d in ctx.action_dates(s)):
            continue
        bars=ctx.series(s['ticker'],s['security_id'],days[0],days[-1],alpaca_only=True,include_open=False)['alpaca']
        if not all(d in bars for d in days):
            continue
        dollars=median(bars[d]['close']*bars[d]['volume'] for d in days[-20:])
        changes=[bars[b]['close']/bars[a]['close']-1 for a,b in zip(days,days[1:])]
        sigma=stdev(changes)*sqrt(252)
        ratios=[float(s['market_cap'])/float(event_cap),dollars/float(liq),sigma/float(vol)]
        if not all(1/rule[key]<=v<=rule[key] for v,key in zip(ratios,('market_cap_ratio','median_dollar_volume_ratio','volatility_ratio'))):
            continue
        matches.append((sum(log(v)**2 for v in ratios),s['security_id'],{
            'status':'matched_as_of','scope':scope,'industry':sic,'sector_receipt':getattr(ctx,'sic_receipt',None),
            'identity':s,'market_as_of':days[-1],'event_cap':event_cap,'event_cap_receipt':cap,
            'event_liquidity':liq,'event_volatility':vol,'control_liquidity':dollars,'control_volatility':sigma,
            'market_input_hashes':sorted({bars[d]['digest'] for d in days})}))
    if not matches:
        return {'status':'no_control_passes_frozen_calipers','scope':scope,'sized_pool_checked':len(sized)}
    return min(matches,key=lambda row:row[:2])[2]


def freeze_reference(ctx,event,identity,view,p,windows,prior,excluded,scope):
    if ctx.cutoff<clock(p['activated_at']):
        return None
    keys=development_keys(event)
    earlier=[r for r in prior if r['cik']==event['cik'] and timedelta(0)<=ctx.cutoff-clock(r['information_cutoff'])]
    same=next((r for r in earlier if ctx.cutoff-clock(r['information_cutoff'])<=timedelta(days=45) and set(keys)&set(
               (r.get('phase23_reference') or {}).get('development_keys',[]))),None)
    capacity={}
    for h in p['horizons']:
        k=str(h); entry=windows[k]['entry']
        overlapping=any(r['observation_windows'][k]['entry']<=entry<r['observation_windows'][k]['exit'] and
            (r.get('phase23_reference') or {}).get('capacity',{}).get(k,True) for r in earlier)
        capacity[k]=not (same or overlapping)
    scope=eligible_source_scope(scope,ctx.cutoff)
    busy=set()
    for r in prior:
        ref=r.get('phase23_reference') or {}
        c=ref.get('control') or {}
        if c.get('status')=='matched_as_of' and any(capacity[k] and ref['capacity'][k] and
            r['observation_windows'][k]['entry']<=windows[k]['entry']<r['observation_windows'][k]['exit'] for k in windows if k in capacity):
            busy.add(c['identity']['cik'])
    control=select_control(ctx,identity,view,p,excluded|busy|{identity['cik']},scope) if not same and any(capacity.values()) else {
        'status':'issuer_or_duplicate_capacity_held'}
    return {'version':p['version'],'policy_sha256':digest(p),'detector_version':event.get('phase'),
            'detector_families':{f['family']:f['status'] for f in event.get('families',[])},
            'decision_at':ctx.cutoff,'development_keys':keys,'episode_id':
                ((same.get('phase23_reference') or {}).get('episode_id',same['event_id']) if same else event['event_id']),
            'duplicate_of':same['event_id'] if same else None,'capacity':capacity,
            'random_order':{str(h):digest([p['version'],windows[str(h)]['entry'],h,event['event_id']]) for h in p['horizons']},
            'control':control}


def settle_controls(journal,app,p,now):
    existing={(r['event_id'],r['horizon_sessions']) for r in journal.values(ACTION)}
    due=[]
    for r in journal.values('observation_registration'):
        ref=r.get('phase23_reference')
        if not ref:
            continue
        if ref['policy_sha256']!=digest(p):
            raise ValueError('Prospective comparison policy changed')
        if ref['control']['status']!='matched_as_of':
            continue
        for h in p['horizons']:
            w=r['observation_windows'][str(h)]
            if ref['capacity'][str(h)] and clock(w['maturity_at'])<=now and (r['event_id'],h) not in existing:
                due.append((r,h,w,ref['control']['identity']))
    if not due:
        return 0
    created=[]
    with Context(app,now) as ctx:
        for r,h,w,control in due:
            start,end=map(date.fromisoformat,(w['entry'],w['exit']))
            if not clock(r['registered_at'])<ctx.calendar.session_open(w['entry']).to_pydatetime():
                raise ValueError('Control entry predates its frozen registration')
            identity=ctx.identity(control['cik'],[control['ticker']])
            reason=None
            if control['security_id']!=identity.get('security_id') or any(start<=d<=end for d in ctx.action_dates(control)):
                reason='control_identity_action_or_terminal_unknown'
            else:
                prices=ctx.series(control['ticker'],control['security_id'],start,end,alpaca_only=True)['alpaca']
                a,b=prices.get(start),prices.get(end)
                if not a or not b or not all(positive(x['open']) for x in (a,b)):
                    reason='control_compatible_open_missing'
            if reason and now<clock(w['maturity_at'])+timedelta(days=10):
                continue
            value={'event_id':r['event_id'],'horizon_sessions':h,'window':w,'observed_at':now,
                   'status':'censored' if reason else 'observed','reason':reason,'control_security_id':control['security_id']}
            if not reason:
                value.update(raw_return=b['open']/a['open']-1,marks={
                    'entry_source_sha256':a['digest'],'exit_source_sha256':b['digest'],
                    'entry_retrieved_at':a['retrieved_at'],'exit_retrieved_at':b['retrieved_at']})
            created.append((ACTION,f"{p['version']}:{r['event_id']}:{h}:control",value))
    return journal.append(created)


def evaluate(journal,p):
    events={r['event_id']:r for r in journal.values('observation_registration') if r.get('phase23_reference')}
    out={h:{} for h in p['horizons']}
    labels={(r['event_id'],r['horizon_sessions']):r for r in journal.values('observation_outcome')
            if r['cohort']==p['phase20_cohort'] and r['event_id'] in events}
    controls={(r['event_id'],r['horizon_sessions']):r for r in journal.values(ACTION)}
    reviews=defaultdict(dict)
    for r in journal.values('hybrid_arm_review'):
        if r['event_id'] in events and r['cohort']==p['phase20_cohort']:
            if clock(r['received_at'])<clock(events[r['event_id']]['entry_at']):
                reviews[r['event_id']][r['arm']]=r['decision']
    arms=('business','quantitative','hybrid')
    for h in p['horizons']:
        dates=defaultdict(list); k=str(h)
        for event,r in events.items():
            if r['phase23_reference']['capacity'][k]:
                dates[r['observation_windows'][k]['entry']].append(event)

        def complete(batch):
            return all(labels.get((e,h),{}).get('status')=='observed' for e in batch)

        def summarize(plans):
            # All arms weight each invested slot by the original same-day eligible count.
            # A missing invested leg removes the complete comparison date, while an abstained slot remains cash.
            pairs=[(e,labels.get((e,h),{})) for batch,_,_ in plans for e in batch]
            marked=[x for _,x in pairs if x.get('status')=='observed']
            comparable=[(batch,n) for batch,n,ok in plans if ok]
            net={}
            if comparable:
                net={str(b):{m:mean(sum(labels[e,h]['cost_sensitivity'][str(b)]['benchmark_relative_net'][m]
                              for e in batch)/n for batch,n in comparable)
                              for m in p['benchmarks']} for b in p['cost_bps']}
            return {'slots':len(pairs),'observed':len(marked),'censored':sum(x.get('status')=='censored' for _,x in pairs),
                    'pending':sum(not x for _,x in pairs),'closed_comparable_dates':len(comparable),
                    'planned_dates':len(plans),'closed_date_equal_weight_net_excess':net}

        paired={}
        for arm in arms:
            selected=[]; random=[]; pool=[]
            for batch in dates.values():
                common=[e for e in batch if set(reviews[e])==set(arms)]
                if not common:
                    continue
                picked=[e for e in common if reviews[e][arm]=='advance_diligence']
                ranked=sorted(common,key=lambda e:events[e]['phase23_reference']['random_order'][k])
                permuted=ranked[:len(picked)]
                shared_complete=complete(common)
                selected.append((picked,len(common),shared_complete))
                random.append((permuted,len(common),shared_complete))
                pool.append((common,len(common),shared_complete))
            paired[arm]={'arm':summarize(selected),'coverage_matched_random':summarize(random),
                         'equal_weight_common_manual_panel':summarize(pool)}
        matched=[(e,controls.get((e,h),{}),labels.get((e,h),{})) for batch in dates.values() for e in batch
                 if events[e]['phase23_reference']['control']['status']=='matched_as_of']
        valid=[x for x in matched if x[1].get('status')==x[2].get('status')=='observed']
        all_by_date=defaultdict(list)
        for e,r in events.items():
            all_by_date[r['observation_windows'][k]['entry']].append(e)
        out[h]={'arm_0_all_eligible_event_descriptions':summarize([(batch,len(batch),complete(batch)) for batch in all_by_date.values()]),
                'arm_0_canonical_capital_constrained':summarize([(batch,len(batch),complete(batch))
                                                               for batch in dates.values()]),
                'retained_but_capacity_or_duplicate_suppressed':len(events)-sum(map(len,dates.values())),
                'coverage_matched_random_comparison':paired,'matched_controls':len(matched),
                'matched_control_pairs_observed':len(valid),
                'mean_asset_minus_control_price_return_identical_costs_cancel':mean(
                    a['absolute_return']-c['raw_return'] for _,c,a in valid) if valid else None}
    return {'version':p['version'],'activated_at':p['activated_at'],'enrolled_events':len(events),
            'control_statuses':{name:sum(r['phase23_reference']['control']['status']==name for r in events.values()) for name in
                sorted({r['phase23_reference']['control']['status'] for r in events.values()})},
            'horizons':out,'hypothetical_only':True}
