"""Outcome-blind event clocks, market/fundamental features, concentration and audit packets."""
from collections import Counter, defaultdict
from datetime import date, timedelta
from hashlib import sha256
from statistics import NormalDist
from time import perf_counter
import json
import math

import exchange_calendars
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.analogue_library import action_maps, archive, attach, blocked_marks, conflicts, connect, sha, valid_halt_archive
from alpha_engine.features.analogue_state import LOOKBACK, cutoff_minutes, policy, regime, state_rows
from alpha_engine.features.business_forecast import first_reports, originals, origin_features
from alpha_engine.features.conditional_paths import save_json
from phase19_events import FAMILIES, LOCK, START, at


def decision_window(accepted,cal,days,opens,closes,p):
    cutoff=at(accepted)
    ix=opens.searchsorted(np.datetime64(cutoff.replace(tzinfo=None),'us'),side='right')
    while ix<len(days) and (closes[ix]-opens[ix])/np.timedelta64(1,'m')<390:
        ix+=1
    if ix+2>=len(days):
        return None
    horizon={}
    for h in [p['primary_horizon_sessions'],*p['secondary_horizons_sessions']]:
        end=ix+1+h; maturity=end+1
        horizon[str(h)]={'entry':days[ix+1],'exit':days[end] if end<len(days) else None,
          'maturity':days[maturity] if maturity<len(days) else None,
          'pre_boundary':maturity<len(days) and days[maturity]<LOCK}
    session=days[ix]
    return {'decision_session':session,'decision_at':cal.session_close(session.isoformat()).to_pydatetime()+timedelta(minutes=15),
            'reaction_index':int(ix),'horizons':horizon}


def build_roster(events,p):
    cal=exchange_calendars.get_calendar('XNYS',start='2018-08-01',end='2023-04-01')
    days=[x.date() for x in cal.sessions]
    opens=np.array([cal.session_open(x).to_datetime64() for x in cal.sessions]); closes=np.array([cal.session_close(x).to_datetime64() for x in cal.sessions])
    records=[]
    for event in events:
        if event['status']!='source_verified' or not event['acceptance_at']:
            continue
        w=decision_window(event['acceptance_at'],cal,days,opens,closes,p)
        if w:
            detail=event.get('disclosure') or {}
            records.append({'event_id':event['id'],'family':event['family'],'cik':event['cik'],'accession':event['accession'],
              'subtype':event['subtype'],'acceptance_at':event['acceptance_at'],'clock_basis':event.get('clock_basis'),
              'positive':event['positive'],'form_symbol':(detail.get('filing') or {}).get('ticker'),
              'magnitude':event['magnitude'],'business_scale':event['business_scale'],'prior_known':event['prior_known'],
              'acquisition_scope_missing':event['acquisition_scope_missing'],'sources':event.get('sources',[]),
              'insider_owner_cik':detail.get('owner_cik'),'event_evidence_basis':event.get('evidence_basis'),**w})
    by_issuer=defaultdict(list)
    for r in records:
        if r['family']=='insider' and r['insider_owner_cik']:
            by_issuer[r['cik']].append(r)
    for group in by_issuer.values():
        for r in group:
            t=r['reaction_index']; cutoff=r['decision_at']
            r['visible_distinct_owners_within_5_decision_sessions'] = len({x['insider_owner_cik'] for x in group
                if 0<=t-x['reaction_index']<5 and at(x['acceptance_at'])<cutoff})
    return cal,days,records


def link_identities(con,records):
    con.register('events',pa.Table.from_pylist([{'id':r['event_id'],'cik':r['cik'],'d':r['decision_session'],'symbol':r['form_symbol']} for r in records],
                  schema=pa.schema([('id',pa.string()),('cik',pa.int64()),('d',pa.date32()),('symbol',pa.string())])))
    rows=con.execute('''SELECT e.id,i.ticker,i.share_class_figi,i.segment,i.ref_session,i.end_day,i.source_blob_sha256,
              span.start_covered,span.end_covered FROM events e JOIN identity i ON i.cik=e.cik
              AND e.d>=i.ref_session AND e.d<i.end_day AND (e.symbol IS NULL OR e.symbol=i.ticker)
         JOIN (SELECT segment,min(ref_session) start_covered,max(end_day) end_covered FROM identity GROUP BY 1) span USING(segment)
         QUALIFY count(*) OVER(PARTITION BY e.id)=1''').fetchall()
    cols=('ticker','figi','segment','identity_ref_day','identity_interval_end','identity_sha256','identity_start','identity_end')
    return {x[0]:dict(zip(cols,x[1:],strict=True)) for x in rows}


def load_predictor_prices(settings,records,days):
    base,identity,reference,files=archive(settings); marked={}; qualified=[]; needed=set(); state_days=set()
    with connect(settings) as con:
        attach(con,identity); linked=link_identities(con,records)
        for r in records:
            security=linked.get(r['event_id']); t=r['reaction_index']; decision=days[t]
            r['dated_identity']=security
            if not r['horizons']['20']['pre_boundary']:
                r['market_status']='outside_complete_primary_boundary';continue
            if not security or not security['figi']:
                r['market_status']='dated_cik_share_class_missing_or_ambiguous';continue
            if t<LOOKBACK or days[t-LOOKBACK]<security['identity_start']:
                r['market_status']='prior_66_session_identity_span_unverified';continue
            ticker=security['ticker']; qualified.append(r); state_days.add((ticker,decision))
            for d in days[t-LOOKBACK:t+1]:
                needed.add((ticker,d)); needed.add(('IWM',d))
        if not needed:
            return {},{},({},)*4,set(),{'formation_close_volume_keys':0,'forward_price_columns_read':[]}
        min_day=min(d for _,d in needed); max_day=max(d for _,d in needed)
        allowed=[str(x) for x in files if str(min_day)[:7]<=x.stem<=str(max_day)[:7]]
        if not max_day<LOCK:
            raise ValueError('Formation attempted to load a locked daily partition')
        table=pa.Table.from_pylist([{'ticker':t,'session':d} for t,d in sorted(needed)])
        con.register('predictors',table); con.register('conflicts',conflicts(settings))
        for ticker,d,close,volume,digest in con.execute('''SELECT p.ticker,p.session,p.close,p.volume,p.source_sha256
           FROM read_parquet(?) p JOIN predictors USING(ticker,session)
           ANTI JOIN conflicts c ON p.ticker=c.ticker AND p.session=c.session
           WHERE p.session>=? AND p.session<=? AND p.session<? AND p.valid_ohlcv AND p.valid_window_start
                AND p.close>0 AND p.volume>0 AND p.source_sha256 IS NOT NULL
           QUALIFY count(*) OVER(PARTITION BY p.ticker,p.session)=1''',[allowed,min_day,max_day,LOCK]).fetchall():
            marked[ticker,d]=(close,volume,digest)
        vwap_root=settings.data_dir/'processed/massive_enrichment/development/daily_vwap'; vwap={}
        vfiles=[str(x) for x in sorted(vwap_root.glob('????-??.parquet')) if str(min_day)[:7]<=x.stem<=str(max_day)[:7]]
        if vfiles:
            keys=pa.Table.from_pylist([{'ticker':t,'session':d} for t,d in sorted(state_days)])
            con.register('state_dates',keys)
            vwap={(ticker,d):value for ticker,d,value in con.execute('''SELECT p.ticker,p.session,p.vwap
              FROM read_parquet(?) p JOIN state_dates USING(ticker,session)
              WHERE p.session<? AND p.vwap>0 AND p.positive_grouped_activity AND NOT p.grouped_close_conflict
              QUALIFY count(*) OVER(PARTITION BY p.ticker,p.session)=1''',[vfiles,LOCK]).fetchall()}
        actions=action_maps(settings,con,reference,LOCK)
    audit={'formation_close_volume_keys':len(needed),'observed_formation_close_volume_keys':len(marked),
           'first_price_day':min_day,'last_price_day':max_day,'fields':['close','volume','source_sha256','vwap'],
           'forward_price_columns_read':[],'development_partitions':len(allowed),'vwap_monthly_sources':vfiles}
    return marked,vwap,actions,valid_halt_archive(settings),audit


def make_market(records,days,calendar,marked,vwap,actions,halts):
    p,_=policy(); s,regular,o,official=actions
    for r in records:
        if 'market_status' in r:
            continue
        security=r['dated_identity']; ticker=security['ticker']; t=r['reaction_index']; state=days[t]
        selected=days[t-LOOKBACK:t+1]; fills=[marked.get((ticker,d)) for d in selected]; bench=[marked.get(('IWM',d)) for d in selected]
        if not all(fills) or not all(bench):
            r['market_status']='unavailable_compatible_trailing_marks';continue
        a=np.asarray([x[0] for x in fills]); b=np.asarray([x[0] for x in bench]); volume=np.asarray([x[1] for x in fills]); mins=cutoff_minutes(calendar,selected)
        mask=blocked_marks(selected,(s.get(ticker,set()),o.get(ticker,set()),official.get(r['cik'],set()),
                                    s.get('IWM',set()),o.get('IWM',set()),halts))
        ix,matrix,stats,reasons=state_rows(a,volume,mins,b,[LOOKBACK],mask,p)
        if len(ix)!=1:
            r['market_status']='action_halt_or_nonqualifying_state'; r['market_gate_reasons']=reasons; continue
        vol,liquidity,beta,slope,short=stats[0]; point=dict(zip(p['predictors'],matrix[0],strict=True))
        raw_reaction=a[-1]/a[-2]-1; market_reaction=b[-1]/b[-2]-1; vw=vwap.get((ticker,state)); dollars=a*volume
        r['market']={**point,'return_5':float(a[-1]/a[-6]-1),'return_20':float(a[-1]/a[-21]-1),
                    'post_disclosure_relative_close_return':float(raw_reaction-market_reaction),'dollar_volume_anomaly':float(np.median(dollars[-5:])/np.median(dollars[-25:-5])),
                    'market_beta':float(beta),'iwm_volatility':float(vol),'market_regime':regime(vol,p),'trend_20':float(slope),
                    'median_dollar_liquidity':float(liquidity),'vwap_displacement':float(a[-1]/vw-1) if vw else None,
                    'industry_relative':None,'last_session':state,'close':float(a[-1]),'cutoff_basis':'Historical close receipt proxy, final vendor vintage',
                    'asset_normal_cash_ex_dates':[d for d in selected if d in regular.get(ticker,set())],
                    'benchmark_normal_cash_ex_dates':[d for d in selected if d in regular.get('IWM',set())],
                    'asset_monthly_and_day_digests':sorted({x[2] for x in fills}),'benchmark_day_digests':sorted({x[2] for x in bench})}
        r['market_status']='compatible_predictor_proxy'


def make_fundamentals(settings,records,*,additional_originals=(),diagnostics=False):
    if not records:
        return
    limits={r['cik'] for r in records}; boundary=max(r['decision_at'] for r in records)
    if boundary.date()>=LOCK:
        boundary=at(LOCK.isoformat()+'T00:00:00+00:00')
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as db:
        raw=[x for x in originals(db,boundary) if x['cik'] in limits]
        balances=db.query('''SELECT n.cik,n.metric,n.value,n.version_id,n.fiscal_year,n.fiscal_quarter,n.period_end,n.accession,
                  coalesce(n.verified_available_at,n.acceptance_proxy_at) AS available_at
            FROM sec_normalized_v1 n WHERE n.cik IN (SELECT unnest(?::BIGINT[])) AND n.unit='USD' AND n.period_kind='quarter'
              AND n.vintage='current_period' AND n.metric IN ('cash','debt','operating_cash_flow','free_cash_flow','capital_expenditures')
              AND coalesce(n.verified_available_at,n.acceptance_proxy_at)<? ORDER BY available_at''',[sorted(limits),boundary])
    profile=defaultdict(list); liq=defaultdict(list)
    for x in raw:profile[x['cik']].append(x)
    supplements=defaultdict(list)
    for x in additional_originals:supplements[x['cik']].append(x)
    for x in balances:liq[x['cik']].append(x)
    business=json.loads(open('config/phase18_fundamental_v1.json').read())
    for r in records:
        t=r['decision_at']; facts=first_reports([x for x in profile[r['cik']] if x['available_at']<t]); now=max((i for m,i in facts if m=='revenue'),default=None)
        available={}; details={}
        if now is not None:
            for m in ('cash','debt','operating_cash_flow','free_cash_flow','capital_expenditures'):
                okay=[x for x in liq[r['cik']] if x['metric']==m and x['available_at']<t and x['fiscal_year']*4+x['fiscal_quarter']-1==now]
                if okay:
                    old=okay[0]; available[m]=float(old['value']); details[m]={k:old[k] for k in ('available_at','accession','version_id')}
            formed,reason=origin_features(facts,now,t,business,latest_end=152)
        else:
            formed,reason=None,'no_comparable_original_quarter'
        if (not formed or formed['margin_baselines'].get('persistence') is None) and supplements[r['cik']]:
            # Only fill missing original slots. Keep an already resolved origin and denominator at the same decision clock.
            augmented=first_reports([x for x in supplements[r['cik']] if x['available_at']<t]); augmented.update(facts)
            proposed=max((i for m,i in augmented if m=='revenue'),default=None)
            if proposed is not None and (formed is None or proposed==now):
                candidate,_=origin_features(augmented,proposed,t,business,latest_end=152)
                if candidate and candidate['margin_baselines'].get('persistence') is not None:
                    formed,reason,facts,now=candidate,None,augmented,proposed
        r['fundamentals']={'status':'compatible_acceptance_proxy' if formed else reason,**available,'balance_evidence':details,
                           'revenue_growth_persistence':formed['revenue_baselines']['persistence'] if formed else None,
                           'trailing_yoy_median':formed['revenue_baselines']['trend'] if formed else None,
                           'gaap_operating_margin':formed['margin_baselines'].get('persistence') if formed else None,
                           'operating_margin_persistence_forecast':formed['margin_baselines'].get('persistence') if formed else None,
                           'valuation':None,'valuation_missing_reason':'No verified historical current share count and enterprise basis',
                           'input_proof':[{k:x[k] for k in (('available_at','accession','version_id','recovery_basis','raw_payload_sha256')
                               if 'recovery_basis' in x else ('available_at','accession','version_id'))} for x in formed['used']] if formed else []}
        if diagnostics:
            r['fundamentals']['original_slots']={m:{str(i):{'accession':x['accession'],'concept':x['concept'],
                'period_end':x['period_end'],'available_at':x['available_at']} for (metric,i),x in facts.items()
                if metric==m and now is not None and now-7<=i<=now} for m in ('revenue','operating_income')}
            r['fundamentals']['origin_slot']=now


def disjoint(rows):
    count=0; prior=None
    for a,b in sorted({(r['horizons']['20']['entry'],r['horizons']['20']['exit']) for r in rows},key=lambda w:w[1]):
        if prior is None or a>prior:
            count+=1;prior=b
    return count


def kish(counts):
    return sum(counts)**2/sum(n*n for n in counts) if counts else 0.


def gate_family(events,records,p):
    g=p['feasibility']; picked=[r for r in records if r['positive'] and r['horizons']['20']['pre_boundary']]
    joint=[r for r in picked if r['market_status']=='compatible_predictor_proxy' and r['fundamentals']['revenue_growth_persistence'] is not None
            and r['fundamentals']['gaap_operating_margin'] is not None]
    observed=[r for r in picked if r['dated_identity']]; more=[r for r in observed if r['dated_identity']['identity_end']>r['horizons']['20']['exit']]
    dates={r['decision_session'] for r in joint}; years=Counter(x.year for x in dates)
    q=Counter((r['decision_session'].year,(r['decision_session'].month-1)//3+1) for r in joint)
    blocks=Counter(r['reaction_index']//21 for r in joint); firms=Counter(r['cik'] for r in joint)
    maximum=disjoint(joint); effective=min(maximum,kish(list(blocks.values())),kish(list(firms.values())))
    normal=NormalDist(); factor=normal.inv_cdf(1-g['two_sided_alpha']/2)+normal.inv_cdf(g['power'])
    mde=factor*g['hypothetical_cluster_sd']/math.sqrt(effective) if effective else None
    stress=factor*g['stress_cluster_sd']/math.sqrt(effective) if effective else None
    frac=len(joint)/len(picked) if picked else 0
    largest=max(q.values(),default=0)/len(joint) if joint else None
    def coverage(keys,scope):
        return {k:sum(scope(r).get(k) is not None for r in picked) for k in keys}
    checks={'eligible_event_floor':len(joint)>=g['minimum_verified_eligible_events'],'issuer_floor':len(firms)>=g['minimum_issuers'],
       'calendar_quarter_floor':len(q)>=g['minimum_calendar_quarters'],'year_floor':len(years)>=g['minimum_years'],
       'disjoint_window_floor':maximum>=g['minimum_disjoint_primary_windows'],'quarter_concentration':largest is not None and largest<=g['maximum_quarter_share'],
       'joint_feature_floor':frac>=g['minimum_joint_feature_fraction'],'power_floor':mde is not None and mde<=g['maximum_primary_mde']}
    pos=[e for e in events if e['status']=='source_verified' and e['positive']]
    return {'retained_rows':len(events),'source_status':dict(Counter(e['status'] for e in events)),
            'reasons':dict(Counter(e['reason'] for e in events)), 'verified_positive':len(pos),'verified_positive_issuers':len({e['cik'] for e in pos}),
            'verified_positive_event_dates':len({str(e['acceptance_at'])[:10] for e in pos}),
            'verified_positive_calendar_quarters':len({str(e['acceptance_at'])[:4]+'Q'+str((int(str(e['acceptance_at'])[5:7])-1)//3+1) for e in pos}),
            'verified_positive_by_year':dict(Counter(str(e['acceptance_at'])[:4] for e in pos)),
            'verified_positive_with_prior_comparable':sum(bool(e['prior_known']) for e in pos),
            'eligible_pre_boundary_clock':len(picked),'dated_identity':len(observed),'expected_covered_through_exit_by_identity_only':len(more),
            'market_feature_rows':sum(r['market_status']=='compatible_predictor_proxy' for r in picked),
            'net_no_outcome_claim':'Membership span is a price-blind coverage proxy. Terminal proceeds and actual opening marks are unknown.',
            'market_status':dict(Counter(r['market_status'] for r in picked)),
            'primary_business_feature_counts':coverage(p['primary_features']['business'],lambda r:r),
            'primary_quantitative_feature_counts':coverage(p['primary_features']['quantitative'],lambda r:{**r.get('market',{}),**r['fundamentals']}),
            'vwap_rows':sum((r.get('market') or {}).get('vwap_displacement') is not None for r in picked),
            'joint_feature_rows':len(joint),'joint_fraction':frac,'joint_issuers':len(firms),'joint_forecast_dates':len(dates),
            'joint_periods':len(q),'joint_years':dict(years),'largest_calendar_quarter_share':largest,
            'repeated_issuer_observations':sum(v-1 for v in firms.values()),'nonoverlap_max':maximum,'occupied_21_session_blocks':len(blocks),
            'issuer_kish':kish(list(firms.values())),'block_kish':kish(list(blocks.values())),'effective_sample_proxy':effective,
            'mde_if_4pp_cluster_sd':mde,'mde_if_6pp_cluster_sd':stress,'checks':checks,'numeric_gate_passed':all(checks.values())}


def review_packets(root,events,p):
    seed=p['sample_seed']; q=p['quality_gate']
    def ordered(rows,salt):
        return sorted(rows,key=lambda e:sha256((seed+salt+e['id']).encode()).digest())
    pool=[e for e in events if e.get('sources')]
    random=[]; difficult=[]; seen=set()
    for family in FAMILIES:
        family_rows=[e for e in pool if e['family']==family]
        for e in ordered(family_rows,'random')[:q['random_cases']//4]:
            random.append(e);seen.add(e['id'])
    for family in FAMILIES:
        group=[e for e in pool if e['family']==family and e['id'] not in seen]
        positives=[e for e in group if e['positive'] and e['status']=='source_verified']; negatives=[e for e in group if e not in positives]
        difficulty=sorted(negatives,key=lambda x:(not any(k in x['reason'].lower() for k in ('amend','compar','timing','identity','binding','clock','prior')),x['id']))
        selection=(ordered(positives,'positive')[:1]+difficulty)[:q['difficult_cases']//4]
        difficult.extend(selection);seen.update(e['id'] for e in selection)
    template=[]; packet=[]; key=[]
    for i,e in enumerate(random+difficult,1):
        case=f'P19-{i:02d}'; src=e.get('current'); old=e.get('prior')
        public={'case':case,'family':e['family'],'accession':e['accession'],'issuer_cik':e['cik'],'source_links':e.get('sources',[]),
                'local_as_filed_native_locators':[{'archive':x['zip_path'],'member':x['member'],'row':x['row_number']} for x in (src,old) if x and x.get('zip_path')],
                'task':'Record the source-backed event classification, numeric values and units, earliest verified public or acceptance time, period alignment, and prior/duplicate/amendment issues.'}
        packet.append(public); key.append({'case':case,'event_id':e['id'],'machine_status':e['status'],'machine_reason':e['reason'],
                   'machine_acceptance':e['acceptance_at'],'machine_magnitude':e['magnitude'],'is_difficult':i>len(random)})
        template.append({'case':case,'status':None,'verified_facts':[],'source_location_or_quote':None,'acceptance_clock':None,'clock_and_period_agree':None,'notes':None})
    save_json(root/'INDEPENDENT_REVIEW_PACKET.json',{'sample':'Outcomes hidden. Fixed hash random plus intentionally difficult cases. Completeness limited to retained sources.',
      'cases':packet})
    save_json(root/'review-machine-key.json',{'packet_sha256':sha(root/'INDEPENDENT_REVIEW_PACKET.json'),'cases':key})
    save_json(root/'HUMAN_REVIEW_TEMPLATE.json',{'packet_sha256':sha(root/'INDEPENDENT_REVIEW_PACKET.json'),'reviewer':None,
      'independent_attestation':False,'cases':template})
    lines=['# Phase 19 independent extraction review','', 'Use original sources and record your findings in `HUMAN_REVIEW_TEMPLATE.json`.',
           'For each case record an original quotation or exact statement position, amounts, units, periods, acceptance time, and applicable exclusions.',
           'Leave outcomes and investment judgments out. Treat missing evidence, private purchases, and amendments explicitly.','']
    for c in packet:
        lines.append(f'## {c["case"]} · {c["family"]} · CIK {c["issuer_cik"]}')
        lines.append('')
        lines.extend(f'- [Source {i}]({s})' for i,s in enumerate(c['source_links'],1))
        lines.extend(f'- As-filed {l["member"]} row {l["row"]} in `{l["archive"]}`.' for l in c['local_as_filed_native_locators'])
        lines.append('')
    (root/'INDEPENDENT_REVIEW_PACKET.md').write_text('\n'.join(lines))
    return {'random_cases':len(random),'difficult_cases':len(difficult),'human_reviews_received':0,'human_gate':'pending',
            'packet_sha256':sha(root/'INDEPENDENT_REVIEW_PACKET.json')}


def form(settings,root,p,events):
    start=perf_counter(); calendar,days,records=build_roster(events,p)
    marked,vwap,actions,halts,reads=load_predictor_prices(settings,records,days)
    make_market(records,days,calendar,marked,vwap,actions,halts)
    make_fundamentals(settings,records)
    save_json(root/'event-features.json',records)
    if records:
        basic=('event_id','cik','family','subtype','accession','positive','acceptance_at','decision_session','decision_at','market_status')
        lines=[]
        for r in records:
            fields={k:r[k] for k in basic}
            for names,scope in (('business',r),('quantitative',{**r.get('market',{}),**r['fundamentals']})):
                fields.update({k:scope.get(k) for k in p['primary_features'][names]})
            fields['provenance_json']=json.dumps(r,default=str,ensure_ascii=False)
            lines.append(fields)
        pq.write_table(pa.Table.from_pylist(lines),root/'event-features.parquet',compression='zstd')
    groups={f:gate_family([e for e in events if e['family']==f],[r for r in records if r['family']==f],p) for f in FAMILIES}
    audit=review_packets(root,events,p); passed=[k for k,v in groups.items() if v['numeric_gate_passed']]
    receipt={'numeric_gate_passed_families':passed,'human_review':audit,'models_fit':0,'development_forward_returns_read':0,'locked_outcome_rows_read':0,
              'future_model_gate_passed':False,'decision':'keep_outcomes_closed_pending_numeric_and_independent_source_review',
              'identity_and_market_reads':reads,'groups':groups,'feature_rows':len(records),'event_features_sha256':sha(root/'event-features.json'),
              'runtime_s':round(perf_counter()-start,3),'peak_rss_bytes':peak_rss_bytes(),'financial_cost_usd':0}
    save_json(root/'gate.json',receipt)
    return receipt
