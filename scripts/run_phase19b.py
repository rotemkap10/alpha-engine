"""Expand historical RPO evidence while keeping the Phase 19 outcome gate sealed."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import csv
import fcntl
import gzip
import json
import math
import os
import shutil

for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[variable]='1'

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.normalization import TAGS
from alpha_engine.data.storage import Store
from alpha_engine.features.analogue_library import archive, attach, connect, guard, sha
from alpha_engine.features.analogue_state import LOOKBACK, policy as analogue_policy
from alpha_engine.features.conditional_paths import save_json
from phase11_data import dated_industry
from phase19_events import at, rpo_pairs
from phase19_formation import build_roster, disjoint, gate_family, load_predictor_prices, make_fundamentals, make_market
from phase19_sources import load
from phase19b_sources import BODY, CEILING, MAX_DOCS, RETAINED, SEED, acquired_receipts, candidates, collect, local_originals, locators

POLICY=Path('config/phase19_event_hybrid_v1.json')
PRIOR=('registration.json','plan-seal.json','gate.json','reconstructed-events.json','rpo-native-facts.json',
       'event-features.json','event-features.parquet','INDEPENDENT_REVIEW_PACKET.json','INDEPENDENT_REVIEW_PACKET.md','HUMAN_REVIEW_TEMPLATE.json')
CORE=('revenue_growth_persistence','gaap_operating_margin')


def rpo_events(rows):
    return [r for r in rows if r['subtype']=='rpo']


def positives(events):
    return [r for r in events if r['status']=='source_verified' and r['positive']]


def complete(r):
    return (r['horizons']['20']['pre_boundary'] and r['market_status']=='compatible_predictor_proxy'
            and all(r['fundamentals'][key] is not None for key in CORE))


def quarter(day):
    return f'{day.year}Q{(day.month-1)//3+1}'


def supplement_originals(settings,ciks):
    """Re-join direct, accession-linked US-GAAP quarter facts omitted by normalization."""
    terms={name:m for m in ('revenue','operating_income') for name in TAGS[m]}
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as db:
        rows=db.query('''SELECT f.cik,f.concept,f.unit,f.observation_id AS version_id,f.period_start,f.period_end,
                try_cast(f.value_raw AS DECIMAL(38,9)) AS amount, f.payload_sha256 AS raw_payload_sha256,d.accession,
                greatest(d.acceptance_at,e.acceptance_at,coalesce(f.availability_at,d.acceptance_at),
                  coalesce(d.availability_at,d.acceptance_at),coalesce(e.availability_at,e.acceptance_at)) AS available_at,
                c.fiscal_year,c.fiscal_quarter
           FROM sec_fiscal_calendar_v1 c
           JOIN filings d ON d.cik=c.cik AND d.accession=c.calendar_accession AND d.provider='sec' AND d.period_end=c.period_end
           JOIN sec_fiscal_calendar_v1 prior ON prior.cik=c.cik AND prior.fiscal_year*4+prior.fiscal_quarter=c.fiscal_year*4+c.fiscal_quarter-1
           JOIN filings e ON e.cik=prior.cik AND e.accession=prior.calendar_accession AND e.provider='sec' AND e.period_end=prior.period_end
           JOIN fundamental_facts f ON f.cik=d.cik AND f.accession=d.accession AND f.provider='sec' AND f.period_end=d.period_end
               AND f.period_start=prior.period_end+1
           WHERE c.cik IN (SELECT unnest(?::BIGINT[])) AND c.fiscal_year>=2016 AND d.acceptance_at<TIMESTAMPTZ '2023-01-01'
               AND e.acceptance_at<d.acceptance_at AND d.payload_sha256 IS NOT NULL AND e.payload_sha256 IS NOT NULL
               AND ((d.form='10-K' AND c.fiscal_quarter=4) OR (d.form='10-Q' AND c.fiscal_quarter BETWEEN 1 AND 3))
               AND f.taxonomy='us-gaap' AND f.unit='USD' AND f.concept IN (SELECT unnest(?::VARCHAR[]))
               AND f.payload_sha256 IS NOT NULL AND date_diff('day',f.period_start,f.period_end) BETWEEN 69 AND 109
               AND try_cast(f.value_raw AS DECIMAL(38,9)) IS NOT NULL
           ORDER BY f.observation_id''',[sorted(ciks),list(terms)])
    groups=defaultdict(list)
    for r in rows:
        groups[r['cik'],r['accession'],terms[r['concept']]].append(r)
    valid=[]
    for (*_,metric),group in groups.items():
        # Cross-tag disagreement may indicate a genuinely different accounting definition.
        if len({(r['amount'],r['period_start'],r['period_end']) for r in group})!=1:
            continue
        chosen=min(group,key=lambda r:(TAGS[metric].index(r['concept']),r['version_id']))
        valid.append({**chosen,'metric':metric,'value':chosen['amount'],'recovery_basis':'original standalone raw USD and accession-bound fiscal start/end'})
    return valid


def form(settings,events,p,*,diagnostics=False,extra_originals=()):
    cal,days,records=build_roster(events,p)
    if not records:
        return records,days,[]
    additions=[*supplement_originals(settings,{r['cik'] for r in records}),*extra_originals]
    make_fundamentals(settings,records,additional_originals=additions,diagnostics=diagnostics)
    audits=[]
    market_policy,_=analogue_policy()
    for i in range(0,len(records),360):
        batch=records[i:i+360]
        marked,vwap,actions,halts,reads=load_predictor_prices(settings,batch,days)
        make_market(batch,days,cal,marked,vwap,actions,halts)
        if diagnostics:
            for r in batch:
                security=r['dated_identity']; t=r['reaction_index']
                if not security or r['market_status'] not in ('unavailable_compatible_trailing_marks','action_halt_or_nonqualifying_state'):
                    continue
                ticker=security['ticker']; span=days[t-LOOKBACK:t+1]; splits,_,special,issuer=actions
                r['market_detail']={'missing_asset_sessions':[d for d in span if (ticker,d) not in marked],
                    'missing_IWM_sessions':[d for d in span if ('IWM',d) not in marked],
                    'split_sessions':sorted(set(span)&splits.get(ticker,set())),
                    'special_cash_sessions':sorted(set(span)&special.get(ticker,set())),
                    'issuer_action_sessions':sorted(set(span)&issuer.get(r['cik'],set())),
                    'benchmark_action_sessions':sorted(set(span)&(splits.get('IWM',set())|special.get('IWM',set()))),
                    'venue_halt_sessions':sorted(set(span)&halts)}
                if r.get('market_gate_reasons',{}).get('anchors_below_liquidity_floor'):
                    marks=[marked[ticker,d] for d in span[-20:]]
                    close=marks[-1][0]; notional=float(np.median([x*y for x,y,_ in marks]))
                    r['market_detail'].update(formation_close=close,trailing_median_dollar_volume=notional,
                        below_registered_close_floor=close<market_policy['minimum_close'],
                        below_registered_notional_floor=notional<market_policy['minimum_median_dollar_volume_20'])
        audits.append({k:v for k,v in reads.items() if k!='vwap_monthly_sources'})
    if diagnostics:
        explain_identity(settings,records)
    return records,days,audits


def explain_identity(settings,records):
    missing=[r for r in records if r['market_status']=='dated_cik_share_class_missing_or_ambiguous']
    if not missing:
        return
    _,identity,_,_=archive(settings)
    with connect(settings) as db:
        attach(db,identity)
        db.register('missing_ciks',pa.Table.from_pylist([{'event_id':r['event_id'],'cik':r['cik'],'day':r['decision_session']} for r in missing]))
        candidates=defaultdict(list)
        for event,ticker,figi,digest in db.execute('''SELECT m.event_id,i.ticker,i.share_class_figi,i.source_blob_sha256
           FROM missing_ciks m JOIN identity i ON i.cik=m.cik AND m.day>=i.ref_session AND m.day<i.end_day
           ORDER BY m.event_id,i.ticker''').fetchall():
            candidates[event].append({'ticker':ticker,'share_class_figi':figi,'source_sha256':digest})
    for r in missing:
        pool=candidates[r['event_id']]
        r['market_detail']={'dated_candidate_count':len(pool),'dated_candidates':pool,
            'reason':'no_dated_identity_interval' if not pool else 'multiple_dated_share_class_rows' if len(pool)>1 else 'missing_share_class_figi'}


def regressions(old,new):
    after={r['event_id']:r for r in new}
    for r in old:
        if complete(r):
            match=after.get(r['event_id'])
            if not match or not complete(match):
                raise ValueError(f"A frozen complete event was lost: {r['event_id']}")
            for k in CORE:
                if r['fundamentals'][k]!=match['fundamentals'][k]:
                    raise ValueError('A frozen complete predictor changed')
            if r['market']!=json.loads(json.dumps(match['market'],default=str)):
                raise ValueError('A frozen complete market block changed')


def old_inputs(root):
    p=load(POLICY); old=root.parent/'phase19'
    if sha(POLICY)!=load(old/'registration.json')['policy_sha256']:
        raise ValueError('The Phase 19 policy changed')
    registration=root/'registration.json'
    if not registration.exists():
        save_json(registration,{'policy_sha256':sha(POLICY),'prior_sha256':{f:sha(old/f) for f in PRIOR},
                  'registered_at':datetime.now(UTC),'scope':'RPO evidence and feature recovery only','forward_returns_read':0,
                  'additional_limits':{'transfer':CEILING,'storage':RETAINED,'documents':MAX_DOCS},'seed':SEED})
    assert all(sha(old/f)==digest for f,digest in load(registration)['prior_sha256'].items())
    return p,old


def documented_rpo(settings,old,receipts,p):
    events,audit=rpo_pairs(settings,load(old/'rpo-native-facts.json'),p,periodic=receipts)
    return rpo_events(events),audit


def blockers(rows,before,events,p):
    now={r['event_id']:r for r in rows}; source={e['id']:e for e in events}
    distribution=Counter(); diagnostics=[]
    for old in before:
        if complete(old):
            continue
        r=now.get(old['event_id']); e=source.get(old['event_id'])
        if not r or not e:
            raise ValueError('A frozen positive RPO event disappeared')
        missing=[k for k in p['primary_features']['business'] if old.get(k) is None]
        missing.extend(k for k in p['primary_features']['quantitative'] if
                       {**old.get('market',{}),**old['fundamentals']}.get(k) is None)
        market=old['market_status']; fin=old['fundamentals']; tags=[]
        if market=='dated_cik_share_class_missing_or_ambiguous':
            tags.append('historical_security_identity')
        if market=='prior_66_session_identity_span_unverified':
            tags.extend(('historical_security_identity','insufficient_trailing_history'))
        if market=='unavailable_compatible_trailing_marks':
            tags.extend(('incomplete_market_features','insufficient_trailing_history'))
        if old.get('market_gate_reasons',{}).get('anchors_blocked_actions'):
            tags.append('corporate_action_or_venue_halt')
        if old.get('market_gate_reasons',{}).get('anchors_below_liquidity_floor'):
            tags.append('registered_market_liquidity_floor')
        if market=='outside_complete_primary_boundary':
            tags.append('registered_outcome_boundary')
        if not all(fin[k] is not None for k in CORE):
            tags.append('missing_financial_observations')
        if fin['status'] in ('no_comparable_seasonal_denominator','insufficient_asof_yoy_history','no_comparable_original_quarter'):
            tags.append('missing_comparable_reporting_periods')
        if not (e['current'].get('secondary') and (e.get('prior') or {}).get('secondary')):
            tags.append('original_filing_lineage')
        distribution.update(tags)
        diagnostics.append({'event_id':r['event_id'],'cik':r['cik'],'accession':r['accession'],'acceptance_at':r['acceptance_at'],
            'decision_session':r['decision_session'],'fiscal_slot':e['current']['slot'],'missing_primary_fields_before':missing,
            'blocker_groups':tags,'phase19_market_status':market,'market_detail':r.get('market_detail'),
            'phase19_fundamental_status':fin['status'],'available_original_fiscal_slots':r['fundamentals'].get('original_slots'),
            'original_current_and_prior_refs':e['sources'],'phase19b_fundamental_status':r['fundamentals']['status'],
            'complete_after_local_remediation':complete(r)})
    return {'rows':diagnostics,'overlapping_blockers':dict(distribution),
            'primary_missing_fields':dict(Counter(k for r in diagnostics for k in r['missing_primary_fields_before'])),
            'old_financial_statuses':dict(Counter(r['phase19_fundamental_status'] for r in diagnostics)),
            'old_market_statuses':dict(Counter(r['phase19_market_status'] for r in diagnostics)),
            'recovered_from_existing_data':sum(r['complete_after_local_remediation'] for r in diagnostics)}


def estimate_originals(inventory):
    probes=sorted(inventory.values(),key=lambda r:sha256((SEED+r['accession']).encode()).digest())[:64]
    raw=[]; compressed=[]
    for r in probes:
        with gzip.open(r['path'],'rb') as f:
            raw.append(len(f.read(BODY+1)))
        compressed.append(r['path'].stat().st_size)
    return {'comparison_sample_files':len(probes),'observed_prefix_body_median_bytes':median(raw),
            'observed_compressed_file_median_bytes':median(compressed),'sample_body_cap_hits':sum(n>BODY for n in raw),
            'observed_capped_body_mean_bytes':sum(raw)/len(raw)}


def select_plan(rows,prior,needs):
    picked=[]; seen=set(); docs={}; partial=Counter(quarter(r['decision_session']) for r in prior if complete(r))
    eligible=defaultdict(list)
    for r in rows:
        if complete(r):
            eligible[quarter(r['decision_session'])].append(r)
    def seed(r):
        return sha256((SEED+r['accession']).encode()).digest()
    windows=[r for r in prior if complete(r)]
    used_ciks=Counter()
    for q in eligible:
        eligible[q].sort(key=seed)
    while eligible:
        q=min(eligible,key=lambda key:(partial[key],key))
        group=eligible[q]
        r=min(group,key=lambda s:(len({x['accession'] for x in needs[s['event_id']]}-docs.keys()),
                                  used_ciks[s['cik']],s['decision_session'] in seen,seed(s)))
        group.remove(r)
        if not group:
            eligible.pop(q)
        additional={x['accession']:x for x in needs[r['event_id']] if x['accession'] not in docs}
        if len(docs)+len(additional)>MAX_DOCS:
            continue
        picked.append(r); docs.update(additional); used_ciks[r['cik']]+=1
        partial[q]+=1; seen.add(r['decision_session'])
    return list(docs.values()),picked,{'projected_complete_quarters':len(partial),'projected_disjoint_windows':disjoint(windows+picked),
                                      'projected_candidate_quarters':dict(Counter(quarter(r['decision_session']) for r in picked))}


def seal_plan(settings,root,p,old):
    if (root/'plan.json').exists():
        raise ValueError('The Phase 19B plan is already frozen')
    prior_events=rpo_events(load(old/'reconstructed-events.json'))
    prior=[r for r in load(old/'event-features.json') if r['subtype']=='rpo' and r['positive']]
    retained=local_originals(settings.data_dir)
    events,audit=documented_rpo(settings,old,retained,p)
    records,_,reads=form(settings,positives(events),p,diagnostics=True)
    regressions(prior,records)
    diag=blockers(records,prior,events,p)
    assert len(diag['rows'])==112
    save_json(root/'phase19-incomplete-audit.json',diag)
    local_gate=gate_family(events,records,p)
    known={x['accession'] for x in retained.values()} | {f['accession'] for e in events for f in (e['current'],e.get('prior')) if f and f.get('secondary')}
    universe=locators(settings)
    possible=candidates(universe,known,{r['event_id'] for r in records},p)
    loc,_,pre_reads=form(settings,[r for r,_ in possible],p)
    docs,chosen,projection=select_plan(loc,records,{r['id']:a for r,a in possible})
    observed=estimate_originals(retained)
    planned={'documents':docs,'candidate_count':len(possible),'prequalified_candidate_count':sum(map(complete,loc)),
             'selected_projection_ids':[r['event_id'] for r in chosen],'size_estimation':observed,
             'projected_body_transfer_bytes_if_all_attempted':round(len(docs)*observed['observed_capped_body_mean_bytes']),
             'projected_compressed_payload_bytes':round(len(docs)*observed['observed_compressed_file_median_bytes']),
             'projected_complete_events_upper_bound':len(chosen),'local_gate':local_gate,'local_rpo_sources':audit,
             'local_original_receipts':len(retained),'outcome_blind_projected_roster':reads+pre_reads,
             'available_raw_fiscal_locators':len(universe),'forecast_contains_only_predecision_features':True,**projection}
    save_json(root/'plan.json',planned)
    save_json(root/'plan-seal.json',{'plan_sha256':sha(root/'plan.json'),'policy_sha256':sha(POLICY)})
    budget_projection(root,docs,chosen,records,{row['id']:needs for row,needs in possible},observed)
    return planned


def budget_projection(root,docs,chosen,prior,needs,observed):
    mean=observed['observed_capped_body_mean_bytes']
    n=min(len(docs),math.floor((CEILING-BODY)/mean))
    prefix={r['accession'] for r in docs[:n]}
    projected=[r for r in chosen if all(d['accession'] in prefix for d in needs[r['event_id']])]
    rate=1-observed['sample_body_cap_hits']/observed['comparison_sample_files']
    baseline=[r for r in prior if complete(r)]
    save_json(root/'resource-estimate.json',{'projected_attempts_within_cap':n,'projected_transfer_bytes':round(mean*n),
              'projected_persistent_compressed_payload_bytes':round(observed['observed_compressed_file_median_bytes']*n*rate),
              'projected_total_extra_storage_range_bytes':[20_000_000,60_000_000],
              'projected_readable_pair_candidate_upper_bound':len(projected),
              'projected_complete_events_before_parser_failures':round(sum(rate**len(needs[r['event_id']]) for r in projected),1),
              'projected_eligible_quarters_if_prefix_fully_verified':len({quarter(r['decision_session']) for r in baseline+projected}),
              'projected_disjoint_windows_if_prefix_fully_verified':disjoint(baseline+projected),
              'observed_body_sample':observed,'scope':'Outcome-blind estimate. Actual transfer is capped by durable per-request reservations.'})


def write_coverage(settings,root,events,records,days):
    tags,industry_sources=dated_industry({r['cik'] for r in records},days)
    by_id={e['id']:e for e in events}
    matrix={}
    detail=[]
    for r in records:
        e=by_id[r['event_id']]; now=e['current']; prior=e['prior']
        code=int(tags[r['cik']][r['reaction_index']]) if r['cik'] in tags else 0
        q=quarter(r['decision_session']); fy=now['slot']//4; fp=now['slot']%4+1
        key=(q,fy,fp,r['cik'],code)
        bucket=matrix.setdefault(key,Counter())
        market=r['market_status']=='compatible_predictor_proxy'
        identity=r['dated_identity']
        clock=r['horizons']['20']['pre_boundary']
        numbers={'positive_events':1,'preboundary':clock,'current_originals':bool(now.get('secondary')),
                 'prior_originals':bool(prior and prior.get('secondary')),'dated_identity':bool(identity),
                 'expected_cover_through_exit':bool(clock and identity and identity['identity_end']>r['horizons']['20']['exit']),
                 'market_features':market,'revenue_growth_persistence':r['fundamentals'][CORE[0]] is not None,
                 'gaap_operating_margin':r['fundamentals'][CORE[1]] is not None,'complete':complete(r)}
        bucket.update(numbers)
        detail.append({'event_id':r['event_id'],'date':r['decision_session'],'calendar_quarter':q,'fiscal_year':fy,
          'fiscal_quarter':fp,'cik':r['cik'],'dated_sic_major_group':code or None,
          'current_accession':now['accession'],'prior_accession':(prior or {}).get('accession'),
          'market_status':r['market_status'],'fundamental_status':r['fundamentals']['status'],**numbers})
    fields=['calendar_quarter','fiscal_year','fiscal_quarter','issuer_cik','dated_sic_major_group',
            'positive_events','preboundary','current_originals','prior_originals','dated_identity','expected_cover_through_exit',
            'market_features','revenue_growth_persistence','gaap_operating_margin','complete']
    with (root/'coverage-matrix.csv').open('w',newline='') as file:
        writer=csv.writer(file); writer.writerow(fields)
        for key,values in sorted(matrix.items()):
            writer.writerow([*key[:-1],key[-1] or '',*(values[field] for field in fields[5:])])
    save_json(root/'positive-coverage.json',{'events':detail,'industry_sources':industry_sources})
    return {'positive_rows':len(detail),'known_historical_industry':sum(x['dated_sic_major_group'] is not None for x in detail),
            'complete_by_quarter':dict(sorted(Counter(x['calendar_quarter'] for x in detail if x['complete']).items())),
            'positive_by_quarter':dict(sorted(Counter(x['calendar_quarter'] for x in detail).items()))}


def finish(settings,root,p,old,plan):
    from phase11b_coverage import source_receipts
    from phase11b_refresh_schedule import status
    from phase19b_review import original_review, targeted_review
    from phase19b_rpo_alternatives import inspect as inspect_rpo_alternatives
    from phase19b_standalone import inspect_originals
    from verify_phase12 import verify_ledger

    previous=rpo_events(load(old/'reconstructed-events.json')); old_positive={r['id'] for r in positives(previous)}
    baseline=[r for r in load(old/'event-features.json') if r['subtype']=='rpo' and r['positive']]
    capture=load(root/'capture.json')
    acquired=acquired_receipts(capture); retained=local_originals(settings.data_dir)
    events,audit=documented_rpo(settings,old,retained|acquired,p)
    formerly_verified={e['id']:e for e in previous if e['status']=='source_verified'}
    for e in events:
        other=formerly_verified.get(e['id'])
        if other:
            assert (e['status'],e['positive'],e['magnitude'],str(e['acceptance_at']))==(
                other['status'],other['positive'],other['magnitude'],other['acceptance_at'])
    assert set(formerly_verified)<={r['id'] for r in events}
    before=load(root/'phase19-incomplete-audit.json')
    local_extra,finance_local=inspect_originals(settings,before,retained)
    capture_extra,finance_capture=inspect_originals(settings,before,acquired)
    save_json(root/'standalone-local-audit.json',finance_local)
    save_json(root/'standalone-capture-audit.json',finance_capture)
    alternatives=inspect_rpo_alternatives(retained,{x['accession'] for x in locators(settings).values()})
    save_json(root/'alternate-rpo-source-audit.json',alternatives)
    records,days,reads=form(settings,positives(events),p,diagnostics=True,extra_originals=[*local_extra,*capture_extra])
    regressions(baseline,records)
    final_blockers=blockers(records,baseline,events,p)
    save_json(root/'final-incomplete-audit.json',final_blockers)
    by_id={r['event_id']:r for r in records}; assert old_positive<=by_id.keys()
    recovered=[r['event_id'] for r in before['rows'] if complete(by_id[r['event_id']])]
    initial=plan['local_gate']['verified_positive']
    local_new=initial-len(old_positive)
    gate=gate_family(events,records,p)
    assert gate['joint_feature_rows']==sum(map(complete,records))
    assert all(not r['forward_price_columns_read'] and str(r.get('last_price_day',''))<'2023-01-01' for r in reads)
    for r in records:
        assert at(r['acceptance_at'])<r['decision_at']
        assert all(at(x['available_at'])<r['decision_at'] for x in r['fundamentals']['input_proof'])
        assert r['horizons']['20']['pre_boundary']==(r['horizons']['20']['maturity'].isoformat()<'2023-01-01')
        assert not r.get('market') or r['market']['last_session']==r['decision_session']
    save_json(root/'rpo-events.json',events)
    save_json(root/'rpo-positive-features.json',records)
    columns=['event_id','cik','accession','decision_session','decision_at','market_status']
    values=[{**{k:r[k] for k in columns},**{k:r.get(k) for k in p['primary_features']['business']},
             **{k:{**r.get('market',{}),**r['fundamentals']}.get(k) for k in p['primary_features']['quantitative']},
             'complete':complete(r),'provenance':json.dumps(r,default=str)} for r in records]
    parquet=root/'rpo-positive-features.parquet'
    pq.write_table(pa.Table.from_pylist(values),parquet,compression='zstd')
    assert pq.ParquetFile(parquet).metadata.num_rows==len(records)
    coverage=write_coverage(settings,root,events,records,days)
    human=original_review(root,old,settings)
    human.update(targeted_review(root,events,old_positive | formerly_verified.keys(),acquired,
                                audit['retained_inline_source_extension']['excluded_originals']))
    _,network=source_receipts()
    history=verify_ledger()
    ledger={}
    if (root/'sec-transfer.jsonl').exists():
        for line in (root/'sec-transfer.jsonl').read_text().splitlines():
            r=json.loads(line)
            ledger[r['request_id']]=r['bytes']
    measured=sum(r['network']['download_bytes'] for r in capture['runs'])
    successful=sum(x['body_bytes'] for x in acquired.values())
    charged=sum(ledger.values())
    assert successful<=measured<=charged<=CEILING
    all_bytes=sum(x.stat().st_size for x in root.rglob('*') if x.is_file())
    free=shutil.disk_usage(root).free
    assert all_bytes<RETAINED and free>=20*2**30
    receipt={'gate':gate,'phase19_verified_positives':len(old_positive),'phase19_complete':sum(map(complete,baseline)),
         'new_local_positive_events':local_new,'new_positive_events_after_capture':gate['verified_positive']-initial,
         'old_incomplete_events_recovered':len(recovered),'recovered_event_ids':recovered,'coverage':coverage,
         'capture':{'attempts':len(capture['attempts']),'outcomes':dict(Counter(x['status'] for x in capture['attempts'].values())),
                    'stop_reason':capture['stop_reason'],'successful_payload_bytes':successful,'measured_transfer_bytes':measured,
                    'durable_transfer_charge_bytes':charged,'local_compressed_payload_bytes':sum(x['path'].stat().st_size for x in acquired.values()),
                    'new_originals':len(acquired),'planned_unattempted':len(plan['documents'])-len(capture['attempts'])},
         'source_audit':audit,'market_reads':reads,'human_review':human,
         'financial_original_audits':{'retained':finance_local['counts'],'acquired':finance_capture['counts']},
         'alternate_rpo_source_audit':alternatives['counts'],
         'numeric_gate_passed':gate['numeric_gate_passed'],'independent_quality_gate_passed':False,'outcome_access_authorized':False,
         'development_forward_returns_read':0,'locked_outcome_rows_read':0,'models_fit':0,'financial_cost_usd':0,
         'prior_digests_verified':network['prior_research_digests_verified'],'previous_trial_ledger_records':history['stage_records'],
         'collector':status()['managed_services'],'file_bytes':all_bytes,'free_disk_bytes':free,
         'event_digest':sha(root/'rpo-events.json'),'feature_digest':sha(parquet)}
    save_json(root/'feasibility.json',receipt)
    return {'positive_events':gate['verified_positive'],'complete_events':gate['joint_feature_rows'],'numeric_gate_passed':gate['numeric_gate_passed'],
            'outcome_access_authorized':False,'originals_acquired':len(acquired),'new_events_two_stages':gate['verified_positive']-len(old_positive)}


def run():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('plan','capture','finish','review'))
    args=parser.parse_args()
    start=perf_counter()
    settings=load_settings(Path('config/settings.yaml')); root=settings.data_dir/'reports/phase19b'; guard(root)
    with (root/'workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p,old=old_inputs(root)
        if args.stage=='plan':
            out=seal_plan(settings,root,p,old)
            console={k:out[k] for k in ('candidate_count','prequalified_candidate_count','projected_complete_events_upper_bound',
                     'projected_complete_quarters','projected_disjoint_windows','projected_body_transfer_bytes_if_all_attempted')}
        elif args.stage=='review':
            from phase19b_review import original_review
            original_review(root,old,settings)
            console={'original_review_cases':24}
        else:
            plan=load(root/'plan.json'); seal=load(root/'plan-seal.json')
            if sha(root/'plan.json')!=seal['plan_sha256'] or sha(POLICY)!=seal['policy_sha256']:
                raise ValueError('The acquisition plan or original gate changed')
            if args.stage=='capture':
                if not (root/'resource-estimate.json').is_file():
                    raise ValueError('Freeze the outcome-blind resource estimate before any SEC requests')
                out=collect(root,plan['documents'],settings)
                console={'attempts':len(out['attempts']),'stop_reason':out['stop_reason'],'runs':out['runs']}
            else:
                console=finish(settings,root,p,old,plan)
        receipt={'runtime_s':round(perf_counter()-start,3),'peak_rss_bytes':peak_rss_bytes(),**console}
        save_json(root/(args.stage+'-measurements.json'),receipt)
        print(json.dumps(receipt,default=str,indent=2))


if __name__=='__main__':
    run()
