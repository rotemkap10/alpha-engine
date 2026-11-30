"""Outcome-blind RPO coverage using retained feature snapshots and filing metadata."""
from collections import Counter, defaultdict
from datetime import date
from math import sqrt
from statistics import NormalDist

import pyarrow as pa

from alpha_engine.data.storage import Store
from alpha_engine.disclosures.context import clock
from alpha_engine.features.analogue_library import action_maps, archive, connect, valid_halt_archive
from phase19_formation import kish

LOCK=date(2023,1,1)

ORIGINAL_SHAPE="""
SELECT n.cik,n.fiscal_year*4+n.fiscal_quarter-1 AS slot,n.metric,n.period_start,n.period_end,
       n.input_concepts[1] AS concept,n.accession,
       greatest(f.acceptance_at,n.acceptance_proxy_at,coalesce(n.verified_available_at,f.acceptance_at)) AS available_at,
       EXISTS (SELECT 1 FROM fundamental_facts gp WHERE gp.cik=n.cik AND gp.provider='sec'
           AND gp.accession=n.accession AND gp.taxonomy='us-gaap' AND gp.concept='GrossProfit'
           AND gp.unit='USD' AND gp.period_start=n.period_start AND gp.period_end=n.period_end
           AND gp.payload_sha256 IS NOT NULL) AS gross_profit_tag
FROM sec_normalized_v1 n JOIN filings f ON f.cik=n.cik AND f.accession=n.accession AND f.provider='sec'
JOIN fundamental_facts r ON r.observation_id=n.input_observation_ids[1] AND r.cik=n.cik AND r.accession=n.accession
 AND r.provider='sec' AND r.taxonomy='us-gaap' AND r.concept=n.input_concepts[1] AND r.unit=n.unit
 AND r.period_start=n.period_start AND r.period_end=n.period_end
WHERE n.cik IN (SELECT unnest(?::BIGINT[])) AND n.period_kind='quarter' AND n.unit='USD'
 AND n.vintage='current_period' AND n.method='reported_standalone' AND n.metric IN ('revenue','operating_income')
 AND n.accession=n.calendar_accession AND len(n.input_observation_ids)=1 AND f.period_end=n.period_end
 AND f.acceptance_at IS NOT NULL AND n.acceptance_proxy_at IS NOT NULL
 AND f.payload_sha256 IS NOT NULL AND r.payload_sha256 IS NOT NULL
 AND ((f.form='10-K' AND n.fiscal_quarter=4) OR (f.form='10-Q' AND n.fiscal_quarter BETWEEN 1 AND 3))
 AND greatest(f.acceptance_at,n.acceptance_proxy_at,coalesce(n.verified_available_at,f.acceptance_at))<?
 AND date_diff('day',n.period_start,n.period_end) BETWEEN 69 AND 109
 ORDER BY available_at,n.accession
"""


def same_basis(a,b):
    if not a or not b:
        return False
    return (a['concept']==b['concept'] and 330<=(a['period_end']-b['period_end']).days<=400
            and abs(((a['period_end']-a['period_start'])-(b['period_end']-b['period_start'])).days)<=10)


def interval_coverage(records,rule,p,denominator,*,price):
    by_issuer=Counter(r['cik'] for r in records)
    by_quarter=Counter(r['decision_session'][:4]+'Q'+str((int(r['decision_session'][5:7])-1)//3+1) for r in records)
    block=Counter(r['reaction_index']//21 for r in records) if price else by_quarter
    disjoint=None
    if price:
        end=''; disjoint=0
        for r in sorted(records,key=lambda r:r['horizons']['20']['exit']):
            if r['horizons']['20']['entry']>end:
                disjoint+=1
                end=r['horizons']['20']['exit']
    n=len(records)
    effective=min(kish(by_issuer.values()),kish(block.values()),disjoint if price else len(block))
    normal=NormalDist()
    multiplier=normal.inv_cdf(1-p['power']['two_sided_alpha']/2)+normal.inv_cdf(p['power']['target_power'])
    mde=multiplier*rule['assumed_cluster_sd']/sqrt(effective) if effective else None
    stress=multiplier*rule['stress_cluster_sd']/sqrt(effective) if effective else None
    peak=max(by_quarter.values(),default=0)/n if n else None
    checks={'paired_cases':n>=rule['paired_cases'],'issuers':len(by_issuer)>=rule['issuers'],
            'quarters':len(by_quarter)>=rule['quarters'],'years':len({k[:4] for k in by_quarter})>=rule['years'],
            'coverage':n/denominator>=rule['coverage'] if denominator else False,
            'concentration':peak is not None and peak<=rule['maximum_quarter_share'],
            'power':mde is not None and mde<=rule['maximum_mde']}
    if price:
        checks['disjoint_windows']=disjoint>=rule['minimum_disjoint_windows']
    return {'cases_metadata_only':n,'roster_denominator':denominator,'issuers':len(by_issuer),'quarters':dict(sorted(by_quarter.items())),
            'largest_quarter_share':peak,'issuer_kish':kish(by_issuer.values()),'calendar_kish':kish(block.values()),
            'effective_information_upper_bound':effective,'disjoint_primary_windows':disjoint,'primary_mde':mde,
            'stress_mde':stress,'numeric_checks':checks,'numeric_gate_passed':all(checks.values())}


def business_metadata(settings,records,cover,p):
    limit=clock('2023-01-01T00:00:00+00:00')
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as db:
        metadata=db.query(ORIGINAL_SHAPE,[sorted({r['cik'] for r in records}),limit])
        conversion=db.query("""SELECT concept,count(*) AS observations FROM fundamental_facts
           WHERE cik IN (SELECT unnest(?::BIGINT[])) AND provider='sec' AND filed_date<'2023-01-01'
             AND regexp_matches(concept,'(?i)remainingperformanceobligation|revenueRecognized.*backlog')
           GROUP BY 1 ORDER BY 2 DESC LIMIT 30""",[sorted({r['cik'] for r in records})])
    shape={}
    for m in metadata:
        shape.setdefault((m['cik'],m['metric'],m['slot']),m)
    counts=Counter(); admitted=[]; details=[]
    for r in records:
        c=r['cik']; cutoff=clock(r['decision_at']); f=cover[r['event_id']]
        t=int(f['fiscal_year'])*4+int(f['fiscal_quarter'])-1
        nextq=shape.get((c,'revenue',t+1))
        prev=shape.get((c,'revenue',t-3))
        stale=shape.get((c,'revenue',t-7))
        reported=shape.get((c,'revenue',t))
        reported_prev=shape.get((c,'revenue',t-4))
        income_now=shape.get((c,'operating_income',t)); income=shape.get((c,'operating_income',t+1))
        future=bool(nextq and nextq['available_at']>cutoff)
        base=same_basis(nextq,prev) and prev['available_at']<=cutoff if future else False
        persistence=bool(same_basis(reported,reported_prev) and reported['available_at']<=cutoff and reported_prev['available_at']<=cutoff)
        seasonal=bool(base and same_basis(prev,stale) and stale['available_at']<=cutoff)
        chain=[shape.get((c,'revenue',t+h)) for h in range(1,5)]
        four=all(x and x['available_at']>cutoff and same_basis(x,shape.get((c,'revenue',t+h-4))) and
                 shape[c,'revenue',t+h-4]['available_at']<=cutoff for h,x in enumerate(chain,1))
        four=bool(four and all(1<=(b['period_start']-a['period_end']).days<=7 and b['concept']==a['concept'] for a,b in zip(chain,chain[1:])))
        margin=bool(future and reported and reported['available_at']<=cutoff and income and income_now
                    and income['accession']==nextq['accession'] and income_now['accession']==reported['accession']
                    and income_now['concept']==income['concept']=='OperatingIncomeLoss')
        gross=bool(future and reported and reported['available_at']<=cutoff and nextq['gross_profit_tag'] and reported['gross_profit_tag'])
        flags={'next_original_revenue':future,'next_compatible_revenue':base,'persistence_metadata':persistence,
               'seasonal_metadata':seasonal,'four_quarters_comparable':four,
               'compatible_operating_margin_change':margin,'gross_margin_change_tag_present':gross,
               'all_primary_and_both_baselines':bool(base and persistence and seasonal)}
        counts.update({k:int(v) for k,v in flags.items()})
        details.append({'event_id':r['event_id'],**flags})
        if flags['all_primary_and_both_baselines']:
            admitted.append(r)
    return {'coverage':counts,'cases':details,'first_observation_metadata_only':True,
            'taxonomy_conversion_like_observations':conversion,'direct_rpo_conversion_validated':False,
            'gate':interval_coverage(admitted,p['business'],p,len(records),price=False)}


def price_metadata(settings,records,p):
    _,_,reference,monthly=archive(settings)
    months={x.stem for x in monthly}
    with connect(settings) as con:
        splits,regular,other,official=action_maps(settings,con,reference,LOCK)
    halts=valid_halt_archive(settings)
    admitted=[]; reasons=Counter(); detail=[]; normal_div=0
    for r in records:
        s=r.get('dated_identity'); w=r['horizons']['20']; flags=[]
        if not w['pre_boundary']:
            flags.append('boundary_crossing')
        if not s or not s.get('figi') or not s.get('identity_sha256'):
            flags.append('no_unique_dated_issue')
        elif w['pre_boundary'] and s['identity_end']<=w['exit']:
            flags.append('identity_or_terminal_coverage_ends_before_exit')
        if w['pre_boundary'] and (w['entry'][:7] not in months or w['exit'][:7] not in months):
            flags.append('archive_partition_not_retained')
        if w['pre_boundary'] and s:
            a,b=map(date.fromisoformat,(w['entry'],w['exit']))
            symbols=(s['ticker'],'IWM','SPY')
            if any(a<=d<=b for sym in symbols for d in splits.get(sym,set())|other.get(sym,set())):
                flags.append('split_or_extraordinary_action')
            if any(a<=d<=b for d in official.get(r['cik'],set())|halts):
                flags.append('official_action_or_venue_halt')
            normal_div+=any(a<=d<=b for sym in symbols for d in regular.get(sym,()))
        if not r.get('sources') or clock(r['acceptance_at'])>=clock(r['decision_at']):
            flags.append('source_or_clock_failure')
        reasons.update(flags)
        if not flags:
            admitted.append(r)
        detail.append({'event_id':r['event_id'],'outcome_blind_blockers':flags})
    return {'metadata_blockers_overlapping':reasons,'cases':detail,'regular_dividend_window_count':normal_div,
            'forward_dataset_columns_read':[],'open_or_terminal_actuals_verified':0,
            'gate':interval_coverage(admitted,p['price'],p,len(records),price=True)}


def predictor_liquidity(settings,rows,cal,min_sessions):
    """Only close and volume at or before each forecast origin. No opens or forward keys."""
    _,_,_,monthly=archive(settings)
    keys=[]
    for r in rows:
        if not r.get('ticker'):
            continue
        sessions=cal.sessions[:cal.sessions.searchsorted(str(r['day']),side='right')][-min_sessions:]
        keys.extend({'id':r['id'],'ticker':r['ticker'],'session':d.date()} for d in sessions)
    if not keys:
        return {}
    lo=min(r['session'] for r in keys); hi=max(r['session'] for r in keys)
    if hi>=LOCK:
        raise ValueError('Outcome-blind predictor query crossed the holdout')
    files=[str(x) for x in monthly if str(lo)[:7]<=x.stem<=str(hi)[:7]]
    if not files:
        return {}
    with connect(settings) as con:
        con.register('formation',pa.Table.from_pylist(keys))
        return {i:(n,liq,close) for i,n,liq,close in con.execute("""WITH keyed AS (
            SELECT f.id,p.session,p.close,p.volume FROM read_parquet(?) p JOIN formation f USING(ticker,session)
            WHERE p.session BETWEEN ? AND ? AND p.session<? AND p.valid_ohlcv AND p.valid_window_start
              AND p.close>0 AND p.volume>0 AND p.source_sha256 IS NOT NULL
            QUALIFY count(*) OVER(PARTITION BY f.id,p.session)=1
          ) SELECT id,count(*),median(close*volume),arg_max(close,session) FROM keyed GROUP BY id""",[files,lo,hi,LOCK]).fetchall()}
