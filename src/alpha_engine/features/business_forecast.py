"""Accession-linked fiscal examples, availability-safe features, and fixed baselines."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from statistics import median

from alpha_engine.data.storage import Store

DAY=timedelta(days=1)
BASELINES=('seasonal','persistence','trend')


def version_coverage(db,cutoff):
    groups=db.query('''SELECT metric,count(*) versions,count(DISTINCT cik) issuers,
             count(DISTINCT (cik,fiscal_year,fiscal_quarter)) issuer_quarters,min(period_end) first_period,max(period_end) last_period,
             count(*) FILTER(WHERE vintage='current_period') current_period,
             count(*) FILTER(WHERE vintage='later_comparative') later_comparative,
             count(*) FILTER(WHERE vintage='amendment') amendment,
             count(*) FILTER(WHERE verified_available_at IS NOT NULL) independently_timed,
             count(*) FILTER(WHERE method='reported_standalone') standalone_versions,
             count(*) FILTER(WHERE method='same_filing_ytd_difference') cumulative_difference
         FROM sec_normalized_v1 WHERE period_kind='quarter' AND coalesce(verified_available_at,acceptance_proxy_at)<?
         GROUP BY metric ORDER BY metric''',[cutoff])
    changed=db.query('''SELECT metric,count(*) slots FROM (SELECT cik,metric,fiscal_year,fiscal_quarter
         FROM sec_normalized_v1 WHERE period_kind='quarter' AND coalesce(verified_available_at,acceptance_proxy_at)<?
         GROUP BY ALL HAVING count(DISTINCT value)>1) GROUP BY metric ORDER BY metric''',[cutoff])
    dimensions=db.query('''SELECT count(DISTINCT cik) issuers,count(DISTINCT (fiscal_year,fiscal_quarter)) fiscal_slots,
         count(DISTINCT (cik,fiscal_year,fiscal_quarter)) issuer_quarters,min(period_end) first_period,max(period_end) last_period,
         count(*) FILTER(WHERE acceptance_proxy_at IS NULL) without_acceptance
         FROM sec_normalized_v1 WHERE period_kind='quarter' AND coalesce(verified_available_at,acceptance_proxy_at)<?''',[cutoff])[0]
    diagnostics=db.query('''SELECT reason,sum(observations)::BIGINT count FROM sec_normalization_diagnostics_v1
         WHERE reason LIKE '%cumulative%' OR reason IN ('ambiguous_fiscal_slots','duplicate_fiscal_dates','missing_fiscal_slots',
         'conflicting_same_filing_values','unclassified_original_filing') GROUP BY reason ORDER BY reason''')
    return {'by_metric':groups,'changed_value_slots':changed,'panel':dimensions,'normalization_diagnostics_all_local_dates':diagnostics}


def originals(db,cutoff,cik=None,*,receipt_cutoff=None,target=None):
    """No later comparatives or raw lines from a different accession can join."""
    condition='AND n.cik=?' if cik is not None else ''
    if target is not None:
        condition+=' AND n.fiscal_year=? AND n.fiscal_quarter=?'
    receipt='AND f.retrieved_at<=? AND r.retrieved_at<=?' if receipt_cutoff is not None else ''
    args=[cutoff]+([cik] if cik is not None else [])+(list(target) if target is not None else [])
    args+=([receipt_cutoff]*2 if receipt_cutoff is not None else [])
    return db.query(f'''WITH allowed AS (
        SELECT n.version_id,n.cik,n.metric,n.fiscal_year,n.fiscal_quarter,n.period_start,n.period_end,n.value,n.accession,
               n.input_concepts[1] concept,n.input_observation_ids[1] observation_id,n.unit,f.acceptance_at,
               greatest(f.acceptance_at,n.acceptance_proxy_at,coalesce(n.verified_available_at,f.acceptance_at)) available_at,
               f.document_url,f.payload_sha256 filing_receipt_sha256,f.retrieved_at
        FROM sec_normalized_v1 n JOIN filings f ON f.cik=n.cik AND f.accession=n.accession AND f.provider='sec'
        WHERE n.period_kind='quarter' AND n.vintage='current_period' AND n.method='reported_standalone'
             AND n.metric IN ('revenue','operating_income') AND n.unit='USD' AND n.accession=n.calendar_accession
             AND len(n.input_observation_ids)=1 AND f.period_end=n.period_end AND f.acceptance_at IS NOT NULL
             AND n.acceptance_proxy_at IS NOT NULL AND f.payload_sha256 IS NOT NULL
             AND ((f.form='10-K' AND n.fiscal_quarter=4) OR (f.form='10-Q' AND n.fiscal_quarter BETWEEN 1 AND 3))
             AND greatest(f.acceptance_at,n.acceptance_proxy_at,coalesce(n.verified_available_at,f.acceptance_at)) < ?
             AND n.period_start<=n.period_end AND date_diff('day',n.period_start,n.period_end) BETWEEN 69 AND 109 {condition})
        SELECT n.*,r.payload_sha256 raw_payload_sha256 FROM allowed n JOIN fundamental_facts r
               ON r.observation_id=n.observation_id AND r.cik=n.cik AND r.accession=n.accession AND r.provider='sec'
               AND r.taxonomy='us-gaap' AND r.concept=n.concept AND r.unit=n.unit AND r.period_start=n.period_start
               AND r.period_end=n.period_end AND try_cast(r.value_raw AS DECIMAL(38,9))=n.value
        JOIN filings f ON f.cik=n.cik AND f.accession=n.accession AND f.provider='sec'
        WHERE r.payload_sha256 IS NOT NULL {receipt}
        ORDER BY n.cik,n.fiscal_year,n.fiscal_quarter,n.metric,n.available_at,n.accession,n.version_id''',args)


def slot(row):
    return row['fiscal_year']*4+row['fiscal_quarter']-1


def fiscal_label(pos):
    return f'FY{pos//4} Q{pos%4+1}'


def same_quarter(a,b):
    ends=(a['period_end']-b['period_end']).days
    durations=abs(((a['period_end']-a['period_start'])-(b['period_end']-b['period_start'])).days)
    return a['concept']==b['concept'] and a['unit']==b['unit'] and 330<=ends<=400 and durations<=10


def contiguous(a,b):
    return 1<=(a['period_start']-b['period_end']).days<=7


def first_reports(rows):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r['metric'],slot(r)].append(r)
    result={}
    for key,group in grouped.items():
        at=min(r['available_at'] for r in group)
        early=[r for r in group if r['available_at']==at]
        if len({(r['value'],r['period_start'],r['period_end'],r['concept']) for r in early})==1:
            result[key]=early[0]
    return result


def origin_features(facts,pos,cutoff,p,latest_end=None):
    revenue={k:r for (m,k),r in facts.items() if m=='revenue' and r['available_at']<cutoff}
    floor=p['revenue_floor_usd']
    prior=revenue.get(pos-3)
    r=revenue.get(pos)
    if not r or (latest_end and (cutoff.date()-r['period_end']).days>latest_end):
        return None,'missing_or_stale_origin_revenue'
    if not prior or float(prior['value'])<floor or prior['concept']!=r['concept']:
        return None,'no_comparable_seasonal_denominator'
    if not ((r['period_end']-prior['period_end']).days in range(230,320)) or float(r['value'])<=0:
        return None,'incompatible_reporting_span_or_nonpositive_origin_revenue'
    used={r['version_id']:r,prior['version_id']:prior}

    def growth(i):
        a,b=revenue.get(i),revenue.get(i-4)
        if not (a and b and same_quarter(a,b) and float(b['value'])>=floor and float(a['value'])>=0):
            return None
        used.update({x['version_id']:x for x in (a,b)})
        return float(a['value']/b['value'])-1

    def margin(i):
        rr,op=revenue.get(i),facts.get(('operating_income',i))
        if not (rr and op and float(rr['value'])>=floor and op['available_at']<cutoff
                and (op['accession'],op['period_start'],op['period_end'])==(rr['accession'],rr['period_start'],rr['period_end'])):
            return None
        used.update({x['version_id']:x for x in (rr,op)})
        return float(op['value']/rr['value'])

    growths=[growth(i) for i in range(pos-3,pos+1)]
    trail=[x for x in growths if x is not None]
    if growths[-1] is None or len(trail)<p['minimum_yoy_history']:
        return None,'insufficient_asof_yoy_history'
    med=median(trail); cur_margin=margin(pos); previous=margin(pos-4); next_seasonal=margin(pos-3)
    import math
    features=[growths[-1],med,growths[-1]-med,math.log(float(r['value'])),cur_margin,
              cur_margin-previous if cur_margin is not None and previous is not None else None,
              *(float(pos%4+1==x) for x in (1,2,3))]
    return {'origin':r,'prior':prior,'features':features,'revenue_baselines':dict(zip(BASELINES,(0.,growths[-1],med),strict=True)),
            'margin_baselines':{'persistence':cur_margin} if cur_margin is not None else {},'seasonal_margin':next_seasonal,
            'used':list(used.values()),'target_slot':pos+1},None


def dataset(rows,cutoff,p,sectors):
    by=defaultdict(list)
    for r in rows:
        by[r['cik']].append(r)
    universe=Counter(); counts=Counter(); samples={'revenue':[],'margin':[]}
    for cik,group in by.items():
        facts=first_reports(group)
        positions=sorted(k for m,k in facts if m=='revenue')
        streak=longest=0; prev=None
        for t in positions:
            streak=streak+1 if prev==t-1 else 1
            longest=max(streak,longest);prev=t
        for length in (2,4,5,8,12):
            universe[f'issuers_consecutive_{length}']+=longest>=length
        for t in positions:
            source=facts['revenue',t]; target=facts.get(('revenue',t+1))
            issue_at=source['available_at']+DAY
            if target is None:
                counts['next_original_standalone_not_available']+=1;continue
            event_at=target['available_at']; matures=event_at+DAY
            if issue_at>=event_at or matures>=cutoff:
                counts['clock_or_holdout_exclusion']+=1;continue
            formed,reason=origin_features(facts,t,issue_at,p)
            if reason:
                counts[reason]+=1;continue
            prior=formed['prior']
            if not contiguous(target,source) or not same_quarter(target,prior) or target['concept']!=source['concept'] or target['value']<0:
                counts['incompatible_actual_same_concept_or_period']+=1;continue
            counts['revenue_included']+=1
            base=float(prior['value']); actual=float(target['value'])
            common={'cik':cik,'origin_slot':t,'target_slot':t+1,'target_period_end':target['period_end'],'issued_at':issue_at,
                    'published_proxy':event_at,'matures_at':matures,'features':formed['features'],
                    'known_yoy_scale':max(abs(formed['revenue_baselines']['persistence']),p['scaled_error_denominator_floor']),
                    'denominator':base,'sector':sectors.get(cik,'unknown'),
                    'size_bucket':'quarter_sales_under_100m' if float(source['value'])<1e8 else 'quarter_sales_100m_to_1b' if float(source['value'])<1e9 else 'quarter_sales_at_least_1b',
                    'stress':formed['revenue_baselines']['persistence']<=-.10 or (formed['features'][4] is not None and formed['features'][4]<0),
                    'inputs':[r['version_id'] for r in formed['used']], 'latest_predictor_proxy':max(r['available_at'] for r in formed['used']),
                    'target_accession':target['accession'],'target_input_id':target['observation_id']}
            samples['revenue'].append({**common,'value':actual/base-1,'actual_usd':actual,'baselines':formed['revenue_baselines']})
            op=facts.get(('operating_income',t+1))
            if op and actual>=p['revenue_floor_usd'] and formed['margin_baselines'] and (
                op['accession'],op['period_start'],op['period_end'])==(target['accession'],target['period_start'],target['period_end']):
                m=max(event_at,op['available_at']); end=m+DAY
                if end<cutoff and issue_at<m:
                    actual_margin=float(op['value'])/actual
                    samples['margin'].append({**common,'value':actual_margin,'matures_at':end,'published_proxy':m,
                                              'target_operating_input_id':op['observation_id'],'baselines':formed['margin_baselines'],
                                              'known_yoy_scale':max(abs(formed['features'][5] or 0.),p['scaled_error_denominator_floor'])})
                    counts['negative_or_zero_margin_targets_included']+=actual_margin<=0
    return samples,dict(counts),dict(universe)


def database_audit(settings,cutoff,p):
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as db:
        report=version_coverage(db,cutoff)
        rows=originals(db,cutoff)
        sectors={r['cik']:r['sector'] for r in db.query('''SELECT cik,min(sector) sector FROM securities_master
              WHERE cik IS NOT NULL AND sector IS NOT NULL AND security_type='common_stock'
              GROUP BY cik HAVING count(DISTINCT sector)=1''')}
        currency=db.query('''SELECT unit,count(*) fact_rows FROM fundamental_facts WHERE provider='sec' AND taxonomy='us-gaap'
            AND concept IN ('RevenueFromContractWithCustomerExcludingAssessedTax','Revenues','SalesRevenueNet','OperatingIncomeLoss')
            AND period_start IS NOT NULL AND period_end<CAST(? AS DATE) AND filed_date<CAST(? AS DATE)
            GROUP BY unit ORDER BY fact_rows DESC LIMIT 20''',[cutoff,cutoff])
    samples, exclusions,streaks=dataset(rows,cutoff,p,sectors)
    report.update(matched_original_rows=dict(Counter(r['metric'] for r in rows)),exclusions=exclusions,consecutive=streaks,
                  observed_raw_currency_units=currency,sector_basis='Contemporary security master grouping for descriptive reporting only',
                  models_data={k:{'examples':len(v),'issuers':len({r['cik'] for r in v}),'forecast_dates':len({r['issued_at'].date() for r in v}),
                                  'fiscal_slots':len({r['target_slot'] for r in v}),'by_forecast_year':dict(Counter(r['issued_at'].year for r in v)),
                                  'by_fiscal_quarter':dict(Counter(r['target_slot']%4+1 for r in v)),
                                  'by_sector':dict(Counter(r['sector'] for r in v))} for k,v in samples.items()})
    return samples,report
