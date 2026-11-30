"""One issuer's bounded, source-dated financial and economic state."""
from collections import defaultdict
from datetime import date
import re
from statistics import median

from alpha_engine.data.normalization import DURATION, TAGS
from .context import clock
from .economic_intelligence import at, event_sources, number
from .journal import digest
from .valuation import ratio

VERSION = 'phase28-business-state-v1'
QUARTERS = 12
FLOWS = ('revenue','operating_income','operating_cash_flow','capital_expenditures','free_cash_flow')
POINTS = ('cash','debt','shares_outstanding')
EXTRAS = {'GrossProfit':'gross_profit','InterestExpense':'interest_expense',
          'IncreaseDecreaseInOperatingCapital':'working_capital_reported_change'}
YTD = {TAGS[k][0]:k+'_filing_ytd' for k in ('operating_cash_flow','capital_expenditures')}
SCOPE = {'PaymentsToAcquireBusinessesNetOfCashAcquired':'acquisition_cash_tag',
         'BusinessAcquisitionCostOfAcquiredEntityPurchasePrice':'acquisition_price_tag',
         'IncomeLossFromDiscontinuedOperationsNetOfTax':'discontinued_operations_tag'}


def dated_balance_pair(finance,cutoff):
    lineage=finance.get('lineage',{})
    rows={m:lineage[m][0] for m in ('cash','debt') if len(lineage.get(m,[]))==1
          and at(lineage[m][0].get('available_at'),cutoff) and lineage[m][0].get('period_end')}
    dates={m:r['period_end'] for m,r in rows.items()}
    compatible=(len(rows)==2 and rows['cash'].get('accession') and rows['cash']['accession']==rows['debt'].get('accession')
                and dates['cash']==dates['debt'])
    return dates,bool(compatible)


def statement_inputs(db,cik,cutoff):
    """Use first current-period rows with fully retained input and calendar lineage."""
    normalized = db.query('''SELECT n.* FROM sec_normalized_v1 n WHERE cik=? AND fiscal_year BETWEEN ? AND ?
        AND period_end<=? AND period_kind='quarter' AND vintage='current_period' AND accession=calendar_accession
        AND coalesce(verified_available_at,acceptance_proxy_at)<=? AND metric IN (SELECT unnest(?::VARCHAR[]))
        ORDER BY fiscal_year DESC,fiscal_quarter DESC,version_id LIMIT 1025''',
        [cik,cutoff.year-4,cutoff.year+1,cutoff.date(),cutoff,list(FLOWS+POINTS)])
    if len(normalized)>1024:
        return {'rows':[], 'scope':[], 'status':'issuer_normalized_input_budget_exceeded'}
    accession_set={r['accession'] for r in normalized}
    ids=sorted({x for r in normalized for x in r['input_observation_ids']})
    deps=sorted(accession_set | {a for r in normalized for a in r['calendar_dependency_accessions']})
    if not ids:
        return {'rows':[], 'scope':[], 'status':'no_current_period_quarter_inputs'}
    filings = {r['accession']:r for r in db.query('''SELECT accession,document_url,payload_sha256,form,period_end,
          acceptance_at,availability_at,retrieved_at FROM filings WHERE provider='sec' AND cik=? AND retrieved_at<=?
          AND acceptance_at<=? AND accession IN (SELECT unnest(?::VARCHAR[]))''',[cik,cutoff,cutoff,deps])}
    raw=db.query('''SELECT observation_id,accession,concept,unit,period_start,period_end,value_raw,payload_sha256,retrieved_at,
           availability_at,source_url FROM fundamental_facts WHERE provider='sec' AND taxonomy='us-gaap' AND cik=?
           AND retrieved_at<=? AND payload_sha256 IS NOT NULL AND (observation_id IN (SELECT unnest(?::VARCHAR[])) OR
           (accession IN (SELECT unnest(?::VARCHAR[])) AND concept IN (SELECT unnest(?::VARCHAR[])) AND unit='USD')) LIMIT 8193''',
           [cik,cutoff,ids,sorted(accession_set),list(EXTRAS)+list(SCOPE)+list(YTD)])
    if len(raw)>8192:
        return {'rows':[], 'scope':[], 'status':'issuer_raw_lineage_budget_exceeded'}
    by_id={r['observation_id']:r for r in raw}; accession_raw=defaultdict(list)
    for item in raw:
        if item['concept'] in EXTRAS or item['concept'] in SCOPE or item['concept'] in YTD:
            accession_raw[item['accession']].append(item)

    rows=[]; scope=[]; checked=set()
    for r in sorted(normalized,key=lambda p:(p['metric']!='revenue',p['metric'] in POINTS)):
        acc=r['accession']; f=filings.get(acc)
        deps=[filings.get(a) for a in r['calendar_dependency_accessions']]
        inputs=[by_id.get(i) for i in r['input_observation_ids']]
        unit='shares' if r['metric']=='shares_outstanding' else 'USD'
        if (not f or not f['payload_sha256'] or f['form']!=('10-K' if r['fiscal_quarter']==4 else '10-Q') or f['period_end']!=r['period_end']
                or not r['input_concepts'] or r['unit']!=unit or not inputs or any(d is None or not d['payload_sha256'] for d in deps)
                or any(i is None or i['accession']!=acc or i['unit']!=unit for i in inputs)):
            continue
        clocks=[r['verified_available_at'] or r['acceptance_proxy_at'],f['acceptance_at']]
        clocks.extend(x[k] for x in [f,*deps,*inputs] for k in ('availability_at','retrieved_at') if x[k] is not None)
        clocks.extend(x['acceptance_at'] for x in deps)
        known=max(clocks)
        if known>cutoff:
            continue
        record={'metric':r['metric'],'slot':4*r['fiscal_year']+r['fiscal_quarter']-1,
                'value':number(r['value']),'unit':unit,'start':r['period_start'],'end':r['period_end'],
                'concepts':sorted(set(r['input_concepts'])),'accession':acc,'known_at':known,
                'version_id':r['version_id'],'origin':'normalized_current_period','method':r['method'],
                'url':f['document_url'],'filing_sha256':f['payload_sha256'],
                'calendar_sources':[{'accession':d['accession'],'digest':d['payload_sha256']} for d in deps],
                'inputs':{i['observation_id']:i['payload_sha256'] for i in inputs},
                'clock_basis':'verified_or_SEC_acceptance_plus_all_local_receipts'}
        if record['value'] is not None:
            rows.append(record)
        if acc in checked:
            continue
        checked.add(acc)
        choices=defaultdict(list)
        for extra in accession_raw[acc]:
            val=number(extra['value_raw']); tag=extra['concept']
            extra_at=max(known,extra['retrieved_at'],extra['availability_at'] or known)
            if val is None or extra_at>cutoff or extra['period_end']!=r['period_end']:
                continue
            proof={'version_id':extra['observation_id'],'inputs':{extra['observation_id']:extra['payload_sha256']},
                   'concepts':[tag],'known_at':extra_at}
            if tag in SCOPE and val!=0:
                scope.append({'slot':record['slot'],'kind':SCOPE[tag],'accession':acc,'url':f['document_url'],
                              'end':record['end'],'unit':'USD','reported_value':val,'input_start':extra['period_start'],**proof})
            elif tag in EXTRAS and extra['period_start']==r['period_start'] and r['period_start'] is not None:
                choices[tag].append({**record,'metric':EXTRAS[tag],'value':val,'origin':'exact_quarter_raw_us_gaap',
                                     'method':'reported_exact_start_end',**proof})
            elif tag in YTD and extra['period_start'] and r['fiscal_quarter'] in (2,3,4):
                lo,hi=DURATION[r['fiscal_quarter']]
                if lo<=(extra['period_end']-extra['period_start']).days+1<=hi:
                    choices[tag].append({**record,'metric':YTD[tag],'value':val,'start':extra['period_start'],
                                         'origin':'reported_fiscal_ytd_raw_us_gaap','method':'reported_cumulative_no_interpolation',**proof})
        for items in choices.values():
            if len({(i['start'],i['value']) for i in items})==1:
                rows.append(min(items,key=lambda z:(z['known_at'],z['version_id'])))
    return {'rows':rows,'scope':scope,'status':'source_screened'}


def compatible(a,b,*,annual=False):
    if not a or not b or (a['unit'],a['concepts'])!=(b['unit'],b['concepts']):
        return False
    if annual:
        return (a['slot']-b['slot']==4 and a['start'] and b['start'] and 330<=(a['end']-b['end']).days<=400
                and abs((a['end']-a['start']).days-(b['end']-b['start']).days)<=10)
    return (a['slot']-b['slot']==1 and a['start'] and b['start'] and 1<=(a['start']-b['end']).days<=7
            and abs((a['end']-a['start']).days-(b['end']-b['start']).days)<=10)


def pair(a,b):
    return a and b and (a['accession'],a['start'],a['end'],a['unit'])==(b['accession'],b['start'],b['end'],b['unit'])


def grid(statement,cutoff):
    grouped=defaultdict(list)
    for raw in statement['rows']:
        if not at(raw.get('known_at'),cutoff):
            continue
        r={**raw,'start':date.fromisoformat(str(raw['start'])) if raw['start'] else None,
           'end':date.fromisoformat(str(raw['end']))}
        if r['end']<=cutoff.date() and (r['metric'] in POINTS or r['metric'] in YTD.values()
                or r['start'] and 69<=(r['end']-r['start']).days<=109):
            grouped[r['slot'],r['metric']].append(r)
    selected={}; conflicts=[]
    for key,items in grouped.items():
        versions={(r['accession'],r['start'],r['end'],tuple(r['concepts']),r['value']) for r in items}
        if len(versions)==1:
            selected[key]=min(items,key=lambda r:(clock(r['known_at']),r['version_id']))
        else:
            conflicts.append(f'{key[0]}:{key[1]}')
    return selected,sorted(conflicts)


def label(slot):
    return f'FY{slot//4} Q{slot%4+1}'


def statement_state(statement,cutoff,cik):
    facts,conflicts=grid(statement,cutoff)
    latest=max((s for s,_ in facts),default=None)
    blank={'status':statement['status'],'latest_period':None,'features':{},'missing_features':['comparable_statement'],
           'scope_warnings':[],'source_receipts':{},'revenue_history':[],'previous_fiscal_state_id':None,
           'accounting_conflicts':conflicts}
    if latest is None:
        return blank
    low=latest-QUARTERS+1
    facts={key:r for key,r in facts.items() if low<=key[0]<=latest}
    latest_ends={r['end'] for (s,_),r in facts.items() if s==latest}
    if len(latest_ends)!=1:
        return {**blank,'status':'ambiguous_latest_fiscal_endpoint','conflicting_period_ends':sorted(map(str,latest_ends))}
    end=next(iter(latest_ends))
    scope=sorted((r for r in statement['scope'] if low<=r['slot']<=latest and at(r['known_at'],cutoff)),
                 key=lambda r:(r['slot'],r['kind'],r['version_id']))
    flags={r['slot'] for r in scope}
    evidence={}; features={}; history=[]

    def get(m,s=latest):
        return facts.get((s,m))

    def put(key,value,inputs=(),qualification='reported'):
        if value is None:
            features[key]=None
            return
        rows={r['version_id']:r for r in inputs}
        evidence.update(rows)
        known=max((clock(r['known_at']) for r in rows.values()),default=cutoff)
        features[key]={'value':value,'known_at':known.isoformat(),'sources':sorted(rows),'qualification':qualification}

    def growth(m,s,lag):
        a,b=get(m,s),get(m,s-lag)
        if compatible(a,b,annual=lag==4) and a['value']>=0 and b['value']>0:
            return a['value']/b['value']-1,(a,b)
        return None,()

    def same_report_ratio(m,n,s):
        a,b=get(m,s),get(n,s)
        return (ratio(a['value'],b['value']),(a,b)) if pair(a,b) else (None,())

    def qualification(first,last):
        return 'reported_comparability_scope_warning' if flags.intersection(range(first,last+1)) else 'reported_scope_unconfirmed'

    for metric in (*FLOWS,*POINTS,*EXTRAS.values()):
        now=get(metric)
        if metric in POINTS and now and now['end']!=end:
            now=None
        put(metric,now['value'] if now else None,[now] if now else [])
    previous_slots=[r for (s,_),r in facts.items() if s==latest-1]
    prev_id=digest([VERSION,'fiscal',cik,latest-1,sorted(r['version_id'] for r in previous_slots)]) if previous_slots else None
    for key,num,denom in [('gross_margin','gross_profit','revenue'),('operating_margin','operating_income','revenue'),
                          ('cash_conversion','operating_cash_flow','operating_income'),('interest_to_operating_income','interest_expense','operating_income')]:
        value,inputs=same_report_ratio(num,denom,latest); before,old=same_report_ratio(num,denom,latest-1)
        put(key,value,inputs)
        comparable=value is not None and before is not None and all(compatible(a,b) for a,b in zip(inputs,old,strict=True))
        put(key+'_change_qoq',value-before if comparable else None,inputs+old,qualification(latest-1,latest))
    cash,debt=get('cash'),get('debt')
    net=cash and debt and cash['end']==debt['end']==end and cash['accession']==debt['accession']
    put('net_debt',debt['value']-cash['value'] if net else None,(cash,debt) if net else ())
    share, prior_share=get('shares_outstanding'),get('shares_outstanding',latest-4)
    share_ok=(share and prior_share and share['concepts']==prior_share['concepts']==['CommonStockSharesOutstanding']
              and share['end']==end and 350<=(share['end']-prior_share['end']).days<=380
              and share['value']>0 and prior_share['value']>0)
    put('reported_common_shares_yoy',share['value']/prior_share['value']-1 if share_ok else None,
        (share,prior_share) if share_ok else (), 'issuer_tag_share_change_class_dilution_unverified')
    for m in ('revenue','operating_income','operating_cash_flow','free_cash_flow'):
        now,before=get(m),get(m,latest-1)
        ok=compatible(now,before)
        put(f'{m}_change_qoq',now['value']-before['value'] if ok else None,(now,before) if ok else (),qualification(latest-1,latest))
        g,src=growth(m,latest,4)
        put(f'{m}_growth_yoy',g,src,qualification(latest-4,latest))
        prior_annual=get(m,latest-4)
        if compatible(now,prior_annual,annual=True):
            put(f'{m}_change_yoy',now['value']-prior_annual['value'],(now,prior_annual),qualification(latest-4,latest))
        else:
            put(f'{m}_change_yoy',None)
    for key in YTD.values():
        now=get(key)
        put(key,now['value'] if now else None,[now] if now else [],'reported_fiscal_ytd')
        g,src=growth(key,latest,4)
        put(key+'_growth_yoy',g,src,qualification(latest-4,latest)+'_fiscal_ytd')
        earlier=get(key,latest-4)
        comparison=compatible(now,earlier,annual=True)
        put(key+'_change_yoy',now['value']-earlier['value'] if comparison else None,
            (now,earlier) if comparison else (),qualification(latest-4,latest)+'_fiscal_ytd')
    ocf,capex=(get(YTD[TAGS[key][0]]) for key in ('operating_cash_flow','capital_expenditures'))
    aligned=pair(ocf,capex) and capex['value']>=0
    put('free_cash_flow_filing_ytd',ocf['value']-capex['value'] if aligned else None,
        (ocf,capex) if aligned else (), 'reported_fiscal_ytd_ocf_less_ppe_payments')
    rev,rev_src=growth('revenue',latest,4); prior,prior_src=growth('revenue',latest-1,4)
    op,op_src=growth('operating_income',latest,4)
    adjacent = rev_src and prior_src and all(compatible(a,b) for a,b in zip(rev_src,prior_src,strict=True))
    put('revenue_growth_acceleration_pp',100*(rev-prior) if adjacent else None,
        rev_src+prior_src,qualification(latest-5,latest))
    put('reported_operating_leverage',op/rev if op is not None and rev is not None and abs(rev)>=.01
        and pair(rev_src[0],op_src[0]) and pair(rev_src[1],op_src[1]) else None,
        rev_src+op_src,qualification(latest-4,latest))
    tail=[]
    for s in range(latest,low+3,-1):
        value,inputs=growth('revenue',s,4)
        q=qualification(s-4,s)
        history.append({'period':label(s),'fiscal_slot':s,'growth_yoy':value,'qualification':q,
                        'source_ids':[r['version_id'] for r in inputs]})
        evidence.update({r['version_id']:r for r in inputs})
        if (value is not None and q=='reported_scope_unconfirmed' and len(tail)==latest-s
                and (not tail or all(compatible(a,b) for a,b in zip(tail[-1][2],inputs,strict=True)))):
            tail.append((s,value,inputs))
    if len(tail)>=4:
        values=[v for _,v,_ in tail]; sources=[r for _,_,src in tail for r in src]
        slope=median((a-b)/(i-j) for k,(i,a,_) in enumerate(tail) for j,b,_ in tail[k+1:])
        put('revenue_growth_trend_pp_per_quarter',100*slope,sources,'contiguous_reported_yoy_no_observed_scope_flags')
        put('revenue_growth_mad_pp',100*median(abs(v-median(values)) for v in values),sources,'contiguous_reported_yoy_no_observed_scope_flags')
        put('positive_revenue_growth_share',sum(v>0 for v in values)/len(values),sources,'contiguous_reported_yoy_no_observed_scope_flags')
        put('revenue_growth_improvement_share',sum(a>b for a,b in zip(values[:-1],values[1:],strict=True))/(len(values)-1),
            sources,'contiguous_reported_yoy_no_observed_scope_flags')
    else:
        for key in ('revenue_growth_trend_pp_per_quarter','revenue_growth_mad_pp','positive_revenue_growth_share','revenue_growth_improvement_share'):
            put(key,None)
    return {'status':statement['status'],'latest_period':label(latest),'latest_period_end':str(end),
            'latest_fiscal_slot':latest,'features':features,'missing_features':sorted(k for k,v in features.items() if v is None),
            'scope_warnings':scope,'source_receipts':evidence,'revenue_history':history,'consecutive_growth_points':len(tail),
            'previous_fiscal_state_id':prev_id,'accounting_conflicts':conflicts}


def latest_prior(registrations,cik,event_id,cutoff,entry_clock):
    """Use an immutable preceding state when one had already been registered."""
    eligible=[]
    for row in registrations:
        if row.get('cik')!=cik or row.get('event_id')==event_id or row.get('retrospective_forecast'):
            continue
        issued=at(row.get('registered_at'),cutoff)
        original=at(row.get('first_local_observation'),cutoff)
        existing=row.get('arm_views',{}).get('business',{}).get('trajectory')
        if issued and original and original<entry_clock and existing and validate_state(existing,cutoff):
            eligible.append((issued,existing['state_id'],row))
    return max(eligible,key=lambda item:item[:2])[2] if eligible else None


def episode_inputs(event,economics,cutoff,previous=None):
    """Link directly corroborated comparisons. A related sequence is not a causal chain."""
    cik=event['cik']; current=event['accession']; groups=economics['families']; edges=[]
    for g in groups.get('guidance',[]):
        basis=[g[k] for k in ('metric','fiscal_period','accounting_basis','currency','scope')]
        other={s['accession'] for s in g['sources'] if s['accession']!=current}
        if len(other)==1 and g['prior_comparison_basis']=='original_earlier_issuer_release_same_period':
            prior=next(iter(other))
            edges.append({'episode_id':digest([VERSION,cik,'management_guidance',basis]),'kind':'same_guidance_metric_and_window',
                          'current_accession':current,'related_accession':prior,'sources':g['sources']})
    for q in (groups.get('operations') or {}).get('balances',[]):
        other={s['accession'] for s in q['sources'] if s['accession']!=current}
        if len(other)==1:
            edges.append({'episode_id':digest([VERSION,cik,'operating_series',q['metric'],q['currency'],q['basis']]),
                          'kind':'reported_balance_series_comparator','current_accession':current,
                          'related_accession':next(iter(other)),'metric':q['metric'],'sources':q['sources']})
    contract=groups.get('contract') or {}
    if contract.get('novelty')=='prior_terms_cited_with_current_executed_agreement':
        sources=event_sources(event,cutoff)
        for r in sources.values():
            if r['accession']!=current:
                continue
            match=re.search(r'\b(?:entry|entering) into the Term Sheet by and between the Company and '
                            r'([A-Z][A-Za-z0-9 .,&-]{2,65}?) in ([A-Z][a-z]+ 20\d\d) as previously disclosed\b',r['text'])
            if match:
                key=[match[1].strip().casefold(),match[2].casefold()]
                edges.append({'episode_id':digest([VERSION,cik,'executed_agreement_following_term_sheet',key]),
                              'kind':'issuer_named_term_sheet_precursor','current_accession':current,'related_accession':None,
                              'reported_counterparty':match[1],'reported_precursor_month':match[2],
                              'sources':[{k:v for k,v in r.items() if k!='text'}]})
                break
    if previous and previous.get('source_accession')!=current:
        prior=previous['source_accession']
        old_contract=next((f for f in previous['economic_state'] if f['facet']=='contract'
                           and any(s['accession']==prior for s in f['sources'])),None)
        if old_contract:
            ref_pattern=re.compile(r'\b(?:agreement|contract)\b[^.;]{0,100}\b(?:described|disclosed|reported)\b'
                                   r'[^.;]{0,100}\b(?:accession\s+(?:number\s+)?)?'+re.escape(prior)+r'\b',re.I)
            for ref in event_sources(event,cutoff).values():
                if ref['accession']==current and ref_pattern.search(ref['text']):
                    old_id=next((x['episode_id'] for x in previous['episode_links']
                                 if x['kind'] in ('issuer_named_term_sheet_precursor','explicit_original_agreement_reference')),None)
                    edges.append({'episode_id':old_id or digest([VERSION,cik,'original_contract',prior]),
                          'kind':'explicit_original_agreement_reference','current_accession':current,
                          'related_accession':prior,'sources':[*old_contract['sources'],{k:v for k,v in ref.items() if k!='text'}]})
                    break
    return sorted(edges,key=lambda edge:edge['episode_id'])


def event_facets(event,economics,previous):
    groups=economics['families']; out=[]

    def item(kind,basis,disclosed,sources):
        if sources:
            key=digest([kind,basis,disclosed])
            out.append({'facet':kind,'basis':basis,'current':disclosed,'sources':sources,'fingerprint':key})

    for g in groups.get('guidance',[])[:5]:
        item('management_guidance',[g[k] for k in ('metric','fiscal_period','accounting_basis','currency','scope')],g['new_midpoint'],g['sources'])
    ops=groups.get('operations') or {}
    for r in ops.get('balances',[])[:4]:
        item('reported_operating_balance',[r[k] for k in ('metric','current_period_end','currency','basis')],r['reported_current'],r['sources'])
    if s:=ops.get('recognition_schedule'):
        period=next((r['current_period_end'] for r in ops['balances'] if r['metric']=='remaining_performance_obligations'),None)
        item('expected_rpo_recognition',[period or event['accession'],s['months']],s['reported_expected_fraction'],s['sources'])
    if c:=groups.get('contract'):
        selected=[r for r in c['reported_amounts'] if r['kind']=='guaranteed_minimum' and r['explicit_minimum_text_without_conditions']]
        fingerprint=event.get('economic_fingerprint') or event['accession']
        item('contract',[fingerprint,c['issuer_direction']],{'years':c['initial_term_years'],
                'quoted_guaranteed_minimum':selected[0]['amount'] if len(selected)==1 else None,
                'currency':selected[0]['currency'] if len(selected)==1 else None},c['sources'])
    if o:=economics.get('reported_organic_comparison'):
        item('issuer_organic_growth',[event['accession'],o['period_basis']],{
            'organic':o['as_disclosed_organic_growth'],'reported':o['as_disclosed_reported_growth']},o['sources'])
    for p in groups.get('insiders',[])[:5]:
        if p['purchase_value_usd'] is not None:
            item('verified_direct_purchase',[p['owner_cik'],str(p['trade_date']),p.get('transaction_key') or event['accession']],
                 p['purchase_value_usd'],p['sources'])
    seen=previous.get('seen_evidence',[]) if previous else []
    catalog={entry['fingerprint']:entry for entry in seen}
    for f in out:
        original=catalog.get(f['fingerprint'])
        f['first_event_id']=original['first_event_id'] if original else event['event_id']
        f['disposition']='repeated_economic_evidence' if original else 'newly_recorded_economic_evidence'
        catalog.setdefault(f['fingerprint'],{'fingerprint':f['fingerprint'],'first_event_id':f['first_event_id']})
    return out,list(catalog.values())[-48:]


def state_evidence(financial,economics,facets):
    statements=[]; fields=financial['features']

    def get(name):
        return fields.get(name) or {}

    def signal(kind, text, names):
        ids=sorted({s for n in names for s in get(n).get('sources',[])})
        statements.append({'kind':kind,'detail':text,'financial_source_ids':ids})

    r=get('revenue_growth_yoy'); op=get('operating_income_change_yoy'); cash=get('operating_cash_flow_change_yoy')
    if r.get('value',0)>0:
        if op.get('value',0)>0:
            signal('supports','Reported revenue and operating income grew in compatible year-over-year comparisons.',
                   ('revenue_growth_yoy','operating_income_change_yoy'))
        for metric,entry in [('operating income',op),('operating cash flow',cash)]:
            if entry.get('value',0)<0:
                signal('contradicts',f'Reported revenue rose while {metric} fell year over year.',
                       ('revenue_growth_yoy','operating_income_change_yoy' if entry is op else 'operating_cash_flow_change_yoy'))
        if get('cash_conversion_change_qoq').get('value',0)<0:
            signal('contradicts','Reported revenue grew year over year while quarter-over-quarter cash conversion weakened.',
                   ('revenue_growth_yoy','cash_conversion_change_qoq'))
        if get('operating_cash_flow_filing_ytd_change_yoy').get('value',0)<0:
            signal('contradicts','Reported quarterly revenue rose while the separately reported fiscal YTD operating cash flow fell versus its prior YTD period.',
                   ('revenue_growth_yoy','operating_cash_flow_filing_ytd_change_yoy'))
    for event in economics.get('financial_context',{}).get('contradictions',[]):
        statements.append({'kind':'contradicts','detail':event,'source_context':'earlier Phase 27 accounting comparison'})
    if financial['scope_warnings']:
        statements.append({'kind':'changes_assumptions','detail':'Reported acquisition or discontinued-operations tags limit organic comparability.',
                           'scope_source_ids':list(dict.fromkeys(w['version_id'] for w in financial['scope_warnings']))})
    statements.extend({'kind':'changes_assumptions','detail':'Management guidance disclosure changed the current stated inputs.',
                       'sources':f['sources']} for f in facets if f['facet']=='management_guidance' and f['disposition']=='newly_recorded_economic_evidence')
    if not financial['latest_period'] or financial['missing_features'] or economics.get('missing'):
        statements.append({'kind':'unresolved','detail':'At least one compatible statement metric or business comparison is unavailable.'})
    return statements


def freeze_state(statement,event,economics,cutoff,prior=None):
    financial=statement_state(statement,cutoff,event['cik'])
    older=(prior or {}).get('arm_views',{}).get('business',{}).get('trajectory')
    facets,seen=event_facets(event,economics,older)
    links=episode_inputs(event,economics,cutoff,older)
    basis='prior_prospective_state' if older else 'previous_fiscal_input_signature' if financial['previous_fiscal_state_id'] else 'no_admitted_predecessor'
    predecessor=older['state_id'] if older else financial['previous_fiscal_state_id']
    if older and financial.get('latest_fiscal_slot') is not None:
        former=older['statement'].get('latest_fiscal_slot')
        if former is not None and former > financial['latest_fiscal_slot']:
            financial['status']='admitted_financial_inputs_are_older_than_the_previous_state'
    items={}
    for f in [*(older or {}).get('economic_state',[]),*facets]:
        # Keep a bounded current ledger of observations. Same guidance/operating window supersedes its previous version.
        key=digest([f['facet'],f['basis']])
        if key not in items or f['disposition']!='repeated_economic_evidence':
            items[key]=f
    retained=list(items.values())[-20:]
    state_id=digest([VERSION,event['cik'],predecessor,
         sorted(financial['source_receipts']),[(f['fingerprint'],f['first_event_id']) for f in retained],
         [e['episode_id'] for e in links], sorted(financial['accounting_conflicts']),
         [w['version_id'] for w in financial['scope_warnings']]])
    state={'version':VERSION,'known_at':cutoff.isoformat(),'cik':event['cik'],'event_id':event['event_id'],
           'source_accession':event['accession'],'state_id':state_id,'previous_state_id':predecessor,'predecessor_basis':basis,
           'statement':financial,'economic_state':retained,'current_developments':facets,'seen_evidence':seen,'episode_links':links,
           'assessment':state_evidence(financial,economics,facets)}
    validate_state(state,cutoff)
    return state


def validate_state(state,cutoff):
    if state.get('version')!=VERSION or not at(state.get('known_at'),cutoff):
        return False
    def validate(item):
        if isinstance(item,dict):
            for k,v in item.items():
                if k in ('known_at','available_at','assumed_inputs_available_at') and not at(v,cutoff):
                    raise ValueError('Trajectory evidence postdates the decision cutoff')
                validate(v)
        elif isinstance(item,list):
            for x in item:
                validate(x)
    validate(state)
    return True


def fiscal_period_key(value):
    match=re.fullmatch(r'FY([0-9]{4})(?: ?Q([1-4]))?',value) if isinstance(value,str) else None
    return match.groups() if match else None


def forecast_checkpoint(economics,forecast,cutoff):
    """Attach a measurable issuer range only when its basis matches the frozen quarterly forecast."""
    target=forecast['target_period']
    period=fiscal_period_key(target)
    if not period:
        return None
    candidates=[]
    for row in economics.get('checkpoints',[]):
        reported=row['target_fiscal_period']
        if fiscal_period_key(reported)!=period or (row['metric'],row['currency'],row['basis'],row['scope']) != (
                'revenue','USD','reported','issuer_consolidated'):
            continue
        bounds=row.get('quoted_issuer_range',[])
        if (len(bounds)==2 and all(number(v) is not None for v in bounds) and 0<=float(bounds[0])<=float(bounds[1])
                and row['sources'] and all(at(s.get('available_at'),cutoff) for s in row['sources'])):
            candidates.append({**row,'target_fiscal_period':target,'reported_fiscal_period':reported,
                               'normalized_concept_for_resolution':forecast['denominator_concept']})
    if len({tuple(r['quoted_issuer_range']) for r in candidates})==1:
        return candidates[0]


def resolve_checkpoint(forecast,actual,revenue):
    c=forecast.get('economic_checkpoint')
    if not c:
        return None
    recorded=clock(forecast['recorded_at']); publication=clock(actual.get('published_proxy'))
    compatible=(publication and recorded<publication and revenue is not None and actual['status']=='observed_original'
             and (actual.get('target_period'),actual.get('original_unit'),actual.get('original_concept'))==(
             c['target_fiscal_period'],c['currency'],c['normalized_concept_for_resolution']))
    lo,hi=c['quoted_issuer_range']
    return {'frozen_checkpoint':c,'actual_source':actual.get('source'),
            'result':('within_range' if lo<=revenue<=hi else 'below_range' if revenue<lo else 'above_range')
                if compatible else 'unresolved_original_scope_or_clock',
            'original_revenue_usd':revenue if compatible else None}


def valuation_transition(state,current,prior=None,*,security_id=None):
    old=(prior or {}).get('arm_views',{}).get('quantitative',{})
    old_val=old.get('valuation',{}); new_val=current.get('valuation',{})
    scenario,previous=new_val.get('cash_scenarios'),old_val.get('cash_scenarios')
    inputs={}
    if scenario and previous and scenario['fiscal_period']==previous['fiscal_period']:
        a,b=scenario['cases'][1]['inputs'],previous['cases'][1]['inputs']
        inputs={k:{'prior_assumption':b[k],'current_assumption':v} for k,v in a.items() if k in b and v!=b[k]}
    price,former=(number(r.get('market',{}).get('latest_close')) for r in (current,old))
    dated=bool(price and former and prior and (prior.get('identity') or {}).get('security_id')==security_id
               and security_id and current['market'].get('latest_session') and old['market'].get('latest_session')
               and current['market'].get('price_vendor') and current['market']['price_vendor']==old['market'].get('price_vendor'))
    return {'sources_of_change':{'verified_state_id':state['state_id'],'prior_state_id':state['previous_state_id'],
            'reported_state_evidence':[r for r in state['assessment'] if r['kind'] in ('contradicts','changes_assumptions')],
            'reference_cash_assumption_changes':inputs,'compatible_prior_cash_case':bool(scenario and previous and scenario['fiscal_period']==previous['fiscal_period']),
            'dated_vendor_price_context':{'previous':former,'current':price,'basis':'vendor marks on separately frozen dates'} if dated else None},
            'valuation_basis':'reported state, explicit assumptions and dated market prices retain separate attribution'}


def compact_lines(state):
    if not state:
        return []
    statement=state['statement']; period=statement['latest_period']
    lines=[f'Latest admitted original quarter {period} ended {statement["latest_period_end"]}.'] if period else ['A comparable original quarterly financial state is unavailable.']
    names={'revenue_growth_yoy':('Reported revenue YoY','%'),'revenue_growth_acceleration_pp':('Revenue growth acceleration',' pp'),
           'operating_margin':('Operating margin','%'),'operating_margin_change_qoq':('Operating margin change QoQ','%'),
           'cash_conversion':('Operating cash flow / operating income','%'),'net_debt':('Net debt',' USD'),
           'operating_cash_flow_filing_ytd_growth_yoy':('Fiscal YTD operating cash flow YoY','%'),
           'revenue_growth_trend_pp_per_quarter':('Median-pair revenue-growth slope',' pp per quarter')}
    receipts=statement['source_receipts']
    if not statement['features'].get('revenue_growth_yoy'):
        prior=next((r for r in statement['revenue_history'] if r['growth_yoy'] is not None),None)
        if prior:
            lines.append(f"Latest comparable standalone revenue growth was {prior['growth_yoy']:.2%} in {prior['period']}. "
                         'The current fiscal period has no comparable revenue growth observation.')
    for key,(name,unit) in names.items():
        record=statement['features'].get(key)
        if not record:
            continue
        value=record['value']
        amount=f'{value:.2%}' if unit=='%' else f'{value:,.2f}{unit}'
        urls=list(dict.fromkeys(receipts[k]['url'] for k in record['sources'] if receipts[k].get('url')))
        balance=' Acquisition or discontinued-operations evidence qualifies this comparison.' if 'scope_warning' in record['qualification'] else ''
        lines.append(f'{name} {amount}.{balance} '+ ' '.join(f'[Source {j}]({url})' for j,url in enumerate(urls[:2],1)))
    for link in state['episode_links'][:4]:
        label_=link.get('related_accession') or f"{link.get('reported_counterparty')} term sheet from {link.get('reported_precursor_month')}"
        metric=f" for {link['metric'].replace('_',' ')}" if link.get('metric') else ''
        lines.append(f"Economic linkage · {link['kind'].replace('_',' ')}{metric}. {label_}.")
    for entry in state['assessment'][:5]:
        lines.append(f"{entry['kind'].replace('_',' ').capitalize()} · {entry['detail']}")
    return lines
