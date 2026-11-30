"""Bounded local reconciliation of original SEC evidence for discovered issuers."""
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import re
from urllib.parse import urlsplit

from alpha_engine.data.normalization import DURATION, TAGS
from alpha_engine.insider.text_compare import FilingParser

from .business_state import SCOPE, compatible, fiscal_period_key, freeze_state, grid, label
from .context import clock
from .economic_intelligence import ANNUAL_SALES, accession, at, event_sources, exact_day, number
from .journal import digest

VERSION = 'phase29-evidence-v1'
REVENUE = (*TAGS['revenue'],'RevenueFromContractWithCustomerIncludingAssessedTax')
METRICS = {**dict.fromkeys(REVENUE,'revenue'),
           TAGS['operating_income'][0]:'operating_income', TAGS['operating_cash_flow'][0]:'operating_cash_flow',
           TAGS['capital_expenditures'][0]:'capital_expenditures', 'GrossProfit':'gross_profit'}
CUMULATIVE = frozenset(('operating_cash_flow','capital_expenditures'))
SANMINA_TABLE = re.compile(r'^Condensed Consolidated Statements of Income \(in thousands, except per share amounts\) '
   r'\(GAAP\) \(Unaudited\) Three Months Ended Twelve Months Ended '
   r'(\w+ \d+, \d{4}) (\w+ \d+, \d{4}) (\w+ \d+, \d{4}) (\w+ \d+, \d{4}) Net sales '
   r'\$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+)',re.I)
DYCOM_OCF = re.compile(r'CASH FLOW SUMMARY Q([23]) (20\d\d) Q([23]) (20\d\d) \$ MILLIONS Operating cash flows '
                       r'\$ ([\d.]+) \$ ([\d.]+)',re.I)
FACILITY = re.compile(r'At (\w+ \d+, \d{4}), we had \$[\d.]+ million in outstanding letters of credit and '
  r'no outstanding borrowings under our revolving credit facility\. On (\w+ \d+, \d{4}), in connection with our acquisition of '
  r'([\w .-]+), we borrowed \$([\d.]+) million under our credit facility[^.]*\. Through (\w+ \d+, \d{4}), '
  r'we have repaid \$([\d.]+) million of the borrowings',re.I)


def local_periods(db,cik,cutoff):
    records=db.query('''SELECT 4*c.fiscal_year+c.fiscal_quarter-1 AS slot,c.period_end AS day,c.calendar_accession AS accession,
           f.acceptance_at,f.retrieved_at,f.availability_at,f.document_url,f.payload_sha256,f.form,
           EXISTS (SELECT 1 FROM filings a WHERE a.cik=c.cik AND a.period_end=c.period_end AND a.provider='sec'
             AND a.form IN ('10-K/A','10-Q/A') AND a.acceptance_at<=? AND a.retrieved_at<=?) AS known_amendment
         FROM sec_fiscal_calendar_v1 c LEFT JOIN filings f ON c.cik=f.cik AND c.calendar_accession=f.accession
           AND f.provider='sec' AND c.period_end=f.period_end AND f.acceptance_at<=? AND f.retrieved_at<=?
         WHERE c.cik=? AND c.period_end<=? AND c.fiscal_year BETWEEN ? AND ? ORDER BY slot DESC LIMIT 17''',
         [cutoff,cutoff,cutoff,cutoff,cik,cutoff.date(),cutoff.year-4,cutoff.year+1])
    for rec in records:
        available=[rec[k] for k in ('acceptance_at','retrieved_at','availability_at') if rec[k] is not None]
        rec['known_at']=(max(available) if at(rec['acceptance_at'],cutoff) and at(rec['retrieved_at'],cutoff)
            and rec['payload_sha256'] and max(available)<=cutoff and rec['form']==('10-K' if rec['slot']%4==3 else '10-Q') else None)
    return {r['slot']:r for r in records}


def local_facts(db,cik,periods,cutoff):
    keys=sorted({r['accession'] for r in periods.values() if r['known_at']})
    if not keys:
        return {},False
    rows=db.query('''SELECT observation_id,accession,concept,unit,period_start,period_end,value_raw,payload_sha256,
           retrieved_at,availability_at FROM fundamental_facts WHERE provider='sec' AND taxonomy='us-gaap' AND cik=?
           AND accession IN (SELECT unnest(?::VARCHAR[])) AND concept IN (SELECT unnest(?::VARCHAR[]))
           AND retrieved_at<=? AND (availability_at IS NULL OR availability_at<=?) AND payload_sha256 IS NOT NULL
           ORDER BY accession,observation_id LIMIT 4097''',[cik,keys,list(METRICS)+list(SCOPE),cutoff,cutoff])
    if len(rows)>4096:
        return {},True
    by=defaultdict(list)
    for row in rows:
        try:
            v=Decimal(row['value_raw'])
        except (TypeError,InvalidOperation):
            continue
        if v.is_finite() and number(v) is not None:
            by[row['accession']].append({**row,'value':v})
    return by,False


def one(rows):
    rows=list(rows)
    if len({(r['concept'],r['unit'],r['value'],r['period_start'],r['period_end']) for r in rows})==1:
        return min(rows,key=lambda r:(r['retrieved_at'],r['observation_id']))


def source_row(metric,period,start,value,raw,receipts,method):
    bound=max([r['known_at'] for r in receipts]+[max(r['retrieved_at'],r['availability_at'] or r['retrieved_at']) for r in raw])
    ids={r['observation_id']:r['payload_sha256'] for r in raw}
    return {'metric':metric,'slot':period['slot'],'value':float(value),'unit':'USD','start':start,'end':period['day'],
            'concepts':sorted({r['concept'] for r in raw}),'accession':period['accession'],'url':period['document_url'],
            'version_id':digest([VERSION,metric,period['accession'],str(start),str(value),sorted(ids)]),
            'known_at':bound,'origin':'phase29_local_original_reconciliation','method':method,'inputs':ids,
            'filing_sha256':period['payload_sha256'],'clock_basis':'latest_original_filing_raw_and_calendar_receipt',
            'calendar_sources':[{'accession':x['accession'],'digest':x['payload_sha256'],'known_at':x['known_at']} for x in receipts]}


def fiscal_open(periods,by,slot):
    first=slot-slot%4
    q1=periods.get(first)
    if not q1 or not q1['known_at']:
        return None,None
    starts={r['period_start'] for r in by.get(q1['accession'],[]) if r['concept'] in METRICS and r['unit']=='USD'
           and r['period_start'] and r['period_end']==q1['day'] and 70<=(q1['day']-r['period_start']).days+1<=110}
    if len(starts)==1:
        d=next(iter(starts)); previous=periods.get(first-1)
        if previous and previous['known_at'] and previous['day']+timedelta(days=1)!=d:
            return None,None
        return d,q1
    return None,None


def reconcile(periods,by,existing,conflicts=()):
    recoveries=[]; reasons=defaultdict(dict); scope=[]
    for slot,period in sorted(periods.items()):
        if not period['known_at']:
            reasons[slot]['filing']='original_receipt_or_clock_unavailable'
            continue
        acc=period['accession']; day=period['day']; prev=periods.get(slot-1)
        opening,q1=fiscal_open(periods,by,slot)
        start=(prev['day']+timedelta(days=1) if prev and prev['known_at'] else opening if slot%4==0 else None)
        if not start or not 70<=(day-start).days+1<=110:
            reasons[slot]['calendar']='incomplete_or_incompatible_quarter_boundary'
            continue
        current=by.get(acc,[])
        scoped=[r for r in current if r['period_end']==day and r['concept'] in SCOPE and r['unit']=='USD' and r['value']!=0]
        for r in scoped:
            scope.append({'slot':slot,'kind':SCOPE[r['concept']],'accession':acc,'url':period['document_url'],'end':day,
                          'unit':'USD','reported_value':float(r['value']),'input_start':r['period_start'],
                          'version_id':r['observation_id'],'inputs':{r['observation_id']:r['payload_sha256']},
                          'concepts':[r['concept']],'known_at':max(period['known_at'],r['retrieved_at'],r['availability_at'] or period['known_at'])})
        for metric in dict.fromkeys(METRICS.values()):
            if (slot,metric) in existing or f'{slot}:{metric}' in conflicts:
                continue
            relevant=[r for r in current if METRICS.get(r['concept'])==metric and r['period_end']==day]
            direct=[r for r in relevant if r['period_start']==start and r['unit']=='USD']
            if found:=one(direct):
                if (metric in ('revenue','capital_expenditures') and found['value']<0):
                    reasons[slot][metric]='invalid_negative_amount'
                    continue
                recoveries.append(source_row(metric,period,start,found['value'],[found],
                      [period]+([prev] if prev and prev['known_at'] else [q1]),'reported_exact_original_quarter_raw'))
                continue
            if direct:
                reasons[slot][metric]='conflicting_original_values_or_tag_definitions'
                continue
            if relevant and not any(r['unit']=='USD' for r in relevant):
                reasons[slot][metric]='incompatible_units'
                continue
            if slot%4 and metric in CUMULATIVE and opening and prev and prev['known_at']:
                now_length=(day-opening).days+1; old_length=(prev['day']-opening).days+1
                lo,hi=DURATION[slot%4+1]; old_lo,old_hi=DURATION[slot%4]
                if not lo<=now_length<=hi or not old_lo<=old_length<=old_hi:
                    reasons[slot][metric]='incompatible_fiscal_ytd_duration'
                    continue
                before=by.get(prev['accession'],[])
                prior_scope=any(x['period_end']==prev['day'] and x['concept'] in SCOPE and x['unit']=='USD' and x['value']!=0 for x in before)
                prior_inputs=[x for x in before if METRICS.get(x['concept'])==metric and x['unit']=='USD'
                              and x['period_start']==opening and x['period_end']==prev['day']]
                cur=one(r for r in relevant if r['unit']=='USD' and r['period_start']==opening)
                old=one(prior_inputs)
                if cur and old and cur['concept']==old['concept']:
                    if period.get('known_amendment') or prev.get('known_amendment'):
                        reasons[slot][metric]='known_amendment_requires_reconciliation'
                        continue
                    if scoped or prior_scope:
                        reasons[slot][metric]='cumulative_pair_reporting_scope_review'
                        continue
                    same_release=[r for r in current if r['concept']==old['concept'] and r['unit']=='USD'
                                  and r['period_start']==opening and r['period_end']==prev['day']]
                    if same_release and (not (confirm:=one(same_release)) or confirm['value']!=old['value']):
                        reasons[slot][metric]='cumulative_prior_amount_revised_in_current_filing'
                        continue
                    value=cur['value']-old['value']
                    if metric!='capital_expenditures' or min(old['value'],cur['value'],value)>=0:
                        recoveries.append(source_row(metric,period,start,value,[cur,old],[period,prev,q1],
                                         'calculated_original_fiscal_ytd_difference'))
                        continue
                    reasons[slot][metric]='cumulative_capex_not_monotonic'
                    continue
            reasons[slot][metric]='annual_or_ytd_only' if relevant else 'no_eligible_raw_original_tag'
    return recoveries,reasons,scope


@lru_cache(maxsize=4)
def receipt_manifest(path,mtime_ns):
    return json.loads(path.read_bytes())['sources']


def retained_refs(data,event,cutoff):
    refs=list(event_sources(event,cutoff).values())
    root=data/'reports/phase15b/sec'; manifest=root/'receipts.json'
    if not manifest.is_file():
        return refs
    bounded=[]
    for src in receipt_manifest(manifest,manifest.stat().st_mtime_ns).values():
        url=src['source_url']; path=urlsplit(url).path.split('/')
        if (accession(url) and len(path)>5 and path[4]==str(event['cik']) and not url.endswith('-index.htm')
             and re.fullmatch(r'[0-9a-f]{64}',src.get('payload_sha256','')) and at(src.get('retrieved_at'),cutoff)):
            bounded.append(src)
    for src in sorted(bounded,key=lambda s:clock(s['retrieved_at']),reverse=True)[:2]:
        h=src['payload_sha256']; url=src['source_url']
        try:
            with gzip.open(root/(h+'.gz'),'rb') as f:
                body=f.read(4*1024**2+1)
        except OSError:
            continue
        if len(body)!=src['bytes'] or len(body)>4*1024**2 or sha256(body).hexdigest()!=h:
            continue
        blocks=FilingParser(body.decode('utf-8',errors='replace')).blocks
        for i,b in enumerate(blocks):
            last=min(i+26,len(blocks)-1)
            fragment=b.text
            if 'consolidated statement' in fragment.lower() and not b.navigation_link:
                fragment=' '.join(x.text for x in blocks[i:last+1])
            elif not FACILITY.search(fragment):
                continue
            if ANNUAL_SALES.match(fragment) or SANMINA_TABLE.match(fragment) or FACILITY.search(fragment):
                refs.append({'id':f'{h[:12]}:{b.start}','url':url,'accession':accession(url),'sha256':h,
                      'start':b.start,'end':blocks[last].end,'available_at':src['retrieved_at'],'text':fragment[:2400]})
                if len(refs)>48:
                    return refs
    return refs


def money(text):
    return Decimal(text.replace(',',''))


def quarter_refs(refs,periods,by,existing):
    candidates=defaultdict(list); funding=[]
    for ref in refs:
        text=ref['text']; proof={k:v for k,v in ref.items() if k!='text'}
        if match:=FACILITY.search(text):
            baseline,draw_date,repaid_through=(exact_day(match[k]) for k in (1,2,5))
            available=clock(ref['available_at'])
            if baseline and draw_date and repaid_through and baseline<draw_date<=repaid_through<=available.date():
                borrowed,paid=(money(match[k])*10**6 for k in (4,6))
                if 0<=paid<=borrowed:
                    funding.append({'kind':'reported_credit_facility_activity','balance_sheet_date':str(baseline),
                       'original_disclosed_facility_borrowings_usd':0,'draw_date':str(draw_date),'reported_draw_usd':float(borrowed),
                       'acquisition':match[3],'repayments_through':str(repaid_through),'reported_repayment_usd':float(paid),
                       'net_disclosed_new_borrowing_usd':float(borrowed-paid),'qualification':'reported_facility_activity_not_total_net_debt',
                       'source':proof})
        metric='revenue'; day=total=value=precision=prior_day=prior_value=None
        if match:=ANNUAL_SALES.match(text):
            if match[2].lower()!=match[3].lower() or match[4]!=match[6] or match[5]!=match[7]:
                continue
            day=exact_day(f'{match[2]}, {match[4]}')
            prior_day=exact_day(f'{match[3]}, {match[5]}')
            unit=10**(6 if match[1].lower()=='millions' else 3)
            value,prior_value,total=money(match[8])*unit,money(match[9])*unit,money(match[10])*unit
            precision=Decimal(unit).scaleb(money(match[10]).as_tuple().exponent)
        elif match:=SANMINA_TABLE.match(text):
            day=exact_day(match[1])
            if day!=exact_day(match[3]) or exact_day(match[2])!=exact_day(match[4]):
                continue
            prior_day=exact_day(match[2]); value,prior_value,total=(money(match[k])*1000 for k in (5,6,7))
            precision=Decimal(1000)
        elif match:=DYCOM_OCF.search(text):
            if match[1]!=match[3] or int(match[2])-int(match[4])!=1:
                continue
            slot=int(match[2])*4+int(match[1])-1
            period=periods.get(slot)
            if not period or not period['known_at']:
                continue
            day=period['day']; metric='operating_cash_flow';value=money(match[5])*10**6
            precision=Decimal(10**6).scaleb(money(match[5]).as_tuple().exponent)
        else:
            continue
        for slot,p in periods.items():
            if (slot,metric) in existing or not p['known_at'] or day!=p['day'] or (metric=='revenue' and slot%4!=3):
                continue
            prior=periods.get(slot-1)
            if not prior or not prior['known_at']:
                continue
            start=prior['day']+timedelta(days=1)
            if not 70<=(day-start).days+1<=110 or value is None:
                continue
            unit_proof=[]
            if metric=='revenue':
                annual=one(x for x in by.get(p['accession'],[]) if x['concept'] in REVENUE and x['unit']=='USD'
                    and x['period_end']==day and x['period_start'] and 330<=(day-x['period_start']).days+1<=395)
                if not annual or abs(total-annual['value'])>precision/2 or not 0<=value<=total:
                    continue
                unit_proof=[annual]
            else:
                opening,_=fiscal_open(periods,by,slot)
                # The quoted quarter is independently reported. Cumulative values only corroborate the unit and rounded size.
                left=one(x for x in by.get(p['accession'],[]) if x['concept']==TAGS['operating_cash_flow'][0]
                         and x['unit']=='USD' and x['period_start']==opening and x['period_end']==day)
                right=one(x for x in by.get(prior['accession'],[]) if x['concept']==TAGS['operating_cash_flow'][0]
                         and x['unit']=='USD' and x['period_start']==opening and x['period_end']==prior['day'])
                if not opening or not left or not right or abs(value-(left['value']-right['value']))>precision/2:
                    continue
                unit_proof=[left,right]
            src=source_row(metric,p,start,value,unit_proof,[p,prior],'reported_quarter_original_exhibit')
            src.update(accession=ref['accession'],url=ref['url'],filing_sha256=ref['sha256'],
                       known_at=max(src['known_at'],clock(ref['available_at'])),document_proof=proof,
                       version_id=digest([src['version_id'],proof]),precision_usd=float(precision))
            if prior_day and 330<=(day-prior_day).days<=400 and prior_value>0:
                src['same_release_comparative']={'prior_end':str(prior_day),'prior_amount_usd':float(prior_value),
                     'reported_growth_fraction':float(value/prior_value-1),'qualification':'as_presented_in_current_original_scope_unconfirmed'}
            candidates[slot,metric].append(src)
    matched=[min(rows,key=lambda r:(r['known_at'],r['version_id'])) for rows in candidates.values()
             if len({r['value'] for r in rows})==1]
    return matched,list({digest(r):r for r in funding}.values())


def completed_statement(db,data,event,statement,cutoff):
    existing,conflicts=grid(statement,cutoff)
    periods=local_periods(db,event['cik'],cutoff)
    by,capped=local_facts(db,event['cik'],periods,cutoff)
    if capped:
        return statement,{'status':'bounded_raw_input_budget_exceeded','recoveries':[],'financing':[], 'gaps':{},'annual_original':None}
    recovered,gaps,scope=reconcile(periods,by,existing,conflicts)
    occupied=set(existing)|{(r['slot'],r['metric']) for r in recovered}
    exhibits,financing=quarter_refs(retained_refs(data,event,cutoff),periods,by,occupied)
    recovered.extend(exhibits)
    pairs={**existing,**{(r['slot'],r['metric']):r for r in recovered}}
    for slot in periods:
        if (slot,'free_cash_flow') in pairs or f'{slot}:free_cash_flow' in conflicts:
            continue
        flows=[pairs.get((slot,metric)) for metric in ('operating_cash_flow','capital_expenditures')]
        if (not all(flows) or all(x.get('origin')!='phase29_local_original_reconciliation' for x in flows)
                or flows[1]['value']<0 or any(flows[0][k]!=flows[1][k] for k in ('accession','start','end'))):
            continue
        ocf,capex=flows
        recovered.append({**ocf,'metric':'free_cash_flow','value':float(Decimal(str(ocf['value']))-Decimal(str(capex['value']))),
             'known_at':max(ocf['known_at'],capex['known_at']),'inputs':{**ocf['inputs'],**capex['inputs']},
             'concepts':sorted(set(ocf['concepts']+capex['concepts'])),'method':'calculated_compatible_quarter_ocf_less_ppe',
             'origin':'phase29_local_original_reconciliation','component_version_ids':[ocf['version_id'],capex['version_id']],
             'version_id':digest([VERSION,ocf['version_id'],capex['version_id'],'quarter_cash_less_ppe'])})
    warnings={(r['slot'],r['version_id']):r for r in [*statement['scope'],*scope]}
    amended={**statement,'rows':[*statement['rows'],*recovered],'scope':list(warnings.values())}
    latest=max((s for s,_ in occupied|{(r['slot'],r['metric']) for r in recovered}),default=None)
    annual=None
    for s,p in sorted(periods.items(),reverse=True):
        if s%4!=3 or not p['known_at'] or (latest is not None and s<latest-3):
            continue
        r=one(x for x in by.get(p['accession'],[]) if x['concept'] in REVENUE and x['unit']=='USD' and x['period_end']==p['day']
              and x['period_start'] and 330<=(p['day']-x['period_start']).days+1<=395)
        if r:
            annual={**source_row('revenue',p,r['period_start'],r['value'],[r],[p],'reported_original_full_fiscal_year'),'fiscal_period':label(s)[:-3]}
            break
    for r in recovered:
        gaps[r['slot']].pop(r['metric'],None)
    return amended,{'status':'local_evidence_completed','recoveries':[r for r in recovered if latest is None or latest-11<=r['slot']<=latest],
                     'financing':financing,'annual_original':annual,
                     'gaps':{label(s):v for s,v in sorted(gaps.items()) if v and (latest is None or latest-11<=s<=latest)},
                     'latest_calendar_slot':max(periods,default=None),
                     'period_sources':{label(s):{'accession':r['accession'],'form':r['form'],'url':r['document_url'],
                       'source_ready':bool(r['known_at']),'period_end':str(r['day'])} for s,r in periods.items() if latest is None or s>=latest-1}}


def economic_checkpoints(economics):
    output=[]
    for x in economics.get('checkpoints',[]):
        if x['metric'] not in ('revenue','operating_profit','diluted_eps'):
            continue
        output.append({'kind':'issuer_guidance','metric':x['metric'],'period':x['target_fiscal_period'],
                       'range':x['quoted_issuer_range'],'basis':x['basis'],'unit':x['currency'],'scope':x['scope'],
                       'required_evidence':'First compatible original SEC actual and forecast checkpoint receipt',
                       'sources':x['sources'],'status':'pending'})
    domains=economics.get('families',{}); op=domains.get('operations') or {}
    if schedule:=op.get('recognition_schedule'):
        for balance in op['balances']:
            if balance['metric']!='remaining_performance_obligations':
                continue
            start=date.fromisoformat(balance['current_period_end']); years=schedule['months']//12
            try:
                due=start.replace(year=start.year+years)
            except ValueError:
                due=start.replace(year=start.year+years,day=28)
            output.append({'kind':'rpo_recognition','metric':'fraction_recognized_from_original_rpo_balance','period':str(due),
                 'period_start_balance':str(start),'reported_threshold':schedule['reported_expected_fraction'],
                 'required_evidence':'Original later filing quantifying recognition explicitly attributable to the starting RPO balance',
                 'sources':schedule['sources'],'status':'pending'})
    contract=domains.get('contract') or {}
    if start:=contract.get('minimum_quantity_starts_calendar_year'):
        output.append({'kind':'contract_milestone','metric':'minimum_purchase_commencement','period':str(start),
              'required_evidence':'Original disclosure confirming commencement or deferral under the same agreement',
              'sources':contract['sources'],'status':'pending'})
    return [{**r,'checkpoint_id':digest([VERSION,r['kind'],r['metric'],r['period'],r['sources']])} for r in output[:6]]


def checkpoint_status(checkpoint,*,actual=None,reported_through=None):
    status='pending'; source=None; relation=None
    if actual:
        frozen=actual.get('frozen_checkpoint',{})
        period=fiscal_period_key(checkpoint['period'])
        aligned=(checkpoint['kind']=='issuer_guidance' and period is not None
                 and period==fiscal_period_key(frozen.get('target_fiscal_period'))
                 and (checkpoint['metric'],checkpoint.get('range'))==
                 (frozen.get('metric'),frozen.get('quoted_issuer_range')))
        if aligned:
            status={'within_range':'confirmed','above_range':'confirmed','below_range':'contradicted',
                    'unresolved_original_scope_or_clock':'unobservable'}.get(actual.get('result'),'pending')
            source=actual.get('actual_source')
            relation=actual.get('result')
    if status=='pending' and checkpoint['kind'] in ('rpo_recognition','contract_milestone') and reported_through:
        end=checkpoint['period']+('-12-31' if checkpoint['kind']=='contract_milestone' else '')
        if str(reported_through)>=end:
            status='unobservable'  # Do not use aggregate recognized revenue or elapsed time as evidence of success.
    return {**checkpoint,'status':status,'resolution_source':source,'original_guidance_relation':relation}


def plan(trajectory,diagnostics,economics,cutoff):
    f=trajectory['statement']['features']; current=trajectory['statement']['latest_period']; gaps=diagnostics['gaps'].get(current,{})
    sources=diagnostics.get('period_sources',{}); ref=sources.get(current,{})
    tasks=[]

    def need(importance,metric,description,reason=None,interpretation=False,*,event_source=False):
        actions={'annual_or_ytd_only':'local_period_reconciliation_or_review','cumulative_pair_reporting_scope_review':'local_scope_review',
                 'incompatible_units':'local_accounting_basis_review','known_amendment_requires_reconciliation':'local_revision_review',
                 'cumulative_prior_amount_revised_in_current_filing':'local_revision_review'}
        handling=actions.get(reason,'local_available_material_can_be_reviewed')
        url=ref.get('url') or ''
        may_fetch=bool(not event_source and not ref.get('source_ready') and accession(url)==ref.get('accession') and accession(url))
        if may_fetch:
            handling='original_sec_document_missing_locally'
        tasks.append({'importance':importance,'metric':metric,'target_period':current or 'latest confirmed issuer reporting period',
            'why_it_matters':description,'local_status':reason or ('existing_dated_receipts_incomplete' if ref else 'period_source_not_identified'),
            'source_needed':('original commercial exhibit or binding disclosure' if event_source else 'original SEC filing and compatible tagged statement'),
            'source_reference':ref if not event_source else {},'route':handling,'deterministic_document_retrieval':may_fetch,
            'interpretation_required':interpretation or not may_fetch,
            'refresh_candidate':may_fetch,'requested_url':url if may_fetch else None})

    annual=diagnostics.get('annual_original') or {}
    precommercial_proxy=annual.get('value')==0 and not f.get('revenue') and bool(f.get('operating_cash_flow'))
    if not f.get('net_debt') and (diagnostics.get('financing') or f.get('cash') and not precommercial_proxy):
        need('critical','same_date_cash_and_funded_debt','Determines whether current enterprise value and financing headroom can be reconciled.',
             'post_acquisition_cash_and_total_debt_unreconciled' if diagnostics.get('financing') else None,True)
    if not f.get('revenue_growth_yoy') and not precommercial_proxy:
        need('high','standalone_revenue_comparative','Tests the reported growth thesis on the same dated fiscal quarter.',gaps.get('revenue'))
    op=f.get('operating_income')
    if not f.get('cash_conversion') and not (f.get('operating_cash_flow') and op and op['value']<=0):
        need('high','quarter_cash_conversion','Tests whether operating results translate to cash on a compatible quarter and scope.',
             gaps.get('operating_cash_flow') or gaps.get('operating_income'),True)
    if not f.get('operating_margin') and f.get('revenue'):
        need('high','quarter_operating_margin','Separates profitability from the sales result.',gaps.get('operating_income'),True)
    if c:=economics.get('families',{}).get('contract'):
        if not any(r['kind']=='guaranteed_minimum' for r in c.get('reported_amounts',[])):
            need('high','binding_commitment_economics','Determines the funded commitment, recognition and direction of exposure.',
                 'contract_consideration_or_minimum_unavailable_in_disclosed_terms',True,event_source=True)
    period_end=trajectory['statement'].get('latest_period_end')
    slot=trajectory['statement'].get('latest_fiscal_slot')
    if (period_end and slot is not None and (cutoff.date()-date.fromisoformat(period_end)).days>120
            and (diagnostics.get('latest_calendar_slot') or slot)<=slot):
        tasks.insert(0,{'importance':'high','metric':'next_original_periodic_statement','target_period':label(slot+1),
            'why_it_matters':'The most recent admitted periodic statement is over 120 days old. The newer earnings disclosure may differ in basis.',
            'local_status':'later_periodic_original_not_identified','source_needed':'Next filed SEC 10-Q or 10-K, after its verified acceptance',
            'source_reference':{},'route':'verify_filing_exists_before_request','deterministic_document_retrieval':False,
            'interpretation_required':False,'refresh_candidate':False,'requested_url':None})
    priority=sorted(tasks,key=lambda t:t['importance']!='critical')[:5]
    return {'prioritized_gaps':priority,'candidate_sec_document_limit':1,
            'targeted_request_urls':list(dict.fromkeys(x['requested_url'] for x in priority if x['requested_url']))[:1],
            'route':'local_only_during_scheduled_analysis','planned_at':cutoff.isoformat()}


def assessment(trajectory,diagnostics,economics,cutoff):
    proposed=plan(trajectory,diagnostics,economics,cutoff)
    newest=trajectory['statement'].get('latest_fiscal_slot')
    local={r['version_id']:r for r in diagnostics['recoveries']}
    metrics={k:v for k,v in trajectory['statement']['features'].items() if v and any(s in local for s in v['sources'])}
    return {'version':VERSION,'cutoff':cutoff.isoformat(),'state_id':trajectory['state_id'],
            'current_local_recoveries':[r for r in diagnostics['recoveries'] if r['slot']==newest],
            'historical_local_recovery_count':len(diagnostics['recoveries']),'recovered_trajectory_features':metrics,
            'financing_evidence':diagnostics['financing'],'annual_original':diagnostics.get('annual_original'),
            'reconciliation_gaps':diagnostics['gaps'],
            'checkpoint_definitions':economic_checkpoints(economics),'evidence_plan':proposed}


def augment_materiality_finance(finance,statement,cutoff):
    """Offer four-quarter raw recoveries to business materiality only when all four intervals align."""
    eligible,_=grid(statement,cutoff)
    last=max((s for s,m in eligible if m=='revenue'),default=None)
    if last is None or any(r['slot'] in range(last-3,last+1) for r in statement['scope']):
        return finance
    output={**finance,'usd':dict(finance.get('usd',{})),'lineage':dict(finance.get('lineage',{}))}
    for metric in ('revenue','operating_income'):
        key=f'ttm_{metric}'
        if output['usd'].get(key) is not None:
            continue
        quarters=[eligible.get((s,metric)) for s in range(last-3,last+1)]
        if (all(quarters) and any(r.get('origin')=='phase29_local_original_reconciliation' for r in quarters)
                and all(compatible(y,x) for x,y in zip(quarters[:-1],quarters[1:],strict=True))):
            output['usd'][key]=sum(q['value'] for q in quarters)
            output['lineage'][metric]=[{'accession':q['accession'],'version':q['version_id'],'period_end':q['end'],
                                        'url':q['url'],'available_at':q['known_at']} for q in quarters]
    return output


def valuation_review(completion,trajectory,quantitative):
    valuation=quantitative['valuation']; equity=(valuation.get('observed_metrics') or {}).get('dated_equity_value_b')
    balance=trajectory['statement']['features'].get('net_debt')
    disclosed_funding=completion['financing_evidence']
    later_funding=bool(disclosed_funding)
    ev=equity+balance['value']/1e9 if equity is not None and balance and not later_funding else None
    recovery=completion['recovered_trajectory_features']
    reasons=[]
    if later_funding:
        reasons.append('Later facility draw and repayment change the financing picture. Same-date post-transaction cash and total funded debt remain required.')
    if ev is None and not later_funding:
        reasons.append('A verified dated equity value and matched cash and debt are required for a refreshed enterprise value.')
    if any(k in recovery for k in ('operating_cash_flow','cash_conversion','free_cash_flow')):
        reasons.append('The recovered quarterly cash figures inform the scenario review. The existing annual operating assumptions remain separately declared.')
    return {'enterprise_value_b_from_matched_balance':ev,'balance_period_end':trajectory['statement'].get('latest_period_end'),
            'balance_source_ids':balance['sources'] if balance and ev is not None else [],
            'later_financing_source':disclosed_funding[0]['source'] if later_funding else None,
            'consequences':reasons}


def validate_completion(value,cutoff):
    if value.get('version')!=VERSION or at(value.get('cutoff'),cutoff)!=cutoff:
        raise ValueError('Evidence completion belongs to a different cutoff or schema')
    def visit(obj):
        if isinstance(obj,dict):
            for k,v in obj.items():
                if k in ('known_at','available_at') and not at(v,cutoff):
                    raise ValueError('Recovered economic evidence postdates its decision cutoff')
                visit(v)
        elif isinstance(obj,list):
            for x in obj:
                visit(x)
    visit(value)


def key_for_review(trajectory,completion):
    f=trajectory['statement']['features']
    next_evidence=[(u['metric'],u['target_period'],u['local_status'],u['route']) for u in completion['evidence_plan']['prioritized_gaps']]
    return digest([trajectory['statement']['latest_period'],f,completion['financing_evidence'],completion['annual_original'],
                   [(r['checkpoint_id'],r['status']) for r in completion['checkpoint_definitions']],next_evidence])


def later_reviews(journal,ctx,registrations,candidates,config):
    """Append changed local evidence after a signed decision, without creating a second prediction."""
    from .economic_intelligence import assess_business
    from .learning_store import link_business

    if not callable(getattr(ctx,'complete_statement',None)):
        return {}
    previous={r['event_id']:r for r in journal.values('economic_evidence_update') if at(r.get('known_at'),ctx.cutoff)}
    forecasts={r['forecast_key']:r for r in journal.values('business_forecast')}
    actuals={r['forecast_key']:r for r in journal.values('business_actual')}
    added={}
    eligible=[r for r in registrations if r.get('event_id') in candidates and not r.get('retrospective_forecast')
              and r.get('arm_views',{}).get('business',{}).get('evidence_completion')
              and (cut:=at(r.get('registered_at'),ctx.cutoff)) and cut<ctx.cutoff]
    bounded=eligible[-5:]
    for original in bounded:
        eid=original['event_id']; cik=original['cik']; event=candidates[eid]
        old=original['arm_views']['business']; prior=previous.get(eid)
        state=prior['trajectory'] if prior else old['trajectory']
        earlier=prior['completion'] if prior else old['evidence_completion']
        stmt,diag=ctx.complete_statement(event,ctx.business_statement(cik))
        finance=augment_materiality_finance(ctx.finance(cik),stmt,ctx.cutoff)
        company=config.get(original['ticker'],{})
        economics=assess_business(event,finance,ctx.cutoff,contract_assumptions=company.get('phase27_contract_assumptions'))
        current=freeze_state(stmt,event,economics,ctx.cutoff,{'arm_views':{'business':{'trajectory':state}}})
        done=assessment(current,diag,economics,ctx.cutoff)
        before=forecasts.get(original.get('business_forecast_key')); actual=actuals.get(original.get('business_forecast_key'))
        resolved=(link_business(before,actual).get('economic_checkpoint_result') if before and actual and at(before.get('recorded_at'),ctx.cutoff)
                  and at(actual.get('published_proxy'),ctx.cutoff) and at(actual.get('settled_at'),ctx.cutoff) else None)
        done['checkpoint_definitions']=[checkpoint_status(x,actual=resolved,reported_through=current['statement'].get('latest_period_end'))
                                        for x in old['evidence_completion']['checkpoint_definitions']]
        token=key_for_review(current,done)
        if token==key_for_review(state,earlier):
            continue
        validate_completion(done,ctx.cutoff)
        row={'version':VERSION,'event_id':eid,'cik':cik,'known_at':ctx.cutoff.isoformat(),
             'original_registration_digest':digest(original),'previous_state_id':state['state_id'],'trajectory':current,
             'completion':done,'research_status':'later_evidence_observation'}
        if journal.append([('economic_evidence_update',f'economic-update:{eid}:{token}',row)]):
            added[eid]=row
    return {**{r['event_id']:previous[r['event_id']] for r in bounded if r['event_id'] in previous},**added}


def summary_lines(completion):
    if not completion:
        return []
    lines=[]
    for row in completion['current_local_recoveries'][:5]:
        relative=(f". Issuer-presented year-over-year change {r['reported_growth_fraction']:+.2%}"
                  if (r:=row.get('same_release_comparative')) else '')
        lines.append(f"Local recovery · {row['metric'].replace('_',' ')} ${row['value']:,.0f} via {row['method'].replace('_',' ')}{relative}. "
                     +(f"[Original source]({row['url']})" if row.get('url') else ''))
    if row:=completion.get('annual_original'):
        lines.append(f"Original {row['fiscal_period']} revenue · ${row['value']:,.0f} over the full fiscal year. "
                     +(f"[Original source]({row['url']})" if row.get('url') else ''))
    for d in completion['financing_evidence'][:1]:
        lines.append(f"Disclosed new facility borrowing after repayments · ${d['net_disclosed_new_borrowing_usd']:,.0f} through {d['repayments_through']}. "
                     f"Total net debt remains separately unresolved. [Original source]({d['source']['url']})")
    for row in completion['evidence_plan']['prioritized_gaps'][:3]:
        lines.append(f"Next evidence · {row['metric'].replace('_',' ')} for {row['target_period']}. {row['why_it_matters']} "
                     f"Route {row['route'].replace('_',' ')}.")
    lines.extend(f"Checkpoint · {row['metric'].replace('_',' ')} for {row['period']} is {row['status']}."
                 for row in completion['checkpoint_definitions'][:3])
    return lines
