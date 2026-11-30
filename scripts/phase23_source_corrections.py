"""Versioned, outcome-blind review of the sealed Phase 19 and 19B source data."""
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree as ET
from hashlib import sha256
import gzip
import json
import re

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.sec import parse_facts
from alpha_engine.disclosures.daily_operations import enforce_collected_only
from alpha_engine.features.analogue_library import sha
from alpha_engine.features.conditional_paths import save_json
from phase11b_coverage import source_receipts
from phase19_events import ownership_events, unique_events
from phase19_formation import gate_family
from phase23_history import business_metadata, price_metadata
from verify_phase18 import attr, filed_values
from zipfile import ZipFile

LOCK=date(2023,1,1)
TAG='RevenueRemainingPerformanceObligation'
VERSION='phase23-source-corrections-v1'
CPI=889348
CPI_PRIOR='0001387131-21-012246'
CPI_CURRENT='0001387131-22-009506'
AAR='0001104659-21-094125'
PRIMORIS='0001558370-22-016677'
PLAN='0001104659-22-072979'


def load(path):
    return json.loads(path.read_bytes())


def scale_conflict(html, day):
    """Locate a nondimensional USD instant whose adjacent, explicit prose disagrees."""
    values=filed_values(html,TAG,None,day)
    if len(values)!=1:
        return None
    (source_value,)=values
    contexts={attr(m[1],'id'):m[2] for m in re.finditer(
        r'<(?:[\w]+:)?context\b([^>]*)>(.*?)</(?:[\w]+:)?context>',html,re.I|re.S)}
    usd={attr(m[1],'id') for m in re.finditer(r'<(?:[\w]+:)?unit\b([^>]*)>(.*?)</(?:[\w]+:)?unit>',html,re.I|re.S)
         if re.search(r'>\s*iso4217:USD\s*<',m[2],re.I) and 'divide' not in m[2].lower()}
    known=[]
    for item in re.finditer(r'<ix:nonfraction\b([^>]*)>\s*([0-9.,]+)\s*</ix:nonfraction>',html,re.I):
        fields=item[1]
        if (attr(fields,'name') or '').casefold()!=('us-gaap:'+TAG).casefold():
            continue
        ctx=attr(fields,'contextRef')
        if attr(fields,'unitRef') not in usd or attr(fields,'sign')=='-':
            continue
        context=contexts.get(ctx)
        if not context or re.search(r'<(?:[\w]+:)?(?:segment|scenario)\b',context,re.I) or not re.search(
             r'<(?:[\w]+:)?instant>\s*'+re.escape(day)+r'\s*</',context,re.I):
            continue
        before=re.sub(r'<[^>]*>','',html[max(0,item.start()-600):item.start()])
        after=re.sub(r'<[^>]*>','',html[item.end():item.end()+180])
        magnitude=re.match(r'^\s*(thousand|million|billion)s?\b',after,re.I)
        if not magnitude or not before.rstrip().endswith('$') or not re.search(
            r'(?:remaining|unsatisfied)\s+performance\s+obligations',before,re.I):
            continue
        shown=Decimal(item[2].replace(',',''))
        power=int(attr(fields,'scale') or 0)
        raw=shown*Decimal(10)**power
        word=magnitude[1].lower()
        corrected=shown*10**{'thousand':3,'million':6,'billion':9}[word]
        if raw==source_value and raw!=corrected:
            known.append({'raw_usd':raw,'narrative_usd':corrected,'context':ctx,'tag_scale':attr(fields,'scale'), 'prose_unit':word})
    return known[0] if len(known)==1 else None


def growth(current,prior,policy):
    return current/prior-1 if prior>=Decimal(policy['minimum_rpo_denominator_usd']) else None


def exact_amount(row,*,cik,accession,period,raw_usd,narrative_usd):
    """Create a source correction for the particular accession and period only."""
    if ((row['cik'],row['accession'],str(row['period']),row['unit'],Decimal(row['fact_usd'])) !=
        (cik,accession,period,'USD',raw_usd)):
        raise ValueError('The proposed RPO correction does not match the original USD observation')
    return {**row,'reported_narrative_usd':str(narrative_usd),'source_correction_version':VERSION}


def rpo_outliers(events):
    """A fixed diagnostic screen. It only flags observations."""
    jumps=[]; small=[]
    for event in events:
        current=event['current']; prior=event.get('prior')
        a=Decimal(current['fact_usd']); b=Decimal(prior['fact_usd']) if prior else 0
        if 0<a<100_000:
            small.append(event['accession'])
        if a>0 and b>0 and max(a/b,b/a)>=300:
            jumps.append(event)
    return small,jumps


def gate_rows(rows):
    for r in rows:
        yield {**r,'decision_session':date.fromisoformat(r['decision_session']),
               'dated_identity':{**r['dated_identity'],'identity_end':date.fromisoformat(r['dated_identity']['identity_end'])} if r['dated_identity'] else None,
               'horizons':{**r['horizons'],'20':{k:date.fromisoformat(v) if isinstance(v,str) else v for k,v in r['horizons']['20'].items()}}}


def read_cpi_sources(data,root,policy):
    evidence=root/'evidence'
    checkpoints=load(evidence/'receipts.json')
    bodies={}
    for r in checkpoints:
        p=evidence/r['file']
        with gzip.open(p,'rb') as f:
            body=f.read(4*1024**2+1)
        if len(body)!=r['bytes'] or sha256(body).hexdigest()!=r['sha256']:
            raise ValueError('CPI primary SEC payload changed')
        bodies[r['name']]=body
    prior=scale_conflict(bodies['inline'].decode('utf-8'),'2021-03-31')
    if not prior or prior['context']!='AsOf2021-03-31' or prior['tag_scale'] is not None:
        raise ValueError('CPI source no longer matches the verified missing-scale context')
    xml=ET.fromstring(bodies['instance'])
    tagged=[Decimal(n.text) for n in xml if n.tag.startswith('{http://fasb.org/us-gaap/') and n.tag.endswith('}'+TAG)
            and n.get('contextRef')==prior['context'] and n.get('unitRef')=='USD']
    if tagged!=[prior['raw_usd']]:
        raise ValueError('CPI extracted instance differs from the as-filed tag')
    with ZipFile(data/'raw/sec_bulk/fundamentals.zip') as z:
        blob=json.loads(z.read(f'CIK{CPI:010d}.json'))
    original=blob['facts']['us-gaap'][TAG]
    parsed=list(parse_facts(CPI,{'us-gaap':{TAG:original}},date(2021,1,1),LOCK))
    selected={row.accession:Decimal(row.value_raw) for row in parsed if row.unit=='USD' and row.period_start is None
              and ((row.accession==CPI_PRIOR and str(row.period_end)=='2021-03-31') or
                   (row.accession==CPI_CURRENT and str(row.period_end)=='2022-03-31'))}
    if selected!={CPI_PRIOR:prior['raw_usd'],CPI_CURRENT:Decimal(127_000_000)}:
        raise ValueError('The raw archived SEC CPI comparison no longer matches the correction')
    observation=exact_amount({'accession':CPI_PRIOR,'cik':CPI,'period':'2021-03-31','unit':'USD','fact_usd':str(selected[CPI_PRIOR])},
                             cik=CPI,accession=CPI_PRIOR,period='2021-03-31',raw_usd=prior['raw_usd'],narrative_usd=prior['narrative_usd'])
    return {'case':'P19-05','raw_prior':observation,'current_usd':selected[CPI_CURRENT],
            'current_proof':'SEC Notes 2022q3 txt.tsv line 588133 and archive CompanyFacts',
            'year_over_year':growth(selected[CPI_CURRENT],prior['narrative_usd'],policy),
            'positive':False,'cause':'issuer_inline_tag_missing_scale; extracted instance and archived CompanyFacts reproduce the filed tag',
            'inline_inspection':prior,'sources':checkpoints}


def main():
    from time import perf_counter
    start=perf_counter()
    enforce_collected_only()
    app=load_settings(Path('config/settings.yaml'))
    data=app.data_dir; reports=data/'reports'; p19=reports/'phase19'; p19b=reports/'phase19b'; p23=reports/'phase23'
    root=p23/VERSION
    originals=[p19/name for name in ('gate.json','INDEPENDENT_REVIEW_PACKET.json','HUMAN_REVIEW_TEMPLATE.json','review-machine-key.json','reconstructed-events.json','event-features.json')]
    originals += [p19b/name for name in ('feasibility.json','rpo-events.json','rpo-positive-features.json','targeted-review-machine-key.json',
                                           'desktop-review/PHASE_19B_REVIEW_TEMPLATE.json','desktop-review/PHASE_19B_BLINDED_CASES.json')]
    originals += [p23/name for name in ('registration.json','business-feasibility.json','price-feasibility.json','verification.json','AI_PRE_REVIEW_LOCAL_EVIDENCE.json')]
    pins={str(x):sha(x) for x in originals}
    baseline=load(p23/'registration.json')['frozen_specification']['predecessor_digests']
    if any(sha(Path(x))!=v for x,v in baseline.items()):
        raise ValueError('Phase 23 predecessor pin changed')
    p=load(Path('config/phase19_event_hybrid_v1.json'))
    p23policy=load(Path('config/phase23_first_order_v1.json'))
    original=load(p19/'reconstructed-events.json')
    frozen_insiders={r['accession']:r for r in original if r['family']=='insider'}
    actual=unique_events(ownership_events(app,p19,load(p19/'capture.json')))
    if set(frozen_insiders)!={e['accession'] for e in actual}:
        raise ValueError('The insider replay must use the same original roster')
    changes=[]
    for e in actual:
        old=frozen_insiders[e['accession']]
        if (old['status'],old['positive'],old['business_scale'])!=(e['status'],e['positive'],e['business_scale']):
            changes.append({'accession':e['accession'],'event_id':e['id'],'before':{k:old[k] for k in ('status','reason','positive','business_scale')},
                            'after':{k:e[k] for k in ('status','reason','positive','business_scale')},
                            'source_digests':[e['disclosure']['sha256']],
                            'excluded_transactions':(e['disclosure'] or {}).get('excluded_trading_plan_transactions',[])})
    assert any(e['accession']==PLAN and e['after']['reason']=='trading_plan_disclosed' for e in changes)
    valid_insiders={r['id'] for r in actual if r['status']=='source_verified' and r['positive']}
    insider_records=[r for r in load(p19/'event-features.json') if r['family']=='insider' and r['event_id'] in valid_insiders]
    diagnostic=load(root/'evidence'/'bounded-screen-source-checks.json')
    rpo=load(p19b/'rpo-events.json')
    small,jumps=rpo_outliers(rpo)
    assert set(diagnostic)=={r['accession'] for r in jumps}
    aar=next(e for e in rpo if e['accession']==AAR)
    prior_aar=Decimal(aar['prior']['fact_usd'])
    aar_check=diagnostic[AAR]
    if prior_aar!=Decimal(1_000_000_000) or aar_check['confirmed_narrative_usd']!='750000000' or Decimal(aar['current']['fact_usd'])!=Decimal(750_000_000_000):
        raise ValueError('AAR RPO sources do not match the reviewed correction')
    corrected_aar=exact_amount({**aar['current'],'unit':'USD'},cik=1750,accession=AAR,period='2021-05-31',
                               raw_usd=Decimal(750_000_000_000),narrative_usd=Decimal(750_000_000))
    cpi=read_cpi_sources(data,root,p)
    if cpi['year_over_year'] is None or cpi['year_over_year']>=0:
        raise ValueError('CPI did not reproduce the reviewed negative result')
    corrected_rpo=[{**r,'positive':False,'magnitude':float(growth(Decimal(corrected_aar['reported_narrative_usd']),prior_aar,p))}
                   if r['accession']==AAR else r for r in rpo]
    primoris=next(r for r in rpo if r['accession']==PRIMORIS)
    assert primoris['positive'] and primoris['prior_known'] and primoris['acquisition_scope_missing']
    prim={'case':'P19B-03','event_id':primoris['id'],'accession':PRIMORIS,'reported_rpo_usd':primoris['current']['fact_usd'],
          'prior_reported_rpo_usd':primoris['prior']['fact_usd'],'reported_growth':primoris['magnitude'],
          'known_scope_change':'PLH acquisition on 2022-08-01 for approximately USD 438.3m net of cash acquired',
          'acquisition_scope_missing':True,'organic_growth':None,'plh_rpo_contribution':None,'reported_positive_retained':True,
          'scope_basis':'frozen same-tag same-quarter original reported growth; no organic classification',
          'source':'https://www.sec.gov/Archives/edgar/data/1361538/000155837022016677/prim-20220930x10q.htm'}
    rows=load(p19b/'rpo-positive-features.json')
    visible=[r for r in rows if r['event_id']!=aar['id']]
    research=[r for r in visible if p23policy['development_start']<=r['decision_session']<str(LOCK)]
    cov={r['event_id']:r for r in load(p19b/'positive-coverage.json')['events']}
    hybrid=gate_family(corrected_rpo,list(gate_rows(visible)),p)
    a=business_metadata(app,research,cov,p23policy)['gate']
    b=price_metadata(app,research,p23policy)['gate']
    _, prior=source_receipts()
    assert all(sha(Path(x))==h for x,h in pins.items())
    assert not any(g['numeric_gate_passed'] for g in (hybrid,a,b))
    checks={'version':VERSION,'recorded_at':datetime.now(UTC),
            'review_type':'external AI-assisted source verification with local source and targeted SEC check',
            'independent_attestation':False,'human_audit_passed':False,'original_pins':pins,
            'insider_corrections':changes,'cpi_correction':cpi,'primoris_scope':prim,
            'aar_correction':{'event_id':aar['id'],'before_positive':aar['positive'],'after_positive':False,'current':corrected_aar,
                              'prior_usd':prior_aar,'year_over_year':growth(Decimal(corrected_aar['reported_narrative_usd']),prior_aar,p),
                              'source_check':aar_check},
            'rpo_scale_diagnostic':{'reconstructed_rpo_rows':len(rpo),'low_nonzero_current_under_100000_cases':len(small),
                 'positive_pair_ratio_at_least_300x_cases':len(jumps),'checks_by_current_accession':diagnostic},
            'insider_verified_original_before':sum(r['positive'] for r in frozen_insiders.values()),
            'insider_verified_original_after':len(valid_insiders),'insider_gate':gate_family(actual,list(gate_rows(insider_records)),p),
            'rpo_phase19_positive_before':sum(r['subtype']=='rpo' and r['status']=='source_verified' and r['positive'] for r in original),
            'rpo_phase19_positive_after':sum(r['subtype']=='rpo' and r['status']=='source_verified' and r['positive'] and r['accession']!=AAR for r in original),
            'rpo_hybrid_gate':hybrid,'first_order_business_gate':a,'first_order_price_gate':b,
            'prior_research_digests_verified':prior['prior_research_digests_verified'],
            'historical_targets_or_forward_returns_read':0,'holdout_reads':0,'models_fit':0,'cost_usd':0,
            'runtime_seconds':round(perf_counter()-start,3),'peak_rss_bytes':peak_rss_bytes()}
    output=root/'corrections-and-recount.json'
    if output.exists():
        prior_run=load(output)
        variable=('recorded_at','runtime_seconds','peak_rss_bytes')
        stable=lambda r:{k:v for k,v in r.items() if k not in variable}
        if stable(json.loads(json.dumps(checks,default=str)))!=stable(prior_run):
            raise ValueError('The versioned correction receipt is sealed. Use a new version for changed results.')
    else:
        save_json(output,checks)
    print(json.dumps({k:checks[k] for k in ('version','insider_verified_original_before','insider_verified_original_after',
                    'rpo_phase19_positive_before','rpo_phase19_positive_after','first_order_business_gate','first_order_price_gate',
                    'runtime_seconds','peak_rss_bytes')},default=str,indent=2))


if __name__=='__main__':
    main()
