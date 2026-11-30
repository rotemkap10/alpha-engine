"""Verify registered business scores, original-source samples and operational integrity."""
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from html import unescape
from pathlib import Path
from time import perf_counter
import gzip
import json
import re
import shutil

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.disclosures.journal import Journal
from alpha_engine.features.analogue_library import sha
from alpha_engine.features.business_evaluation import check_clock, measures, quarter_open
from alpha_engine.features.conditional_paths import save_json
from phase11_data import dated_industry
from phase11b_coverage import source_receipts
from phase11b_refresh_schedule import status
from verify_phase12 import verify_ledger


def attr(text,name):
    m=re.search(rf'\b{name}\s*=\s*([\"\'])(.*?)\1',text,re.I)
    return unescape(m[2]) if m else None


def filed_values(text,concept,start,end):
    contexts=set()
    for m in re.finditer(r'<(?:[\w]+:)?context\b([^>]*)>(.*?)</(?:[\w]+:)?context>',text,re.I|re.S):
        chunk=m[2]
        fields='instant' if start is None else '(?:startDate|endDate)'
        dates=re.findall(rf'<(?:[\w]+:)?{fields}\s*>\s*(\d{{4}}-\d{{2}}-\d{{2}})',chunk,re.I)
        expected=[end] if start is None else [start,end]
        if dates==expected and not re.search(r'<(?:[\w]+:)?(?:segment|scenario)\b',chunk,re.I):
            contexts.add(attr(m[1],'id'))
    usd=set()
    for m in re.finditer(r'<(?:[\w]+:)?unit\b([^>]*)>(.*?)</(?:[\w]+:)?unit>',text,re.I|re.S):
        if re.search(r'>\s*iso4217:USD\s*<',m[2],re.I) and 'divide' not in m[2].lower():
            usd.add(attr(m[1],'id'))
    values=set()
    for m in re.finditer(r'<ix:nonfraction\b([^>]*)>(.*?)</ix:nonfraction>',text,re.I|re.S):
        a=m[1]; name=attr(a,'name') or ''
        if name.casefold()!=('us-gaap:'+concept).casefold() or attr(a,'contextRef') not in contexts or attr(a,'unitRef') not in usd:
            continue
        raw=re.sub(r'\s|,|\$', '',unescape(re.sub(r'<[^>]+>','',m[2])))
        try:
            n=Decimal(0) if raw in ('—','–','-') else Decimal(raw)
            values.add(n*Decimal(10)**int(attr(a,'scale') or 0)*(-1 if attr(a,'sign')=='-' else 1))
        except (InvalidOperation,ValueError):
            continue
    return values


def check_originals(app,rows):
    data=app.data_dir; receipts={}
    for filename,cache in (('phase9/text_capture.jsonl','phase9_text'),('phase11/sec_requests.jsonl','phase11')):
        with (data/'reports'/filename).open() as file:
            for line in file:
                x=json.loads(line)
                if x.get('status')=='observed':
                    receipts[x['accession']]={**x,'path':data/'raw'/cache/x['file']}
    known=[]; sampled=set()
    for r in sorted(rows,key=lambda r:sha256(r['target_input_id'].encode()).digest()):
        if r['target_accession'] in receipts and r['cik'] not in sampled:
            known.append(r); sampled.add(r['cik'])
        if len(known)==24:
            break
    with Store(data,app.batch_size,resources=app.storage,read_only=True) as db:
        indicators=db.db.execute('''SELECT count(DISTINCT f.accession) FILTER (WHERE regexp_matches(f.concept,'(?i)(PaymentsToAcquireBusinesses|BusinessAcquisition|BusinessCombination)')),
           count(DISTINCT f.accession) FILTER (WHERE contains(lower(f.concept),'discontinuedoperation'))
           FROM fundamental_facts f WHERE f.provider='sec' AND f.accession IN (SELECT unnest(?::VARCHAR[]))''',
           [sorted({r['target_accession'] for r in rows})]).fetchone()
        raw=db.query('''SELECT observation_id,concept,period_start,period_end FROM fundamental_facts
            WHERE observation_id IN (SELECT unnest(?::VARCHAR[]))''',[[r['target_input_id'] for r in known]])
    by={r['observation_id']:r for r in raw}; output=[]
    for r in known:
        ref=receipts[r['target_accession']]; names=by[r['target_input_id']]
        with gzip.open(ref['path'],'rb') as fd:
            body=fd.read(12*1024**2+1)
        if len(body)>12*1024**2:
            output.append({'accession':r['target_accession'],'status':'sample_body_exceeds_12_MiB'});continue
        if sha256(body).hexdigest()!=ref['payload_sha256']:
            raise ValueError('Original SEC source digest changed')
        values=filed_values(body.decode('utf8',errors='replace'),names['concept'],str(names['period_start']),str(names['period_end']))
        x=Decimal(str(r['actual_usd']))
        output.append({'accession':r['target_accession'],'issuer':r['cik'],'target_fiscal_slot':r['target_slot'],
                       'status':'exact_original_inline_match' if values=={x} else 'unverified_or_ambiguous_inline_context',
                       'original_url':ref['document_url'],'source_sha256':ref['payload_sha256']})
    return {'sample':output,'sample_counts':dict(Counter(x['status'] for x in output)),
            'distinct_validation_accessions_with_acquisition_tags':indicators[0],
            'distinct_validation_accessions_with_discontinued_operations_tags':indicators[1],
            'tag_basis':'Coverage diagnostic. A tag supplies no comparable pro forma adjustment or causal label.'}


def industry_key(code):
    if not code: return 'unknown'
    for limit,name in ((10,'agriculture'),(15,'mining'),(20,'construction'),(40,'manufacturing'),(50,'transport_communications_utilities'),
                       (52,'wholesale'),(60,'retail'),(68,'finance_insurance_real_estate'),(90,'services'),(100,'public_or_other')):
        if code<limit:return name
    return 'unknown'


def main():
    start=perf_counter(); app=load_settings(Path('config/settings.yaml')); p=app.data_dir/'reports/phase18'
    load=lambda n:json.loads((p/n).read_text()); a=load('audit.json'); res=load('results.json')
    assert res['audit_sha256']==sha(p/'audit.json') and a['dataset_sha256']==sha(p/'admitted.json')
    assert res['post_boundary_targets_read']==res['stock_return_outcomes_read']==0
    admitted=load('admitted.json'); boundary=datetime(2023,1,1,tzinfo=UTC)
    for rows in admitted.values():
        for r in rows:
            check_clock(r,boundary)
    rev=load('paired_revenue.json'); margin=load('paired_margin.json'); examples=rev+margin
    days=sorted({date.fromisoformat(r['issued_at'][:10]) for r in examples}); idx={d:i for i,d in enumerate(days)}
    dated,sources=dated_industry({r['cik'] for r in examples},days)
    dated_audit={}
    for name,rows in (('revenue',rev),('margin',margin)):
        groups=defaultdict(list)
        for i,r in enumerate(rows):
            history=dated.get(r['cik']); sic=history[idx[date.fromisoformat(r['issued_at'][:10])]] if history is not None else 0
            groups[industry_key(sic)].append(i)
        values={m:[r['predictions'][m] for r in rows] for m in rows[0]['predictions']}
        dated_audit[name]={k:{'n':len(ix),'issuer_count':len({rows[i]['cik'] for i in ix}),'scores':measures(rows,values,name,ix) if len(ix)>=20 else None} for k,ix in groups.items()}
        for f in res['targets'][name]['folds']:
            assert f['train_last_maturity']<quarter_open(f['quarter'])<=f['validation_first']
        assert measures(rows,values,name,list(range(len(rows))))==res['targets'][name]['metrics']
    originals=check_originals(app,rev)
    _,f=source_receipts(); old=verify_ledger()
    with Journal(app.data_dir/'event_intelligence/phase14') as j:
        journal={s:len(j.values(s)) for s in ('business_forecast','business_actual','business_guidance_correction','observation_registration')}
    reports=load('dossiers/six-companies/run.json')
    assert len(reports['dossiers'])==6 and reports['orders']==reports['paper_selections']==0
    result={'prior_research_digests_verified':f['prior_research_digests_verified'],'prior_trial_families_in_frozen_ledger':old['auditable_minimum_distinct_trial_families'],
            'phase16b_unchanged':sha(p.parent/'phase16b/scores.json')==load('registration.json')['phase16b_scores_sha256'],
            'maturity_rows_checked':sum(map(len,admitted.values())),'all_fold_clocks_and_paired_scores_verified':True,
            'source_originals':originals,'dated_industry':dated_audit,'industry_source_receipts':sources,
            'locally_recorded_journal_actions':journal,'collector':status()['managed_services'],
            'locked_outcome_rows_read':0,'stock_return_strategy_outcomes_read':0,'paid_llm_calls':0,'financial_cost_usd':0,
            'process_peak_rss_bytes':peak_rss_bytes(),'runtime_s':round(perf_counter()-start,3),
            'available_disk_bytes':shutil.disk_usage(p).free}
    save_json(p/'verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('dated_industry','industry_source_receipts','source_originals')},default=str,indent=2))


if __name__=='__main__':
    main()
