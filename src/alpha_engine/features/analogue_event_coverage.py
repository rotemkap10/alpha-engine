"""Outcome-blind readiness audit of retained original SEC documents and metadata."""
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import gzip
import json
import re

import duckdb

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.disclosures.catalyst_metrics import guidance_prose, operation_figures, operating_totals, outlook_figures, paired_guidance_table
from alpha_engine.disclosures.multi_workflow import guidance, operations
from alpha_engine.insider.text_compare import FilingParser
from .analogue_evidence import original_purchases
from .research_universe import LOCK

BEGIN=date(2020,1,1)


def manifest(path):
    with path.open() as file:
        for line in file:
            yield json.loads(line)


def scoped(value):
    return value and BEGIN.isoformat()<=value[:10]<LOCK.isoformat()


def metadata(settings):
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as db:
        rows=db.db.execute('''SELECT cik,accession,extract(year FROM filed_date),items,acceptance_at,document_url
             FROM filings WHERE provider='sec' AND form IN ('8-K','8-K/A') AND filed_date>=? AND filed_date<?''',[BEGIN,LOCK]).fetchall()
    summary={}
    for name,kinds in (('commercial_item_1_01',{'1.01'}),('guidance_or_operating_locator',{'2.02','7.01','8.01'})):
        tagged=[r for r in rows if kinds.intersection(re.findall(r'(?<!\d)[1-9]\.\d{2}(?!\d)',r[3] or ''))]
        summary[name]={'filings':len(tagged),'issuers':len({r[0] for r in tagged}),'by_year':dict(sorted(Counter(r[2] for r in tagged).items())),
                       'with_acceptance_proxy':sum(r[4] is not None for r in tagged),'with_document_url':sum(bool(r[5]) for r in tagged)}
    return {'stored_8k_and_amendment_filings':len(rows),**summary},rows


def earnings_receipts(data):
    root=data/'reports/phase3d_pead_v1'
    rows={}
    for entry in manifest(root/'timing_evidence.jsonl'):
        source=entry['archive_receipts']; clock=entry['item_acceptance_at']; day=entry['index_filing_day']
        if not entry['archive_verified'] or not scoped(clock or day):
            continue
        if source.get('exhibit'):
            x=source['exhibit']
            rows[entry['cik'],source['candidate_accession']]={'cik':entry['cik'],'accession':source['candidate_accession'],
                 'acceptance_at':clock,'source_url':x['source_url'],'sha256':x['payload_sha256'],'path':root/x['file'],
                 'form':'8-K linked release exhibit'}
    return rows


def periodic_receipts(data):
    rows={}
    for phase,name in (('phase9','text_capture.jsonl'),('phase11','sec_requests.jsonl')):
        for x in manifest(data/'reports'/phase/name):
            if x.get('status')!='observed' or not scoped(x.get('acceptance_at')) or x['form'] not in ('10-K','10-Q'):
                continue
            directory='phase9_text' if phase=='phase9' else 'phase11'
            path=data/'raw'/directory/x['file']
            if path.is_file():
                rows[x['cik'],x['accession']]={'cik':x['cik'],'accession':x['accession'],'acceptance_at':x['acceptance_at'],
                                              'source_url':x['document_url'],'sha256':x['payload_sha256'],'path':path,'form':x['form']}
    return rows


def document_evidence(row):
    p=row['path']
    opener=gzip.open if p.suffix=='.gz' else open
    limit=12*1024**2
    with opener(p,'rb') as file:
        raw=file.read(limit+1)
    if len(raw)>limit:
        return None
    if sha256(raw).hexdigest()!=row['sha256']:
        raise ValueError('A retained SEC original does not match its receipt')
    text=raw.decode('utf-8',errors='replace')
    release=row['form'].startswith('8-K')
    doc={'sha256':row['sha256'],'url':row['source_url'],'offset':0,'document':p.name,'text':text,
         'document_type':'EX-99' if release else row['form']}
    blocks=FilingParser(text).blocks
    figures,locators=outlook_figures(doc,blocks) if release else ([],[])
    pairs=paired_guidance_table(doc,blocks)+guidance_prose(doc,blocks) if release else []
    ops=operation_figures(doc,blocks)+operating_totals(doc,blocks)
    a=guidance({'pairs':pairs,'figures':figures,'locators':locators},[]) if release else None
    b=operations({'operations':[x for x in ops if x['metric']=='backlog']},[])
    return {'guidance':a,'backlog':b}


def ownership(settings):
    data=settings.data_dir
    with duckdb.connect(str(data/'event_intelligence/insider.duckdb'),read_only=True,config={'threads':1,'memory_limit':'384MiB'}) as db:
        kinds=db.execute('''SELECT s.kind,extract(year FROM f.filing_date),count(DISTINCT f.accession),count(DISTINCT f.issuer_cik),
              count(DISTINCT CASE WHEN f.acceptance_at IS NOT NULL THEN f.accession END),
              count(DISTINCT CASE WHEN f.dissemination_at IS NOT NULL THEN f.accession END)
              FROM filings f JOIN sources s USING(source_id) WHERE f.form IN ('4','4/A') AND f.filing_date>=? AND f.filing_date<?
              GROUP BY 1,2 ORDER BY 1,2''',[BEGIN,LOCK]).fetchall()
        locators=db.execute('''SELECT s.kind,count(DISTINCT f.accession),count(DISTINCT f.issuer_cik)
            FROM filings f JOIN sources s USING(source_id) JOIN transactions t USING(source_id,accession)
            WHERE f.form='4' AND f.filing_date>=? AND f.filing_date<? AND t.transaction_code='P'
            AND t.acquisition_disposition='A' AND NOT t.derivative AND t.direct_indirect='D' AND t.value>0 GROUP BY 1''',[BEGIN,LOCK]).fetchall()
        original_issuers={r[0] for r in db.execute('''SELECT DISTINCT f.issuer_cik FROM filings f JOIN sources s USING(source_id)
           WHERE s.kind='historical_original' AND f.filing_date>=? AND f.filing_date<? AND f.form='4' ''',[BEGIN,LOCK]).fetchall()}
        original_candidates=db.execute('''SELECT count(DISTINCT f.accession) FROM filings f JOIN sources s USING(source_id)
          WHERE s.kind='historical_original' AND f.filing_date>=? AND f.filing_date<? AND f.form='4' ''',[BEGIN,LOCK]).fetchone()[0]
    checked,n=original_purchases(settings,original_issuers)
    originals=[r for group in checked.values() for r in group if BEGIN<=r['acceptance_at'].date()<LOCK]
    return {'filings_by_source_kind_and_year':[dict(zip(('source_kind','year','accessions','issuers','acceptance_clock','dissemination_clock'),r,strict=True)) for r in kinds],
            'direct_code_p_positive_value_locators':[dict(zip(('source_kind','accessions','issuers'),r,strict=True)) for r in locators],
            'in_period_original_form4_accessions':original_candidates,'in_period_original_form4_issuers':len(original_issuers),
            'original_purchase_candidates_reparsed_pre2023':n,'original_verified_open_market_in_period':len({r['accession'] for r in originals}),
            'verified_source_examples':originals[:8],'clock_basis':'Historical original acceptance proxy; bulk Code P also covers private purchases'}


def audit_sources(settings):
    start=perf_counter(); data=settings.data_dir
    meta,filings=metadata(settings)
    earnings=earnings_receipts(data); periodic=periodic_receipts(data)
    sample=[]
    for year in (2020,2021,2022):
        candidates=[r for r in periodic.values() if r['acceptance_at'].startswith(str(year))]
        sample.extend(sorted(candidates,key=lambda r:sha256(('phase16b:'+r['accession']).encode()).digest())[:12])
    outcomes=defaultdict(Counter); examples=defaultdict(list)
    for row in [*earnings.values(),*sample]:
        parsed=document_evidence(row)
        if parsed is None:
            outcomes['files']['over_12_MiB']+=1
            continue
        outcomes['files'][row['form']]+=1
        for family,item in parsed.items():
            if family=='guidance' and not row['form'].startswith('8-K'):
                continue
            status=item['status'] if item else 'no_comparable_signal_extracted'
            outcomes[family][status]+=1
            if item and status=='research_worthy':
                examples[family].append({'cik':row['cik'],'accession':row['accession'],'acceptance_at':row['acceptance_at'],
                      'source_url':row['source_url'],'sha256':row['sha256'],'comparisons':item['observations'][:3],
                      'source_spans':[{k:e[k] for k in ('url','sha256','start','end')} for e in item['evidence'][:6]]})
    item_101={(r[0],r[1]) for r in filings if re.search(r'(?<!\d)1\.01(?!\d)',r[3] or '')}
    return {'start':BEGIN,'end_exclusive':LOCK,'price_or_outcome_rows_read':0,'historical_sec_metadata':meta,
            'retained_archives':{'linked_earnings_original_exhibits':len(earnings),'linked_earnings_issuers':len({k[0] for k in earnings}),
               'periodic_originals_available':len(periodic),'periodic_original_issuers':len({k[0] for k in periodic}),
               'periodic_originals_sampled':len(sample),'item_1_01_locators_with_a_linked_earnings_exhibit':len(item_101&earnings.keys()),
               'primary_item_1_01_documents_in_examined_earnings_and_periodic_receipts':0},
            'deterministic_parser_coverage':{k:dict(v) for k,v in outcomes.items()},'source_verified_comparison_examples':dict(examples),
            'insider':ownership(settings),'estimated_label_population_completeness':'not established; event receipt selection is purposive',
            'runtime_s':round(perf_counter()-start,3),'peak_rss_bytes':peak_rss_bytes()}
