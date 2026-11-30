"""Bounded SEC original-document plan and reuse of the retained as-filed notes slices."""
from collections import defaultdict
from csv import DictReader
from dataclasses import asdict
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import TextIOWrapper
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit
from zipfile import ZipFile
from zoneinfo import ZoneInfo
import json
import re
import shutil

import duckdb

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.data.storage import Store
from alpha_engine.features.analogue_library import sha
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.insider.shadow import retain
from phase19_events import LOCK, START
from phase11_sec_budget import TransferCeiling

NY=ZoneInfo('America/New_York')
RPO=b'RevenueRemainingPerformanceObligation'
ACCESSION=re.compile(r'\d{10}-\d{2}-\d{6}')


def load(path):
    return json.loads(Path(path).read_text())


def sec_url(cik,acc,*,index=False):
    if not isinstance(cik,int) or cik<=0 or not ACCESSION.fullmatch(acc):
        raise ValueError('Invalid EDGAR original identifier')
    return f'https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace("-","")}/{acc}'+('-index.htm' if index else '.txt')


def clock(value):
    if not value:
        return None
    t=datetime.fromisoformat(str(value))
    return (t if t.tzinfo else t.replace(tzinfo=NY)).astimezone(UTC)


def collect_notes(data):
    facts=[]; pins=[]
    for path in sorted((data/'raw/phase5d_sec_notes').glob('*_notes.zip')):
        receipt=load(path.with_name(path.name.replace('_notes.zip','_receipt.json')))
        if path.stat().st_size!=receipt['bytes'] or sha(path)!=receipt['sha256']:
            raise ValueError('SEC notes archive does not match its downloaded receipt')
        with ZipFile(path) as z:
            with z.open('sub.tsv') as f:
                submissions={r['adsh']:r for r in DictReader(TextIOWrapper(f,encoding='utf-8',errors='replace'),delimiter='\t')
                             if r['form'] in ('10-K','10-Q','10-K/A','10-Q/A') and r['fy'].isdigit()
                             and r['fp'] in ('Q1','Q2','Q3','FY') and r['period'].isdigit() and r['cik'].isdigit() and r['accepted']}
            hits=[]
            with z.open('num.tsv') as f:
                header=f.readline().rstrip(b'\r\n').split(b'\t'); keys={k:header.index(k.encode()) for k in
                     ('adsh','tag','version','ddate','qtrs','uom','dimh','iprx','value','coreg')}
                for n,line in enumerate(f,2):
                    if b'\t'+RPO+b'\t' not in line:
                        continue
                    values=line.rstrip(b'\r\n').split(b'\t',16)
                    if len(values)<=max(keys.values()):
                        continue
                    row={k:values[i].decode(errors='replace') for k,i in keys.items()}
                    sub=submissions.get(row['adsh'])
                    if (not sub or not row['version'].startswith('us-gaap/') or row['ddate']!=sub['period'] or row['qtrs']!='0'
                        or row['uom']!='USD' or row['dimh']!='0x00000000' or row['coreg'] or row['iprx'] not in ('0','')):
                        continue
                    try:
                        v=Decimal(row['value']); at=clock(sub['accepted']); day=date.fromisoformat(sub['period'])
                    except (ValueError,InvalidOperation):
                        continue
                    if not v.is_finite() or v<0 or not date(2018,1,1)<=at.date()<LOCK or day>at.date():
                        continue
                    cik=int(sub['cik']); slot=int(sub['fy'])*4+({'Q1':0,'Q2':1,'Q3':2,'FY':3}[sub['fp']]); acc=row['adsh']
                    hits.append({'cik':cik,'accession':acc,'form':sub['form'],'issuer':sub['name'],'slot':slot,
                                 'period':day,'acceptance_at':at,'fact_usd':str(v),'taxonomy':row['version'],
                                 'source_url':sec_url(cik,acc,index=True),'zip_path':str(path),'zip_sha256':receipt['sha256'],
                                 'zip_url':receipt['url'],'member':'num.tsv','row_number':n,'dimension_hash':row['dimh']})
            facts.extend(hits)
            pins.append({'file':path.name,'sha256':receipt['sha256'],'periodic_submissions':len(submissions),'consolidated_rpo_rows':len(hits)})
    return facts,pins


def order(rows,seed):
    return sorted(rows,key=lambda x:sha256((seed+':'+x['accession']).encode()).digest())


def by_year(rows,limit,seed):
    result=[]
    for year in range(START.year,LOCK.year):
        found=set(); quarters=defaultdict(list)
        for r in order([x for x in rows if int(str(x['filed'])[:4])==year],seed):
            quarters[(int(str(r['filed'])[5:7])-1)//3].append(r)
        chosen=[]
        while any(quarters.values()) and len(chosen)<limit:
            for q in sorted(quarters):
                while quarters[q] and quarters[q][-1]['cik'] in found:
                    quarters[q].pop()
                if quarters[q] and len(chosen)<limit:
                    row=quarters[q].pop(); found.add(row['cik']); chosen.append(row)
        result.extend(chosen)
    return result


def make_plan(settings,p,local_exhibits,rpo_pairs):
    caps=p['acquisition']; seed=p['sample_seed']; data=settings.data_dir
    planned=[]; ownership_total=[]
    with Store(data,settings.batch_size,resources=settings.storage,read_only=True) as db:
        scan=db.query('''SELECT cik,accession,form,filed_date AS filed,acceptance_at,items,document_url FROM filings
            WHERE provider='sec' AND form IN ('8-K','8-K/A') AND filed_date>=? AND filed_date<? AND acceptance_at IS NOT NULL
            AND regexp_matches(coalesce(items,''),'(^|[^0-9])(1[.]01|2[.]02|7[.]01)([^0-9]|$)')''',[date(2018,7,1),LOCK])
    earnings=defaultdict(list); commercial=[]
    for r in scan:
        tags=set(re.findall(r'(?<!\d)\d\.\d{2}(?!\d)',r['items']))
        if r['form']=='8-K' and tags&{'2.02'}:
            earnings[r['cik']].append(r)
        if '1.01' in tags and r['filed']>=START:
            commercial.append(r)
    candidates=[]
    for cik,rows in earnings.items():
        rows.sort(key=lambda r:r['acceptance_at'])
        for i,r in enumerate(rows):
            if r['filed']<START:
                continue
            earlier=next((a for a in reversed(rows[max(0,i-9):i]) if 62<=(r['filed']-a['filed']).days<=120),None)
            if earlier:
                candidates.append({**r,'prior':earlier})
    def submit(r,kind):
        return {**r,'family':kind,'url':sec_url(r['cik'],r['accession'])}
    planned_guidance=[]
    # First hydrate prior earnings for retained exhibits, then evenly sample other original pairs.
    for year in range(START.year,LOCK.year):
        batch=[r for r in candidates if r['filed'].year==year]
        known=[r for r in batch if r['accession'] in local_exhibits or r['prior']['accession'] in local_exhibits]
        prefix=by_year(known,min(5,caps['guidance_bundle_pairs_per_year']),seed+':known')
        ciks={r['cik'] for r in prefix}
        extra=by_year([r for r in batch if r['cik'] not in ciks],caps['guidance_bundle_pairs_per_year']-len(prefix),seed+':guidance')
        planned_guidance.extend(prefix+extra)
    for r in planned_guidance:
        for a in (r,r['prior']):
            if a['accession'] not in local_exhibits:
                planned.append(submit({k:v for k,v in a.items() if k!='prior'},'earnings_bundle'))
    for r in by_year(commercial,caps['commercial_bundles_per_year'],seed+':commercial'):
        planned.append(submit(r,'commercial_bundle'))
    own=data/'event_intelligence/insider.duckdb'
    with duckdb.connect(str(own),read_only=True,config={'threads':1,'memory_limit':'384MiB'}) as con:
        cursor=con.execute('''SELECT DISTINCT f.issuer_cik AS cik,f.accession,f.form,f.filing_date AS filed,f.issuer_name AS issuer
           FROM filings f JOIN transactions t USING(source_id,accession) JOIN sources s USING(source_id)
           WHERE s.kind='archive' AND f.form='4' AND f.filing_date>=? AND f.filing_date<? AND t.transaction_code='P'
            AND t.acquisition_disposition='A' AND NOT t.derivative AND t.direct_indirect='D' AND t.value>0
            AND t.classification='verified_open_market_purchase' ''',[START,LOCK])
        ownership_total=[dict(zip((x[0] for x in cursor.description),r,strict=True)) for r in cursor.fetchall()]
    for r in by_year(ownership_total,caps['ownership_bundles_per_year'],seed+':ownership'):
        planned.append(submit(r,'ownership_bundle'))
    # Reserve a few original cross-checks for the strongest structured event route.
    picked=by_year([x for x in rpo_pairs if x['status']=='source_verified' and x['positive']],1,seed+':periodic')[:caps['periodic_verification_pairs_total']]
    for row in picked:
        for a in (row['current'],row['prior']):
            planned.append(submit({'cik':a['cik'],'accession':a['accession'],'form':a['form'],'filed':str(a['acceptance_at'])[:10]},'periodic_crosscheck'))
    unique={}
    for r in planned:
        u=r['url']; first=unique.setdefault(u,{**r,'families':[]}); first['families'].append(r['family'])
    if len(unique)>caps['maximum_requests']:
        raise ValueError('Plan exceeds the preregistered request count')
    return {'requests':list(unique.values()),'guidance_locator_pairs':len(candidates),'guidance_pairs_selected':len(planned_guidance),
            'original_commercial_locators_including_amendments':len(commercial),'explicit_bulk_purchase_locators':len(ownership_total),
            'rpo_original_crosscheck_pairs':len(picked),'sample':'fixed hash and year/quarter stratification, convenience source cohorts'}


class NoStorageCache(DiskCache):
    def put(self, key, retrieved_at, body):
        pass


def capture(root,plan,p,settings):
    start=perf_counter(); rules=p['acquisition']; raw=root/'payloads'; raw.mkdir(exist_ok=True)
    budget=RequestBudget(min(rules['requests_per_second'],settings.sec_requests_per_second),rules['maximum_requests'])
    limit=TransferCeiling(root/'sec-transfer.jsonl',ceiling=rules['maximum_bodies_bytes_including_failures'],max_body=rules['response_limit_bytes'])
    client=HttpClient('phase19_edgar_original',sec_contact('.env'),HttpSettings(attempts=1,timeout=15),budget,
                      NoStorageCache(raw,0,budget),refresh=True,max_bytes=rules['response_limit_bytes'])
    out=[]; stop=None
    for row in plan['requests']:
        url=row['url']; u=urlsplit(url)
        if u.hostname!='www.sec.gov' or u.scheme!='https' or url!=sec_url(row['cik'],row['accession']):
            raise ValueError('Use only planned official submission URLs')
        if shutil.disk_usage(root).free<21*2**30:
            stop='disk_reserve';break
        reservation=limit.reserve()
        if not reservation:
            stop='transfer_reserve';break
        count=budget.counters.download_bytes
        try:
            body,src=client.get(url)
            limit.settle_success(reservation,len(body))
            retain(raw,body,src.payload_sha256)
            out.append({**row,'status':'observed','source':{'url':url,'kind':'submission','bytes':len(body),
                       'sha256':src.payload_sha256,'observed_at':src.retrieved_at}})
        except ProviderError as e:
            out.append({**row,'status':e.code})
            # A failed body may be partial. Its full durable reservation is retained.
            if e.stop or e.code=='connection':
                stop=e.code; break
        if sum(f.stat().st_size for f in root.rglob('*') if f.is_file())>400_000_000:
            stop='bounded_storage';break
    return {'rows':out,'stop_reason':stop,'network':asdict(budget.counters),'runtime_s':round(perf_counter()-start,3),
            'peak_rss_bytes':peak_rss_bytes()}
