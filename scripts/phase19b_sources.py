"""Local filing inventory, RPO locators and resumable, bounded SEC retrieval."""
from collections import defaultdict
from dataclasses import asdict
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit
import gzip
import json
import re
import shutil

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import HttpClient, ProviderError, RequestBudget
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.insider.shadow import retain
from phase11_sec_budget import TransferCeiling
from phase19_events import LOCK, at
from phase19_sources import ACCESSION, NoStorageCache, load

CEILING = 220_000_000
RETAINED = 500_000_000
BODY = 4 * 1024**2
MAX_DOCS = 180
SEED = 'phase19b-rpo-originals-2026-11-28-v1'


def original_url(url,cik,accession):
    if not url or not ACCESSION.fullmatch(accession):
        return False
    parsed=urlsplit(url)
    prefix=f'/Archives/edgar/data/{cik}/{accession.replace("-", "")}/'
    return (parsed.scheme=='https' and parsed.netloc=='www.sec.gov' and not (parsed.query or parsed.fragment)
            and parsed.path.startswith(prefix) and re.fullmatch(r'[A-Za-z0-9_.-]+\.html?',parsed.path[len(prefix):])
            and not re.search(r'(?:-index|_index)\.html?$',parsed.path,re.I))


def local_originals(data):
    reports=data/'reports'
    inventory={}
    def admit(x,archive):
        clock=x.get('acceptance_at')
        if not clock or not date(2018,1,1)<=at(clock).date()<LOCK or x.get('status')!='observed':
            return
        if x['form'] not in ('10-Q','10-K') or not original_url(x['document_url'],x['cik'],x['accession']):
            return
        digest=x['payload_sha256']; path=data/'raw'/x.get('archive',archive)/(digest+'.gz')
        if not re.fullmatch(r'[a-f0-9]{64}',digest) or not path.is_file():
            return
        proof={'cik':x['cik'],'accession':x['accession'],'form':x['form'],'acceptance_at':clock,
               'source_url':x['document_url'],'sha256':digest,'path':path}
        key=(x['cik'],x['accession'])
        if key not in inventory:
            inventory[key]=proof
    for filename,cache in (('phase9/text_capture.jsonl','phase9_text'),('phase11/sec_requests.jsonl','phase11')):
        with (reports/filename).open() as file:
            for line in file:
                admit(json.loads(line),cache)
    for path in [reports/'phase4d/text_sources.json',reports/'phase4e/text_sources.json',
                 *sorted((reports/'phase6b').rglob('text_sources.json'))]:
        for x in load(path)['sources'].values():
            admit(x,'phase4d_text')
    return inventory


def locators(settings):
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as db:
        amounts=db.query('''SELECT d.cik,d.accession,d.form,d.period_end,d.acceptance_at,d.document_url,
               min(try_cast(f.value_raw AS DECIMAL(38,8))) AS amount,
               coalesce(max(c.fiscal_year*4+c.fiscal_quarter-1),
                   CASE WHEN count(DISTINCT (f.fiscal_year,f.fiscal_period))=1 AND min(f.fiscal_year) BETWEEN 2017 AND 2023
                   THEN min(f.fiscal_year)*4+CASE min(f.fiscal_period) WHEN 'Q1' THEN 0 WHEN 'Q2' THEN 1 WHEN 'Q3' THEN 2 WHEN 'FY' THEN 3 END END) AS slot
            FROM fundamental_facts f JOIN filings d USING(cik,accession,provider)
            LEFT JOIN sec_fiscal_calendar_v1 c ON c.cik=d.cik AND c.calendar_accession=d.accession AND c.period_end=d.period_end
            WHERE f.provider='sec' AND f.taxonomy='us-gaap' AND f.concept='RevenueRemainingPerformanceObligation'
              AND f.unit='USD' AND f.period_start IS NULL AND f.period_end=d.period_end AND f.payload_sha256 IS NOT NULL
              AND d.form IN ('10-K','10-Q') AND d.acceptance_at>=? AND d.acceptance_at<? AND d.payload_sha256 IS NOT NULL
            GROUP BY ALL HAVING count(DISTINCT try_cast(f.value_raw AS DECIMAL(38,8)))=1 AND min(try_cast(f.value_raw AS DECIMAL(38,8)))>=0
            ORDER BY d.cik,d.acceptance_at,d.accession''',[date(2018,1,1),LOCK])
    groups=defaultdict(list)
    for x in amounts:
        slot=x['slot']
        if (slot is not None and (slot%4==3)==(x['form']=='10-K')
            and original_url(x['document_url'],x['cik'],x['accession'])):
            groups[x['cik'],slot].append(x)
    first={}
    for key,rows in groups.items():
        if len(rows)==1:
            first[key]=rows[0]
    return first


def candidates(facts,known,baseline_ids,policy):
    from phase19_events import event

    rows=[]
    floor=Decimal(str(policy['positive_business_acceleration_minimum']))
    for key,cur in sorted(facts.items()):
        if at(cur['acceptance_at']).year<2019:
            continue
        prior=facts.get((key[0],key[1]-4))
        if not prior or prior['amount']<policy['minimum_rpo_denominator_usd']:
            continue
        if not (330<=(cur['period_end']-prior['period_end']).days<=400 and prior['acceptance_at']<cur['acceptance_at']):
            continue
        growth=cur['amount']/prior['amount']-1
        if growth<floor:
            continue
        evt=event('acceleration','rpo',cur['cik'],cur['accession'],cur['acceptance_at'],'source_verified','locator_projection_only',
                  positive=True,magnitude=float(growth),business_scale=float(cur['amount']),prior_known=True)
        if evt['id'] in baseline_ids:
            continue
        missing=[x for x in (cur,prior) if x['accession'] not in known]
        if missing:
            rows.append((evt,missing))
    return rows


def collect(root,plan,settings):
    start=perf_counter()
    raw=root/'payloads'; raw.mkdir(exist_ok=True)
    checkpoint=root/'capture.json'; transfer=root/'sec-transfer.jsonl'
    captured=load(checkpoint) if checkpoint.exists() else {'attempts':{},'runs':[],'stop_reason':None}
    if captured['stop_reason'] in ('access_restricted','throttled','provider_backoff','complete','transfer_reserve'):
        return captured
    budget=RequestBudget(min(2,settings.sec_requests_per_second),MAX_DOCS)
    limit=TransferCeiling(transfer,ceiling=CEILING,max_body=BODY)
    client=HttpClient('phase19b_sec_primary',sec_contact('.env'),HttpSettings(attempts=1,timeout=15),budget,
                      NoStorageCache(raw,0,budget),refresh=True,max_bytes=BODY)
    stop='complete'
    for x in plan:
        url=x['document_url']
        if not original_url(url,x['cik'],x['accession']):
            raise ValueError('Invalid sealed primary filing URL')
        if url in captured['attempts']:
            continue
        if shutil.disk_usage(root).free<21*2**30:
            stop='disk_reserve'
            break
        if sum(f.stat().st_size for f in root.rglob('*') if f.is_file())>RETAINED-24_000_000-BODY:
            stop='retained_reserve'
            break
        slot=limit.reserve()
        if not slot:
            stop='transfer_reserve'
            break
        result={**x,'reservation_id':slot,'status':'interrupted_reserved'}
        captured['attempts'][url]=result
        save_json(checkpoint,captured)
        try:
            body,src=client.get(url)
            limit.settle_success(slot,len(body))
            path=retain(raw,body,src.payload_sha256)
            result.update(status='observed',path=str(path),sha256=src.payload_sha256,body_bytes=len(body),retrieved_at=src.retrieved_at)
        except ProviderError as error:
            result['status']=error.code
            if error.stop or error.code=='connection':
                stop=error.code
                break
        finally:
            save_json(checkpoint,captured)
    captured['runs'].append({'network':asdict(budget.counters),'runtime_s':round(perf_counter()-start,3),'peak_rss_bytes':peak_rss_bytes()})
    captured['stop_reason']=stop
    save_json(checkpoint,captured)
    return captured


def acquired_receipts(captured):
    found={}
    for x in captured['attempts'].values():
        if x['status']!='observed':
            continue
        path=Path(x['path'])
        with gzip.open(path,'rb') as f:
            raw=f.read(BODY+1)
        if len(raw)!=x['body_bytes'] or sha256(raw).hexdigest()!=x['sha256']:
            raise ValueError('SEC original does not match its capture receipt')
        found[x['cik'],x['accession']]={**x,'path':path,'source_url':x['document_url']}
    return found
