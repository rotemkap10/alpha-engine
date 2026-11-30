"""Bounded EDGAR Latest Filings discovery and a separate preliminary evidence queue."""
from collections import Counter
from dataclasses import asdict
from datetime import UTC, date, datetime, time, timedelta
from email.utils import parsedate_to_datetime
from hashlib import sha256
from time import perf_counter
from urllib.parse import urlencode, urlsplit
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo
import json
import re
import sqlite3

import exchange_calendars
from pandas.tseries.holiday import USFederalHolidayCalendar

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.earnings_pilot import FilingHTML, sec_contact
from alpha_engine.insider.ledger import database
from alpha_engine.insider.operations import publish
from alpha_engine.insider.ownership_xml import header_value, ingest_live, parse_original
from alpha_engine.insider.rules import NY
from alpha_engine.insider.shadow import ATOM, document_reference, retain
from . import business_state, evidence_completion, multi_workflow
from .agreements import checked
from .capture import BODY_LIMIT, ITEM, cover_url, supplemental_links
from .catalyst_insiders import discover_insiders
from .context import Context
from .economic_intelligence import assess_business, report_lines
from .journal import Journal
from .multi_capture import FORMS, PERIODIC
from .prospective_hybrid import valuation_view

ISRAEL = ZoneInfo('Asia/Jerusalem')
FEED = 'https://www.sec.gov/cgi-bin/browse-edgar'
OWNERSHIP = {'4', '4/A'}
FEEDS = ('8-K', '8-K/A', '10-K', '10-Q', '4', '4/A')
PAGE_SIZE = 100
MAX_PAGES = 2
MAX_DOCUMENTS = 6
MAX_REQUESTS = 24
MAX_BYTES = 64 * 1024**2
MAX_ORIGINAL_TRIES = 3
HANDOFF_LIMIT = 128
CURSOR = 'event_intelligence/phase32/discovery.sqlite3'
SCHEMA = '''
CREATE TABLE IF NOT EXISTS filings (
    accession TEXT PRIMARY KEY, form TEXT NOT NULL, discovered_at TEXT NOT NULL,
    metadata TEXT NOT NULL, tries INTEGER NOT NULL DEFAULT 0, retry_at TEXT,
    status TEXT NOT NULL DEFAULT 'queued', examined_at TEXT, original TEXT, finding TEXT
);
CREATE TABLE IF NOT EXISTS feeds (
    form TEXT PRIMARY KEY, covered_at TEXT, last_gap TEXT
);
CREATE TABLE IF NOT EXISTS scans (slot TEXT PRIMARY KEY, status TEXT NOT NULL, receipt TEXT);
CREATE TABLE IF NOT EXISTS throttle (id INTEGER PRIMARY KEY CHECK(id=1), until_at TEXT, code TEXT, failures INTEGER);
'''


def clock(value):
    return datetime.fromisoformat(str(value)).astimezone(UTC)


def iso(value):
    return value.astimezone(UTC).isoformat()


def window(now):
    local = now.astimezone(NY)
    day = local.date()
    holidays = USFederalHolidayCalendar().holidays(start=day, end=day)
    return local.weekday() < 5 and len(holidays) == 0 and time(6) <= local.time() < time(22, 15)


def slot(now):
    return now.replace(minute=now.minute//15*15, second=0, microsecond=0)


def parse_feed(body, form, observed):
    """Return accession metadata alongside the page size and any invalid entry count."""
    if re.search(rb'<!DOCTYPE|<!ENTITY', body, re.I):
        raise ValueError('Unsafe EDGAR feed XML')
    root = ET.fromstring(body)
    if root.tag != f"{{{ATOM['a']}}}feed":
        raise ValueError('Expected SEC Latest Filings Atom XML')
    entries = root.findall('a:entry', ATOM)
    matches = []
    malformed = 0
    page_clocks = []
    for entry in entries:
        try:
            category = entry.find('a:category', ATOM)
            form_in_feed = category.get('term') if category is not None else None
            updated = datetime.fromisoformat(entry.findtext('a:updated', namespaces=ATOM) or '')
            if updated.utcoffset() is None or updated > observed:
                raise ValueError('Missing or future provider timestamp')
            page_clocks.append(updated)
            if form_in_feed != form:
                continue
            link = entry.find('a:link', ATOM)
            accession, url = document_reference(link.get('href', '') if link is not None else '')
        except (TypeError, ValueError):
            malformed += 1
            continue
        title = entry.findtext('a:title', namespaces=ATOM) or ''
        detail = entry.findtext('a:summary', namespaces=ATOM) or ''
        filed = re.search(r'Filing Date:\s*(\d{4}-\d{2}-\d{2})', detail, re.I)
        matches.append({'accession': accession, 'form': form, 'submission_url': url,
                        'name': re.sub(r'\s+\(\d+\)(?:\s+\([^)]+\))?\s*$', '', title.split(' - ',1)[-1]),
                        'issuer_link':title.endswith('(Issuer)'), 'cik': int(urlsplit(url).path.split('/')[4]),
                        'atom_updated_at': iso(updated), 'feed_filing_date': filed[1] if filed else None,
                        'discovery_at': iso(observed)})
    matches.sort(key=lambda r:not r['issuer_link'])
    return matches, len(entries), malformed, min(page_clocks,default=None)


def pull_feed(get, db, form, activation, retain_page=None):
    old = db.execute('SELECT covered_at,last_gap FROM feeds WHERE form=?',[form]).fetchone()
    boundary = clock(old[0]) if old and old[0] else activation
    retrieved = []
    outstanding = 'pagination_budget'
    new = 0
    duplicates = 0
    for page in range(MAX_PAGES):
        owner = 'only' if form in OWNERSHIP else 'exclude'
        query = urlencode({'action':'getcurrent','type':form,'owner':owner,
                           'count':PAGE_SIZE,'start':page*PAGE_SIZE,'output':'atom'})
        body, proof = get(f'{FEED}?{query}')
        observed = clock(proof['observed_at'])
        rows, length, malformed, oldest = parse_feed(body,form,observed)
        if any(r['sha256']==proof['sha256'] for r in retrieved):
            outstanding = 'repeated_feed_page'
            break
        retrieved.append(proof)
        page_new=0
        for row in rows:
            # Overlap keeps records published later with an older provider timestamp.
            if clock(row['atom_updated_at']) < activation:
                continue
            row['feed_receipt'] = proof
            result = db.execute('INSERT OR IGNORE INTO filings(accession,form,discovered_at,metadata) VALUES (?,?,?,?)',
                                [row['accession'],form,row['discovery_at'],json.dumps(row)])
            page_new += result.rowcount
            duplicates += 1-result.rowcount
        new+=page_new
        if page_new and retain_page:
            retain_page(body,proof['sha256'])
        if malformed:
            outstanding = 'invalid_feed_metadata'
            break
        if length<PAGE_SIZE or (oldest is not None and oldest<=boundary):
            outstanding = None
            break
    # Later overlap does not certify an earlier capped interval.
    latest_gap=iso(clock(retrieved[0]['observed_at'])) if outstanding else old[1] if old else None
    covered=iso(clock(retrieved[0]['observed_at'])) if retrieved else old[0] if old else None
    db.execute('INSERT OR REPLACE INTO feeds VALUES (?,?,?)',[form,covered,latest_gap])
    return {'new':new,'duplicates':duplicates,'receipts':retrieved,'gap':outstanding,'last_recorded_gap':latest_gap}


def pause(code, error, now, failures):
    if code == 'access_restricted':
        return None
    duration = timedelta(hours=24) if code in {'throttled','provider_backoff'} else timedelta(minutes=min(120,30*2**min(failures-1,2)))
    retry_at = now+duration
    if header := re.search(r'Retry-After:\s*([^\)]+)', str(error)):
        try:
            value=header[1].strip()
            explicit=now+timedelta(seconds=int(value)) if value.isdecimal() else parsedate_to_datetime(value)
            retry_at=max(retry_at,explicit)
        except (TypeError, ValueError, OverflowError):
            pass
    return iso(retry_at)


def archive_source(source_root, get, url, kind):
    receipts=source_root/'receipts'
    path=receipts/f'{sha256(url.encode()).hexdigest()}.json'
    if path.is_file():
        proof=json.loads(path.read_bytes())
        if proof['url']!=url:
            raise ValueError('Invalid retained SEC URL')
        return checked(source_root,proof),{**proof,'kind':kind}
    body,proof=get(url)
    retain(source_root/'payloads',body,proof['sha256'])
    save_json(path,proof)
    return body.decode('utf-8',errors='replace'),{**proof,'kind':kind}


def issuer_original(root, get, item):
    url=item['submission_url']
    refs=[]
    try:
        text,proof=archive_source(root,get,url,'submission')
        refs.append(proof)
        raw=header_value(text.split('<DOCUMENT>',1)[0],'FILED AS OF DATE')
        filed=date.fromisoformat(raw).isoformat() if raw else item['feed_filing_date']
    except ProviderError as error:
        if error.code!='payload_too_large':
            raise
        cover=cover_url(url)
        html,proof=archive_source(root,get,cover,'filing_index')
        refs.append(proof)
        flat=' '.join(FilingHTML(html).text)
        date_match=re.search(r'\bFiling Date\s+(\d{4}-\d{2}-\d{2})\b',flat,re.I)
        filed=date_match[1] if date_match else item['feed_filing_date']
        preferred='EX-10' if ITEM.search(flat) else 'EX-99'
        for kind,name,link in supplemental_links(cover,html.encode(),primary_forms=FORMS|PERIODIC,preferred_exhibit=preferred):
            _, proof=archive_source(root,get,link,kind)
            refs.append({**proof,'name':name})
    if not filed:
        raise ValueError('Missing official filing date')
    return {**item,'filed':filed,'archive':'phase15','sources':refs,'status':'incremental_original',
            'sample_stratum':'public_latest_filings'}


def ownership_original(settings, get, item):
    accession=item['accession']; now=datetime.now(UTC)
    ledger=settings.data_dir/'event_intelligence/insider.duckdb'
    if ledger.is_file():
        with database(ledger,settings.storage,read_only=True) as db:
            retained=db.execute("""SELECT f.filing_date FROM filings f JOIN sources s USING(source_id)
                                 WHERE f.accession=? AND s.kind='live' AND s.retrieved_at<=? LIMIT 1""",[accession,now]).fetchone()
            if retained:
                return {**item,'filed':retained[0].isoformat()}
    raw,proof=get(item['submission_url'])
    filing,owners,notes,transactions=parse_original(raw,accession)
    if filing['form']!=item['form'] or not filing['filing_date'] or not filing['acceptance_at']:
        raise ValueError('Ownership original clock or form missing')
    root=settings.data_dir/'raw/sec_insider_live'
    root.mkdir(parents=True,exist_ok=True)
    path=retain(root,raw,proof['sha256'])
    with database(ledger,settings.storage) as db:
        ingest_live(db,filing,owners,notes,transactions,sha=proof['sha256'],path=path,
                    url=proof['url'],seen=clock(proof['observed_at']))
    return {**item,'filed':filing['filing_date'].isoformat()}


class PreviewContext(Context):
    def market(self, identity, acceptance, **kwargs):
        result=super().market(identity,acceptance,alpaca_only=True,include_industry=False,include_lineage=True,**kwargs)
        sources=result.pop('input_lineage',[])
        result['latest_price_retrieved_at']=next((r['retrieved_at'] for r in reversed(sources)
                                                 if r['leg']=='asset' and r['session']==result['latest_session']),None)
        return result


def retained_comparatives(root, cutoff):
    """Reuse original comparisons already retained by daily capture."""
    by_company={}
    for path in sorted(root.glob('capture-*.json'),reverse=True)[:10]:
        receipt=json.loads(path.read_bytes())
        for row in receipt.get('baseline_rows',[]):
            if row.get('sources') and all(clock(s['observed_at'])<=cutoff for s in row['sources']):
                key=row['cik']
                by_company.setdefault(key,{})[row['accession'],row.get('baseline_purpose')]=row
    return by_company


def preview(settings, root, originals, cutoff, config):
    """Reuse existing detectors and economic calculations without freezing a research arm."""
    with Journal(settings.data_dir/'event_intelligence/phase14') as journal:
        earlier=journal.values('candidate')
    known={r['event_id'] for r in earlier}
    prior=[r for r in earlier if r.get('economic_fingerprint')]
    ownership=[r for r in originals if r['form'] in OWNERSHIP]
    insiders,audit=discover_insiders(settings,cutoff,[],[],supplemental=ownership)
    events={}
    comparative=retained_comparatives(root,cutoff)
    verified=set(a for a,status in audit.get('coverage_by_accession',{}).items() if status=='ownership_examined')
    with PreviewContext(settings,cutoff) as ctx:
        for row in originals:
            if row['form'] in OWNERSHIP:
                continue
            try:
                data=multi_workflow.earnings(row,root)
            except (ValueError,OSError):
                continue
            if not data or not data['document_available'] or not data['acceptance_at'] or data['acceptance_at']>cutoff:
                continue
            verified.add(row['accession'])
            baselines=[]
            for comparative_row in comparative.get(row['cik'],{}).values():
                try:
                    baseline=multi_workflow.earnings(comparative_row,root)
                except (ValueError,OSError):
                    continue
                if baseline and baseline['acceptance_at']:
                    elapsed=data['acceptance_at']-baseline['acceptance_at']
                    purpose=comparative_row.get('baseline_purpose')
                    if (purpose=='guidance' and timedelta(0)<elapsed<=timedelta(days=150) or
                        purpose=='operations' and timedelta(days=330)<=elapsed<=timedelta(days=400)):
                        baselines.append({**baseline,'archive':comparative_row['archive'],'baseline_purpose':purpose})
            event=multi_workflow.issuer_event(row,data,root,ctx,prior,baselines,{},'preliminary',set())
            if event:
                events[row['accession']]=event
        for row in insiders:
            if row['accession'] in verified and row.get('acceptance_at') and row['acceptance_at']<=cutoff:
                events[row['accession']]=multi_workflow.ownership_event(row,ctx,'preliminary',set())
        for e in events.values():
            e['previously_reported']=e['event_id'] in known
            e['source_bundle_complete_at']=max((iso(clock(r['observed_at'])) for r in e['source_receipts']),default=None)
            if not any(f['status']=='research_worthy' or f.get('source_economic_candidate') for f in e['families']):
                continue
            ticker=(e.get('identity') or {}).get('ticker')
            settings_for_company=config.get(ticker,{})
            finance=e.get('financial_context') or ctx.finance(e['cik'])
            statement,diag=ctx.complete_statement(e,ctx.business_statement(e['cik']))
            finance=evidence_completion.augment_materiality_finance(finance,statement,cutoff)
            economics=assess_business(e,finance,cutoff,(),settings_for_company.get('phase27_contract_assumptions'))
            state=business_state.freeze_state(statement,e,economics,cutoff)
            completion=evidence_completion.assessment(state,diag,economics,cutoff)
            market=e.get('market_context',{})
            e['economic_lines']=report_lines(economics)+business_state.compact_lines(state)+evidence_completion.summary_lines(completion)
            e['valuation']=valuation_view(market,finance,settings_for_company.get('phase20_numeric_scenarios'),
                                         cutoff,market.get('market_cap'),settings_for_company.get('phase27_cash_assumptions'))
    return events,verified


def pending_handoff(data, cutoff):
    """Freeze local handoff rows in the daily capture receipt, outside index denominators."""
    path=data/CURSOR
    if not path.is_file():
        return [],0
    with Journal(data/'event_intelligence/phase14') as journal:
        prior={r.get('accession') for r in journal.values('candidate')}
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        results=db.execute("""SELECT accession,original FROM filings WHERE status='examined' AND finding IS NOT NULL
                              AND examined_at<=? AND examined_at>=? ORDER BY examined_at, accession""",
                           [iso(cutoff),iso(cutoff-timedelta(days=5))])
        ready=[json.loads(original) for accession,original in results if accession not in prior]
    return ready[:HANDOFF_LIMIT],max(0,len(ready)-HANDOFF_LIMIT)


def market_clock(now):
    cal=exchange_calendars.get_calendar('XNYS')
    day=now.astimezone(NY).date()
    is_open=(cal.is_session(str(day)) and cal.session_open(str(day)).to_pydatetime()<=now
             <cal.session_close(str(day)).to_pydatetime())
    return 'open' if is_open else 'closed'


def postclose_handoff(now):
    from .daily_operations import DISPATCH_DELAY

    cal=exchange_calendars.get_calendar('XNYS')
    day=str(now.astimezone(NY).date())
    return cal.is_session(day) and now>=cal.session_close(day).to_pydatetime()+DISPATCH_DELAY


def render(receipt, current, earlier, *, market_status, deadlines=()):
    done=clock(receipt['finished_at'])
    label='Last scan' if receipt.get('scan_started_at') else 'Status checked'
    lines=['Alpha Engine continuous business event discovery','',
           f'{label} in New York  {done.astimezone(NY).isoformat()}',
           f'{label} in Israel    {done.astimezone(ISRAEL).isoformat()}',
           f'Collection status     {receipt["status"]}',f'Market {market_status} at the scan timestamp.','',
           f'New filing accessions discovered {receipt.get("new_filings",0)}.',
           f'Relevant originals examined {receipt.get("examined",0)}.',
           f'Missing or deferred originals {receipt.get("pending",0)}.',
           f'New source-verified detections {sum(not e["previously_reported"] for e in current)}.',
           f'New preliminary business candidates {sum(not e["previously_reported"] and any(f["status"]=="research_worthy" or f.get("source_economic_candidate") for f in e["families"]) for e in current)}.',
           'Preliminary discovery. The daily workflow freezes formal research arms and entry deadlines.',
           'Intraday prices, current-session reaction, and quantitative updates requiring completed daily bars are deferred.']
    if first:=receipt.get('next_window_israel'):
        lines.append(f'First scheduled EDGAR scan {first} Israel.')
    if receipt.get('queued') or receipt.get('unverified'):
        lines.append(f'Original queue · {receipt["queued"]} deferred or awaiting retry, {receipt["unverified"]} unresolved.')
    market=receipt.get('market_reference') or {}
    if market:
        lines.append(f'Latest complete Alpaca daily receipt covers {market["session"]}, retrieved {market["observed_at"]}.')
    else:
        lines.append('Complete Alpaca daily receipt unavailable for this scan.')
    for feed,report in receipt.get('feeds',{}).items():
        if report.get('gap') or report.get('last_recorded_gap'):
            lines.append(f'Coverage {feed} · {report.get("gap") or "prior unresolved feed interval"} '
                         f'{report.get("last_recorded_gap") or ""}'.rstrip())
    for key,count in receipt.get('errors',{}).items():
        lines.append(f'Collection or source issue {key} · {count}.')
    if recovered:=receipt.get('interrupted_scans'):
        lines.append(f'Interrupted earlier scans {recovered}. Pending files were kept for recovery.')
    if receipt.get('provider_stop'):
        lines.append(f'Provider hold · {receipt["provider_stop"]}. '
                     f'Next eligible retry {receipt.get("retry_at") or "requires review"}.')
    seen={e['event_id'] for e in current}
    for heading,events in (('New detections',[e for e in current if not e['previously_reported']]),
                           ('Previously reported',[e for e in current if e['previously_reported']]+[e for e in earlier if e['event_id'] not in seen])):
        lines.extend(['',heading,''])
        if not events:
            lines.append('None in this report.')
        for event in events:
            identity=event.get('identity') or {}
            market=event.get('market_context') or {}
            ticker=identity.get('ticker') or (event.get('symbols') or ['unverified ticker'])[0]
            lines.extend([f'{event["issuer"]} ({ticker}) · {event["research_decision"]}',
                          f'Discovered {event["discovery_at"]}. SEC acceptance proxy {event["acceptance_at"]}. '
                          f'First retained source {event["first_local_observation"]}. Evidence bundle available {event.get("source_bundle_complete_at") or "unverified"}.',
                          f'Original SEC filing {event["filing_url"]}'])
            lines.extend(f'• {f["family"].replace("_"," ")} · {f["status"]}. {", ".join(f["reasons"])}' for f in event['families'])
            lines.extend('• '+re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'\1 (\2)',x) for x in event.get('economic_lines',[]))
            lines.extend(f'• Conflicting evidence or risk · {x}' for x in event.get('counter_thesis',[])[:2])
            lines.extend(f'• Missing input · {x}' for x in event.get('missing_evidence',[]))
            price=market.get('latest_close')
            if price is not None:
                session=str(market['latest_session'])
                previous='previous session' if session<done.astimezone(NY).date().isoformat() else 'current completed session'
                lines.append(f'Last available daily reference USD {price:,.2f}, {previous} {session}, {market["price_vendor"]}. '
                             f'Retrieved {market.get("latest_price_retrieved_at") or "clock unavailable"}.')
                lines.append('Price-dependent figures below use that dated closing reference.')
                values=event.get('valuation',{})
                lines.extend(f'• {k.replace("_"," ")} · {v:.4g}' for k,v in values.get('observed_metrics',{}).items())
                for case in (values.get('cash_scenarios') or {}).get('cases',[]):
                    amount=case['implied_equity_value_per_share']
                    if amount is not None:
                        lines.append(f'• {case["name"]} conditional cash value USD {amount:,.2f} per share.')
            else:
                lines.append('Verified daily price unavailable for this filing. Price-dependent valuation deferred.')
            lines.append('Review the source and missing evidence. Check the daily report for formal research packets.')
            lines.append('')
    lines.extend(['Upcoming formal review deadlines',''])
    lines.extend(deadlines or ('None currently awaiting a pre-entry decision.',))
    return '\n'.join(lines)+'\n'


def review_deadlines(data, cutoff):
    with Journal(data/'event_intelligence/phase14') as journal:
        cohort='phase20-prospective-hybrid-v1'
        reviews=Counter(r['event_id'] for r in journal.values('hybrid_arm_review') if r['cohort']==cohort)
        return [f"{r['ticker']} · {reviews[r['event_id']]}/3 reviews received. Due before {clock(r['entry_at']).astimezone(NY).isoformat()} New York."
                for r in journal.values('observation_registration') if r['cohort']==cohort
                and clock(r['entry_at'])>cutoff and reviews[r['event_id']]<3]


def hydrate(settings, source, db, get, now, errors):
    batch=db.execute("""SELECT accession,metadata,tries,original FROM filings
        WHERE status='queued' AND (retry_at IS NULL OR retry_at<=?)
        ORDER BY row_number() OVER (PARTITION BY form ORDER BY discovered_at,accession),
                 discovered_at,accession LIMIT ?""",[iso(now),MAX_DOCUMENTS]).fetchall()
    ready=[]
    for accession,metadata,tries,cached in batch:
        try:
            item=json.loads(metadata)
            original=json.loads(cached) if cached else (
                ownership_original(settings,get,item) if item['form'] in OWNERSHIP else issuer_original(source,get,item))
        except (ValueError, OSError, ET.ParseError):
            errors['unverified_original']+=1
            db.execute("UPDATE filings SET status='unverified' WHERE accession=?",[accession])
        except ProviderError as error:
            errors[error.code]+=1
            if error.stop:
                return ready,error
            db.execute('UPDATE filings SET status=?, tries=?, retry_at=? WHERE accession=?',
                       ['queued' if tries+1<MAX_ORIGINAL_TRIES else 'unverified',tries+1,
                        iso(now+timedelta(minutes=30*2**tries)),accession])
        else:
            db.execute('UPDATE filings SET original=? WHERE accession=?',[json.dumps(original),accession])
            ready.append(original)
        finally:
            db.commit()
    return ready,None


def scan(settings, activation, now, *, make_client=None, company_config=None):
    from .daily_operations import market_readiness

    start=perf_counter()
    root=settings.data_dir
    reports=root/'reports/phase32'; reports.mkdir(parents=True,exist_ok=True)
    cursor=root/CURSOR; cursor.parent.mkdir(parents=True,exist_ok=True)
    feeds=cursor.parent/'feeds'; feeds.mkdir(exist_ok=True)
    source=root/'event_intelligence/phase15'; (source/'payloads').mkdir(parents=True,exist_ok=True)
    stamp=iso(slot(now))
    budget=RequestBudget(min(2,settings.sec_requests_per_second),MAX_REQUESTS)
    with sqlite3.connect(cursor) as db:
        db.executescript(SCHEMA)
        claimed=db.execute('INSERT OR IGNORE INTO scans(slot,status) VALUES (?,?)',[stamp,'running'])
        db.commit()
        if not claimed.rowcount:
            return {'status':'slot_already_claimed','slot':stamp}
        receipt={'slot':stamp,'scan_started_at':iso(now),'status':'complete','feeds':{}}
        receipt['interrupted_scans']=db.execute(
            "UPDATE scans SET status='interrupted' WHERE slot<? AND status='running'",[stamp]).rowcount
        before=db.execute('SELECT count(*) FROM filings').fetchone()[0]
        errors=Counter()
        current=[]
        feed_rows=db.execute('SELECT until_at,code,failures FROM throttle WHERE id=1').fetchone()

        if feed_rows and (feed_rows[0] is None or clock(feed_rows[0])>now):
            receipt.update(status='provider_backoff',provider_stop=feed_rows[1],retry_at=feed_rows[0])
        else:
            client=make_client(budget) if make_client else HttpClient(
                'sec_discovery',sec_contact('.env'),HttpSettings(timeout=8,attempts=1),budget,
                DiskCache(source/'payloads',0,budget),max_bytes=BODY_LIMIT)

            def get(url):
                if budget.counters.download_bytes+BODY_LIMIT+1>MAX_BYTES:
                    raise ProviderError('transfer_budget','Bounded incremental transfer',stop=True)
                body,proof=client.get(url)
                return body,{'url':url,'sha256':proof.payload_sha256,'bytes':len(body),'observed_at':iso(proof.retrieved_at)}

            stopped=None
            for form in FEEDS:
                try:
                    receipt['feeds'][form]=pull_feed(get,db,form,activation,lambda body,h:retain(feeds,body,h))
                except (ET.ParseError, ValueError):
                    receipt['feeds'][form]={'gap':'invalid_feed_payload'}
                    errors['invalid_feed_payload']+=1
                except ProviderError as error:
                    receipt['feeds'][form]={'gap':error.code}
                    errors[error.code]+=1
                    if error.stop or error.retry:
                        stopped=error
                        break
                finally:
                    db.commit()
            examined_feeds=set(receipt['feeds'])
            for missing in set(FEEDS)-examined_feeds:
                receipt['feeds'][missing]={'gap':'deferred_after_feed_failure'}
            receipt['new_filings']=db.execute('SELECT count(*) FROM filings').fetchone()[0]-before
            if not stopped:
                ready,stopped=hydrate(settings,source,db,get,now,errors)
                if ready:
                    cutoff=datetime.now(UTC)
                    findings,verified=preview(settings,source,ready,cutoff,company_config or {})
                    for row in ready:
                        accession=row['accession']; event=findings.get(accession)
                        db.execute('UPDATE filings SET status=?, examined_at=?, finding=? WHERE accession=?',
                                   ['examined' if accession in verified else 'unverified',iso(cutoff),
                                    json.dumps(event,default=str) if event else None,accession])
                    receipt['examined']=len(verified)
                    current=list(findings.values())
            if stopped and stopped.code not in {'request_budget','transfer_budget'}:
                failures=(feed_rows[2] if feed_rows and feed_rows[1]==stopped.code else 0)+1
                resume=pause(stopped.code,stopped,now,failures)
                db.execute('INSERT OR REPLACE INTO throttle VALUES (1,?,?,?)',[resume,stopped.code,failures])
                receipt.update(status='provider_backoff',provider_stop=stopped.code,retry_at=resume)
            else:
                db.execute('DELETE FROM throttle')
        counts=dict(db.execute('SELECT status,count(*) FROM filings GROUP BY status'))
        queued,unverified=counts.get('queued',0),counts.get('unverified',0)
        pending=queued+unverified
        if receipt['status']=='complete' and (errors or pending or any(f.get('gap') or f.get('last_recorded_gap')
                                                                     for f in receipt['feeds'].values())):
            receipt['status']='incomplete_coverage'
        earlier=[json.loads(r[0]) for r in db.execute("""SELECT finding FROM filings WHERE finding IS NOT NULL
                                                        ORDER BY examined_at DESC, accession LIMIT 10""")]
        finished=datetime.now(UTC)
        receipt.update(pending=pending,queued=queued,unverified=unverified,errors=dict(errors),
                       network=asdict(budget.counters),finished_at=iso(finished),
                       market_reference=market_readiness(root,finished)['latest_success'],
                       runtime_seconds=round(perf_counter()-start,3),peak_rss_bytes=peak_rss_bytes())
        db.execute('UPDATE scans SET status=?,receipt=? WHERE slot=?',[receipt['status'],json.dumps(receipt),stamp])
        db.commit()
    publish(reports/'latest.txt',render(receipt,current,earlier,market_status=market_clock(finished),
                                       deadlines=review_deadlines(root,finished)))
    save_json(reports/'latest.json',receipt)
    return receipt
