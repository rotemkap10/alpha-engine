from datetime import UTC, datetime, timedelta
from hashlib import sha256
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
import json
import sqlite3

from alpha_engine.config import StorageSettings
from alpha_engine.data.providers.transport import ProviderError
from alpha_engine.disclosures import continuous_discovery as phase, multi_workflow, prospective_hybrid
from alpha_engine.disclosures.journal import Journal
from test_phase28 import statement
from test_phase4a_insiders import ACCESSION as OWNERSHIP_ACCESSION, XML


MONDAY = datetime(2026,11,23,11,tzinfo=UTC)  # 06:00 New York.
ACCESSION = '0000000017-26-000031'
URL=f'https://www.sec.gov/Archives/edgar/data/17/{ACCESSION.replace("-","")}/{ACCESSION}.txt'


def feed(form,updated,*,accession=ACCESSION,entries=1):
    xml='<feed xmlns="http://www.w3.org/2005/Atom">'
    entry=(f'<entry><category term="{form}"/><updated>{updated.isoformat()}</updated>'
           f'<link href="{URL.replace(ACCESSION,accession)}"/>'
           f'<title>{form} - Fixture issuer (0000000017) (Filer)</title>'
           '<summary>Filing Date: 2026-11-24</summary></entry>')
    return (xml+entry*entries+'</feed>').encode()


def proof(body,observed):
    return SimpleNamespace(payload_sha256=sha256(body).hexdigest(),retrieved_at=observed)


def test_edgar_windows_are_independent_of_market_hours_and_observe_dst_and_holidays():
    assert phase.window(MONDAY)
    assert not phase.window(MONDAY-timedelta(minutes=1))
    assert phase.window(MONDAY+timedelta(hours=16))
    assert not phase.window(MONDAY+timedelta(hours=16,minutes=15))
    assert phase.market_clock(MONDAY)=='closed'
    assert phase.market_clock(MONDAY+timedelta(hours=4))=='open'
    assert phase.window(datetime(2026,7,1,10,tzinfo=UTC))
    assert not phase.window(datetime(2026,7,1,9,59,tzinfo=UTC))
    assert not phase.window(datetime(2026,11,26,15,tzinfo=UTC))
    assert not phase.window(datetime(2026,11,29,15,tzinfo=UTC))
    assert not phase.window(datetime(2026,10,12,15,tzinfo=UTC))  # Columbus Day, XNYS open.
    assert not phase.postclose_handoff(MONDAY+timedelta(hours=4))
    assert not phase.postclose_handoff(MONDAY+timedelta(hours=11,minutes=29))
    assert phase.postclose_handoff(MONDAY+timedelta(hours=11,minutes=30))


def test_capped_catchup_persists_gap_and_unseen_late_atom_records(tmp_path,monkeypatch):
    monkeypatch.setattr(phase,'PAGE_SIZE',2)
    at=MONDAY+timedelta(hours=14)
    gap=at-timedelta(hours=4)
    page=feed('8-K',at-timedelta(minutes=1),entries=2)
    later=feed('8-K',at-timedelta(minutes=12),accession='0000000017-26-000032')
    with sqlite3.connect(tmp_path/'cursor.db') as db:
        db.executescript(phase.SCHEMA)
        db.execute('INSERT INTO feeds VALUES (?,?,?)',['8-K',gap.isoformat(),None])
        def repeated(url):
            return page,{'observed_at':at.isoformat(),'sha256':sha256(page).hexdigest()}
        result=phase.pull_feed(repeated,db,'8-K',MONDAY)
        assert result['new']==1 and result['duplicates']==1 and result['gap']=='repeated_feed_page'
        def late(url):
            return later,{'observed_at':(at+timedelta(minutes=15)).isoformat(),'sha256':sha256(later).hexdigest()}
        result=phase.pull_feed(late,db,'8-K',MONDAY)
        assert result['new']==1 and result['last_recorded_gap']==at.isoformat()
        payload=json.loads(db.execute("SELECT metadata FROM filings WHERE accession LIKE '%32'").fetchone()[0])
        assert payload['atom_updated_at']<at.isoformat()==result['last_recorded_gap']<payload['discovery_at']
        assert payload['feed_filing_date']=='2026-11-24'


def test_scan_uses_original_without_current_bars_and_only_hands_off_for_daily(tmp_path,monkeypatch):
    at=MONDAY+timedelta(minutes=15)
    app=SimpleNamespace(data_dir=tmp_path,sec_requests_per_second=2)
    raw=(f'<ACCEPTANCE-DATETIME>20261123060500\nACCESSION NUMBER: {ACCESSION}\n'
         'CONFORMED SUBMISSION TYPE: 8-K\nFILED AS OF DATE: 20261124\n'
         '<DOCUMENT>\n<TYPE>EX-99.1\n<FILENAME>press.htm\n<TEXT><p>Fixture issuer raised fourth quarter fiscal 2027 revenue guidance '
         'from US$80 million to US$100 million to US$100 million through US$120 million.</p></TEXT></DOCUMENT>').encode()

    class NoLiveMarket:
        def __init__(self,settings,cutoff): self.cutoff=cutoff
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def identity(self,*args): return {'status':'eligible_identity','ticker':'TEST','security_id':'test'}
        def market(self,*args): return {'status':'no_sourced_daily_market_data'}
        def finance(self,cik): return {}
        def short_interest(self,ticker): return None
        def latest_insider_source(self,cik): return None
        def business_statement(self,cik): return statement()
        def complete_statement(self,event,original):
            return original,{'gaps':{},'period_sources':{},'recoveries':[],'financing':[],'annual_original':None}

    monkeypatch.setattr(phase,'PreviewContext',NoLiveMarket)
    calls=[]
    def client(budget):
        def get(url):
            calls.append(url)
            budget.counters.requests+=1
            if url==URL:
                return raw,proof(raw,at+timedelta(seconds=5))
            kind=parse_qs(urlsplit(url).query)['type'][0]
            data=feed('8-K',MONDAY+timedelta(minutes=5)) if kind=='8-K' else feed(kind,MONDAY,entries=0)
            return data,proof(data,at)
        return SimpleNamespace(get=get)

    result=phase.scan(app,MONDAY,at,make_client=client)
    assert result['new_filings']==result['examined']==1
    assert calls.count(URL)==1
    assert phase.scan(app,MONDAY,at,make_client=client)['status']=='slot_already_claimed'
    assert phase.scan(app,MONDAY,at+timedelta(minutes=15),make_client=client)['new_filings']==0
    assert calls.count(URL)==1
    output=(tmp_path/'reports/phase32/latest.txt').read_text()
    assert 'Previously reported' in output and 'Price-dependent valuation deferred.' in output
    assert 'Midpoint 90.000M to 110.000M' in output and 'Formal' not in output.split('Previously reported')[1].split('Upcoming')[0]
    with Journal(tmp_path/'event_intelligence/phase14') as journal:
        assert not journal.values('candidate') and not journal.values('observation_registration')
    assert phase.pending_handoff(tmp_path,at)==([],0)
    handoff,deferred=phase.pending_handoff(tmp_path,datetime.now(UTC)+timedelta(seconds=1))
    assert not deferred and handoff[0]['filed']=='2026-11-24' and handoff[0]['discovery_at']==at.isoformat()
    assert all('arm' not in k for k in handoff[0])
    root=tmp_path/'event_intelligence/phase15'
    capture=root/'capture-20261123T221500000000Z.json'
    capture.write_text(json.dumps({'mode':'prospective','indexes':[{'day':'2026-11-23','source':{'observed_at':at.isoformat()}}],
                                   'index_files':[],'rows':[],'unique_index_accessions':0,'index_entry_count':0,
                                   'incremental':handoff}))
    monkeypatch.setattr(multi_workflow,'Context',NoLiveMarket)
    report=multi_workflow.run(app,root,capture,packets=False,retain_changed_only=True)
    daily=json.loads(report.read_text())
    assert daily['reviewed_original_filings']==0 and daily['incremental_originals_available']==1
    candidate=daily['candidates'][0]
    assert candidate['discovery_scope']=='incremental_edgar_supplement'
    assert candidate['mode']=='prospective' and candidate['discovery_at']==at.isoformat()
    with Journal(tmp_path/'event_intelligence/phase14') as journal:
        assert prospective_hybrid.intake_reason(candidate,journal.values('candidate')[0],set(),
                 {'activated_at':MONDAY},datetime.now(UTC)) is None
        assert not journal.values('observation_registration')
    assert phase.pending_handoff(tmp_path,datetime.now(UTC))==([],0)


def test_provider_stop_survives_restart_and_honors_retry_after(tmp_path):
    app=SimpleNamespace(data_dir=tmp_path,sec_requests_per_second=2)
    calls=[]
    def client(budget):
        def get(url):
            calls.append(url)
            budget.counters.requests+=1
            raise ProviderError('throttled','HTTP 429 (Retry-After: 172800)',stop=True)
        return SimpleNamespace(get=get)
    first=phase.scan(app,MONDAY,MONDAY,make_client=client)
    assert first['retry_at']==(MONDAY+timedelta(days=2)).isoformat()
    later=phase.scan(app,MONDAY,MONDAY+timedelta(hours=1),make_client=client)
    assert later['status']=='provider_backoff' and later['network']['requests']==0
    assert len(calls)==1
    assert phase.pause('access_restricted','HTTP 403',MONDAY,1) is None


def test_original_retries_stop_at_three(tmp_path):
    metadata=json.dumps({'form':'8-K','submission_url':URL})
    calls=[]
    def failing(url):
        calls.append(url)
        raise ProviderError('connection','fixture failure',retry=True)
    from collections import Counter
    with sqlite3.connect(tmp_path/'cursor.db') as db:
        db.executescript(phase.SCHEMA)
        db.execute('INSERT INTO filings(accession,form,discovered_at,metadata) VALUES (?,?,?,?)',
                   [ACCESSION,'8-K',MONDAY.isoformat(),metadata])
        for offset in (0,15,30,90,240):
            assert phase.hydrate(None,tmp_path,db,failing,MONDAY+timedelta(minutes=offset),Counter())==([],None)
        assert calls==[URL]*3
        assert db.execute('SELECT status,tries FROM filings').fetchone()==('unverified',3)


def test_untrusted_feed_cannot_supply_a_document_url():
    body=feed('8-K',MONDAY).replace(b'www.sec.gov',b'example.invalid')
    rows,count,invalid,_=phase.parse_feed(body,'8-K',MONDAY)
    assert (rows,count,invalid)==([],1,1)


def test_form4_original_reuses_existing_qualification_and_stays_outside_master_count(tmp_path):
    app=SimpleNamespace(data_dir=tmp_path,storage=StorageSettings())
    original=XML.decode().replace(OWNERSHIP_ACCESSION,ACCESSION).replace('20220822184318','20261123184318')
    payload=original.replace('FILED AS OF DATE: 20220822','FILED AS OF DATE: 20261124').encode()
    discovered=MONDAY+timedelta(hours=13)
    item={'accession':ACCESSION,'form':'4','submission_url':URL,'discovery_at':discovered.isoformat()}
    calls=[]
    def get(url):
        calls.append(url)
        return payload,{'sha256':sha256(payload).hexdigest(),'url':url,'observed_at':(discovered+timedelta(minutes=1)).isoformat()}
    row=phase.ownership_original(app,get,item)
    assert phase.ownership_original(app,get,item)==row
    assert calls==[URL]
    events,audit=phase.discover_insiders(app,discovered+timedelta(minutes=2),[],[],supplemental=[row])
    assert events[0]['discovery_at']==discovered and row['filed']=='2026-11-24'
    assert events[0]['changes'][0]['status']=='verified_direct_open_market'
    assert audit['indexed_distinct']==audit['matched_original_accessions']==0
    assert audit['incremental_originals_examined']==1
