from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
import json
import subprocess
import sys

import exchange_calendars
import pytest

from alpha_engine.disclosures import daily_operations as ops
from alpha_engine.disclosures.journal import Journal
from alpha_engine.disclosures.multi_capture import original_coverage


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_phase18
    import run_phase21_daily

    return run_phase18, run_phase21_daily


@pytest.mark.parametrize(('clock','expected'),[
    ('2026-11-27T19:29:00+00:00',None),
    ('2026-11-27T19:30:00+00:00',date(2026,11,27)),
    ('2026-11-28T17:00:00+00:00',date(2026,11,27)),
    ('2026-11-26T20:00:00+00:00',date(2026,11,25)),
    ('2026-03-09T21:30:00+00:00',date(2026,3,9)),
])
def test_xnys_early_close_holiday_dst_and_wake(clock,expected):
    now=datetime.fromisoformat(clock)
    assert ops.scheduled_session(now,exchange_calendars.get_calendar('XNYS'))==expected


def test_authorized_dispatch_respects_activation_early_close_and_next_master_day():
    cal=exchange_calendars.get_calendar('XNYS')
    sunday=datetime(2026,11,29,12,tzinfo=UTC)
    before_friday=datetime(2026,11,27,12,tzinfo=UTC)
    friday_tick=datetime(2026,11,27,19,30,tzinfo=UTC)
    assert ops.authorized_session(sunday,cal,sunday) is None
    assert ops.authorized_session(friday_tick-timedelta(seconds=1),cal,before_friday) is None
    assert ops.authorized_session(friday_tick,cal,before_friday)==date(2026,11,27)
    monday_tick=datetime(2026,11,30,22,30,tzinfo=UTC)
    assert ops.authorized_session(monday_tick,cal,sunday)==date(2026,11,30)
    assert ops.sec_session(monday_tick)==date(2026,11,27)
    tuesday_ready=datetime(2026,12,1,14,tzinfo=UTC)
    assert ops.authorized_session(tuesday_ready-timedelta(seconds=1),cal,sunday) is None
    assert ops.authorized_session(tuesday_ready,cal,sunday)==date(2026,11,30)
    assert ops.sec_session(tuesday_ready)==date(2026,11,30)


def test_unattended_continuation_is_bounded_and_provider_stops_are_sticky(scripts,tmp_path,monkeypatch):
    _,phase21=scripts
    at=datetime(2026,12,1,14,tzinfo=UTC)
    class Clock(datetime):
        @classmethod
        def now(cls,tz):
            return at.astimezone(tz)
    monkeypatch.setattr(phase21,'datetime',Clock)
    monkeypatch.setattr(ops,'market_readiness',lambda *a:{'target':'2026-11-30','ready':True})
    monkeypatch.setattr(ops,'cached_sec',lambda *a:{'sha256':'master'})
    monkeypatch.setattr(ops,'input_signature',lambda *a:'inputs')
    monkeypatch.setattr(ops,'ensure_disk',lambda path:True)
    monkeypatch.setattr(phase21,'snapshot',lambda path:{})
    monkeypatch.setattr(phase21,'render',lambda *a,**k:None)
    monkeypatch.setattr(phase21,'refresh_learning',lambda row:None)
    discovery=tmp_path/'discovery.json'
    discovery.write_text(json.dumps({'original_coverage':{'complete':False,'counts':{'deferred_document_budget':1}}}))
    called=[]
    def child(*args):
        called.append(args)
        if 'run_phase4c' in args[0]:
            return {'required_sources_ready':True}
        return {'phase20':{'report':'archived.md'},'market_readiness':{'target':'2026-11-30'},
                'discovery_report':str(discovery),'sec_scope':{'errors':{}}}
    monkeypatch.setattr(phase21,'child',child)
    settings=SimpleNamespace(data_dir=tmp_path)
    authorized=at-timedelta(days=2)
    def run():
        return phase21.operate(settings,'unattended',authorized_at=authorized)
    first=run()
    assert first['status']=='complete' and len(called)==2
    assert called[0][-2:]==('--index-date','2026-11-30') and called[1][-2:]==('--sec-limit','24')
    assert run()['status']=='unattended_attempt_already_recorded' and len(called)==2
    at+=timedelta(hours=1)
    saved=ops.load(first['record'])
    stopped={**saved,'result':{'sec_scope':{'stop_reason':'throttled'}}}
    assert not ops.unattended_retry(stopped,at)
    stopped={**saved,'status':'stale_or_incomplete_market',
             'result':{'market':{'processed':[{'provider_stop':'access_restricted'}]}}}
    assert not ops.unattended_retry(stopped,at)
    assert run()['status']=='complete' and len(called)==4
    at+=timedelta(hours=1)
    assert run()['status']=='unattended_attempt_already_recorded' and len(called)==4


def test_complete_coverage_requires_verified_originals_per_distinct_accession():
    idx=[{'accession':'same','form':'4'},{'accession':'same','form':'4'},{'accession':'report','form':'8-K'}]
    arc={'index_files':idx,'indexes':[{'source':{'sha256':'master'}}],
         'issuer_collection':{'report':'deferred_document_budget'},'outside_detector_forms':{'6-K':9}}
    incomplete=original_coverage(arc,{'same':'ownership_source_unverified'}, {})
    assert incomplete['counts']=={'ownership_source_unverified':1,'deferred_document_budget':1}
    assert not incomplete['complete']
    assert original_coverage(arc,{'same':'ownership_examined'},{'report':'issuer_examined'})['complete']


def test_market_readiness_requires_target_and_benchmarks(tmp_path):
    base=tmp_path/'event_intelligence/prospective_momentum'
    def write(day,benchmarks):
        folder=base/day; folder.mkdir(parents=True)
        (folder/'daily_bars.parquet').write_bytes(b'fixture')
        (folder/'daily_summary.json').write_text(json.dumps({'session':day,'bar_collection_complete':True,
            'target_names':3,'observed_bars':3,'positive_volume_bars':3,'observed_at':'2026-11-28T12:00:00+00:00',
            'observed_benchmarks':benchmarks}))
    write('2026-11-25',['IWM','SPY'])
    write('2026-11-27',['SPY'])
    proof=ops.market_readiness(tmp_path,datetime.fromisoformat('2026-11-28T17:00:00+00:00'))
    assert proof['target']=='2026-11-27' and not proof['ready']
    assert proof['latest_success']['session']=='2026-11-25'


def test_guards_duplicate_stale_and_failed_sec(scripts,tmp_path,monkeypatch):
    phase18,phase21=scripts
    assert phase21.decision({'status':'complete','finished_input_signature':'abc'},'abc',lane='manual',
                            ready=True,sec=True)=='duplicate'
    assert phase21.decision({},'abc',lane='collected',ready=False,sec=True)=='stale_or_incomplete_market'
    assert phase21.decision({},'abc',lane='collected',ready=True,sec=False)=='sec_index_not_retained'
    receipt=tmp_path/'throttled.json'
    receipt.write_text(json.dumps({'indexes':[{'day':'2026-11-27','source':{'sha256':'x'}}],
        'http':{'requests':2},'errors':{'throttled':1},'stop_reason':'throttled','rows':[]}))
    monkeypatch.setattr(ops,'sec_session',lambda when:date(2026,11,27))
    monkeypatch.setattr(ops,'market_readiness',lambda *a:{'target':'2026-11-27','ready':True})
    monkeypatch.setattr(phase18,'acquire',lambda *a,**k:receipt)
    def fail(*args,**kw):
        raise AssertionError('Discovery should not run after an SEC provider stop')
    monkeypatch.setattr(phase18,'run',fail)
    app=SimpleNamespace(data_dir=tmp_path)
    args=SimpleNamespace(mode='daily',operation_state=tmp_path/'state',collected_only=True,offline=False,sec_limit=12)
    events,status=phase18.selections(app,args,datetime.now(UTC),None)
    assert not events and status['operation_blocked']=='sec_index_unavailable_or_provider_stopped'


def test_interrupted_analysis_reuses_exact_capture(scripts,tmp_path,monkeypatch):
    phase18,_=scripts
    receipt=tmp_path/'capture.json'
    receipt.write_text(json.dumps({'indexes':[{'day':'2026-11-27','source':{'sha256':'valid'}}],
        'http':{'requests':0},'errors':{},'stop_reason':None,'rows':[]}))
    state=tmp_path/'state.json'
    state.write_text(json.dumps({'capture':str(receipt),'session':'2026-11-27','sec_day':'2026-11-27',
                                 'collected_only':True,'market':{}}))
    discovery=tmp_path/'discovery.json'
    discovery.write_text(json.dumps({'primary':[],'mode':'prospective'}))
    monkeypatch.setattr(ops,'market_readiness',lambda *a:{'target':'2026-11-27','ready':True})
    monkeypatch.setattr(ops,'sec_session',lambda when:date(2026,11,27))
    def should_not_collect(*args,**kw):
        raise AssertionError('Interrupted capture checkpoint must be reused')
    monkeypatch.setattr(phase18,'acquire',should_not_collect)
    def check_capture(app,root,path,**kw):
        assert path==receipt and kw['retain_changed_only']
        return discovery
    monkeypatch.setattr(phase18,'run',check_capture)
    app=SimpleNamespace(data_dir=tmp_path)
    args=SimpleNamespace(mode='daily',operation_state=state,collected_only=True,offline=False,sec_limit=12)
    events,result=phase18.selections(app,args,datetime.now(UTC),None)
    assert not events and result['discovery_mode']=='prospective'
    args.expected_sec_day=date(2026,11,26)
    events,result=phase18.selections(app,args,datetime.now(UTC),None)
    assert not events and result['operation_blocked']=='sec_filing_day_changed_during_run'


def test_after_sleep_reports_earlier_missed_session(scripts,tmp_path):
    _,phase21=scripts
    folder=tmp_path/'runs'; folder.mkdir()
    (folder/'2026-11-25-2026-11-24-collected.json').write_text(
        json.dumps({'status':'complete','session':'2026-11-25'}))
    assert phase21.skipped_sessions(tmp_path,'2026-11-30')==['2026-11-27']


def test_report_distinguishes_partial_coverage_and_expired_review(scripts,tmp_path):
    _,phase21=scripts
    root=tmp_path/'reports/phase21'
    root.mkdir(parents=True)
    archived=root/'archived.md'
    archived.write_text(
        '# Archived research\n\n'
        '- **Original evidence** [SEC filing](https://www.sec.gov/filing(test).htm) with accession `original_value`.\n\n'
        '| Horizon | Observed |\n'
        '|---|---:|\n'
        '| 20 | 3 |\n'
    )
    discovery=root/'discovery.json'
    discovery.write_text(json.dumps({'unique_index_accessions':7,'reviewed_original_filings':3,'new_to_journal':1,
        'diagnostics':{'filing_originals_reparsed':2},'insider_audit':{'indexed_distinct':4,'matched_original_accessions':1},
        'event_status_counts':{'rejected':1},'by_family':{'insider_buying':{'rejected':1}}}))
    phase20={'report':str(archived),'evaluation':'evaluation.json','new_registrations':1,'exclusions':{}}
    counts={'phase20_price_observation_updates':{'cohort':'current'},'stock_observation_updates':{'cohort':'stock'},
            'original_six_observation_updates':{'cohort':'six'}}
    row={'status':'complete','lane':'collected','checked_ny':'2026-11-27T14:30:00-05:00',
         'session':'2026-11-27','sec_day':'2026-11-25',
         'result':{'phase20':phase20,'discovery_report':str(discovery),'index':'dossier.html',
                   'business_actuals_settled':0,**counts}}
    entry=datetime(2026,11,30,14,30,tzinfo=UTC)
    with Journal(tmp_path/'event_intelligence/phase14') as ledger:
        ledger.append([('observation_registration','one',{'cohort':'current','event_id':'one','ticker':'TEST','entry_at':entry}),
                       ('hybrid_arm_review','one-business',{'cohort':'current','event_id':'one'})])
    phase21.render(root,row,as_of=datetime(2026,11,29,tzinfo=UTC))
    report=root/'latest.md'
    txt_report=root/'latest.txt'
    plain=txt_report.read_text()
    assert 'original-document coverage was partial' in report.read_text().lower()
    assert '# Archived research' in report.read_text()
    assert '| 20 | 3 |' in report.read_text()
    assert 'Company filing originals examined 2 of 3' in report.read_text()
    assert 'TEST (1/3, due before' in report.read_text()
    assert '\nArchived research\n\n' in plain
    assert '• Original evidence SEC filing (https://www.sec.gov/filing(test).htm) with accession original_value.' in plain
    assert 'Horizon  Observed\n20       3\n' in plain
    assert 'TEST (1/3, due before' in plain
    phase21.render(root,row,as_of=entry)
    revised=report.read_text()
    assert 'Candidates awaiting isolated manual review before entry 0' in revised
    assert 'Candidates whose entry passed without three reviews 1' in revised
    assert 'TEST (1/3, due before' not in revised
    assert 'TEST (1/3, due before' not in txt_report.read_text()
    assert 'Candidates whose entry passed without three reviews 1' in txt_report.read_text()


def test_collected_only_blocks_network_and_child_exec():
    run=subprocess.run([sys.executable,'-c',"""import socket,subprocess
from alpha_engine.disclosures.daily_operations import enforce_collected_only
enforce_collected_only()
for action in (lambda: socket.getaddrinfo('localhost', 1), lambda: subprocess.run(['true'])):
    try:
        action()
    except PermissionError:
        continue
    raise AssertionError('Network or child no longer blocked')
"""],capture_output=True,check=False)
    assert run.returncode==0,run.stderr.decode()
