from datetime import UTC, datetime, timedelta
from pathlib import Path
import json

import exchange_calendars
import pytest

from alpha_engine.disclosures.context import paper_windows
from alpha_engine.disclosures.journal import Journal
from alpha_engine.disclosures import prospective_hybrid as phase


@pytest.fixture
def case():
    now=datetime.now(UTC)
    policy=json.loads(phase.POLICY.read_text())
    policy['activated_at']=(now-timedelta(days=2)).isoformat()
    event={'event_id':'17:0000000017-26-000004','cik':17,'issuer':'Issuer Unseen',
           'accession':'0000000017-26-000004','mode':'prospective','symbols':['ZZZX'],
           'acceptance_at':now-timedelta(hours=2),'first_local_observation':now-timedelta(hours=1),
           'information_cutoff':now-timedelta(minutes=1),'discovery_at':now-timedelta(hours=1),
           'source_receipts':[{'url':'https://www.sec.gov/example.htm','sha256':'a'*64,
                               'observed_at':now-timedelta(hours=1)}],
           'families':[{'family':'guidance_revision','status':'rejected','observations':[
               {'comparison':'raised','prior_range':[1,2],'new_range':[2,3],'metric':'memo guidance'}]}],
           'evidence':[{'id':'f1','url':'https://www.sec.gov/example.htm','text':'Unique management catalyst.'}],
           'thesis':'Business hypothesis.','counter_thesis':['Possible margin compression.'],
           'research_decision':'rejected'}
    identity={'status':'eligible_identity','cik':17,'ticker':'ZZZX','security_id':'sid-17',
              'observed_at':now-timedelta(hours=4)}
    market={'status':'eligible_market','latest_close':30.0,
            'state':{'relative_momentum_60_skip5':-.05,'residual_shock_5':-2},
            'archived_analogues':{'status':'missing'}}
    b=phase.business_evidence(event,[])
    q=phase.quantitative_evidence(market,{}, {'status':'unavailable','reason':'no original quarter'}, {})
    view={'business':b,'quantitative':q,'hybrid':phase.hybrid_view(b,q),'provenance':{}}
    return now,policy,event,identity,view


def test_packet_isolation_and_hybrid_conflict(case):
    now,p,event,_,views=case
    result={a:phase.packet_material(event,views,a,p,now,now+timedelta(days=1))['markdown'] for a in p['arms']}
    body={k:json.loads(v.split('```json\n')[1].split('\n```')[0]) for k,v in result.items()}
    assert 'Unique management catalyst.' in result['business'] and 'relative_momentum_60_skip5' not in result['business']
    assert 'Issuer Unseen' not in result['quantitative'] and 'memo guidance' not in result['quantitative']
    assert body['hybrid']['business']==body['business']['business']
    assert body['hybrid']['quantitative']==body['quantitative']['quantitative']
    assert views['hybrid']['relation']=='evidence_conflict'
    assert views['hybrid']['decision']=='abstain'
    assert views['business']['decision']=='advance_diligence'  # Independent of the combined detector rejection.


def test_first_observation_or_retrospective_replay_cannot_register(case):
    now,p,event,_,_=case
    assert phase.intake_reason(event,event,set(),p,now) is None
    assert phase.intake_reason(event,event,{event['event_id']},p,now)=='previously_observed_or_discovered'
    old={**event,'first_local_observation':now-timedelta(days=3)}
    assert phase.intake_reason(old,old,set(),p,now)=='known_before_protocol_activation'
    replay={**event,'information_cutoff':now}
    assert phase.intake_reason(replay,event,set(),p,now)=='previously_observed_or_discovered'
    late={**event,'source_receipts':[{**event['source_receipts'][0],'observed_at':now+timedelta(minutes=1)}]}
    assert phase.intake_reason(late,late,set(),p,now)=='source_receipt_missing_or_late'


def make_registration(tmp_path,case):
    now,p,event,identity,view=case
    cal=exchange_calendars.get_calendar('XNYS')
    event={**event,'information_cutoff':now}
    windows=paper_windows(cal,now)
    entry=cal.session_open(windows['20']['entry']).to_pydatetime()
    with Journal(tmp_path) as j:
        row,n=phase.register_event(j,event,identity,view,p,now,now,windows,entry,{'status':'unavailable'})
        assert n==1 and row['detector_disposition']=='rejected'
        assert phase.register_event(j,event,identity,view,p,now,now,windows,entry,{'status':'unavailable'})[1]==0
    return row,p,entry,cal,now


def test_pre_entry_receipts_are_immutable_and_quality_separate(tmp_path,case):
    r,p,entry,_,now=make_registration(tmp_path,case)
    ticket=phase.project(r['packets']['business'],('packet_id','packet_sha256','arm'))
    response={**ticket,'reviewer':'reviewer 1','model_version':'human','isolated_evidence_only':True,
              'decision':'advance_diligence','thesis':'Concrete claim','counter_thesis':'A counterpoint','invalidation':'A falsifier'}
    with Journal(tmp_path) as j:
        with pytest.raises(ValueError,match='digest'):
            phase.arm_review(j,p,{**response,'arm':'quantitative'},now)
        assert phase.arm_review(j,p,response,now)
        assert not phase.arm_review(j,p,response,now)
        with pytest.raises(ValueError,match='already frozen'):
            phase.arm_review(j,p,{**response,'decision':'reject'},now)
        assert phase.arm_review(j,p,{**ticket,'reviewer':'reviewer 2','source_quality':'supported','decision_quality':'issue',
                                    'review_seconds':120,'notes':'Materiality check omitted.'},now,quality=True)
        with pytest.raises(ValueError,match='before'):
            phase.arm_review(j,p,response,entry)
        snapshot=phase.evaluation(j,p)
        counts=snapshot['quality_and_decisions_by_arm']['business']
        assert counts['manual']=={'advance_diligence':1}
        assert counts['source_quality']=={'supported':1}
        assert counts['decision_quality']=={'issue':1}
        assert snapshot['horizons']['20']['settlement']=={'pending':1}
        assert snapshot['pre_entry_all_three_reviewed']==0


def test_prospective_mark_guard_and_cost_grid(tmp_path,case):
    r,p,entry,cal,_=make_registration(tmp_path,case)
    value=json.loads(json.dumps(r,default=str))
    phase.require_observation(value,p,cal,entry)
    with pytest.raises(ValueError,match='windows'):
        phase.require_observation({**value,'cost_grid_bps':[40]},p,cal,entry)
    with pytest.raises(ValueError,match='registration'):
        phase.require_observation({**value,'registered_at':str(entry)},p,cal,entry)
    grid=phase.transaction_sensitivity(.08,{'IWM':.03,'SPY':.04},[40,75,150])
    assert grid['75']['asset_net']==pytest.approx(.0725)
    assert grid['75']['benchmark_relative_net']==pytest.approx({'IWM':.0225,'SPY':.0325})


def test_existing_observer_only_reads_mature_registered_phase20_windows(tmp_path,case,monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_phase15b
    _,p,_,identity,_=case
    journal_root=tmp_path/'event_intelligence/phase14'
    row,_,_,cal,_=make_registration(journal_root,case)
    requested=[]
    class Context:
        def __init__(self,app,cutoff):
            self.calendar=cal
            self.cutoff=cutoff
        def __enter__(self):
            return self
        def __exit__(self,*exc):
            pass
        def identity(self,*args):
            return identity
        def action_dates(self,identity):
            return set()
        def series(self,symbol,sid,start,end,*,alpaca_only):
            requested.append((symbol,start,end,alpaca_only))
            return {'alpaca':{start:{'open':100,'digest':'a'*64,'retrieved_at':self.cutoff-timedelta(days=1)},
                end:{'open':108 if symbol=='ZZZX' else 104,'digest':'b'*64,'retrieved_at':self.cutoff-timedelta(minutes=1)}}}
    monkeypatch.setattr(run_phase15b,'Context',Context)
    app=SimpleNamespace(data_dir=tmp_path)
    mature=datetime.fromisoformat(row['observation_windows']['20']['maturity_at'])
    before=run_phase15b.observe(app,mature-timedelta(seconds=1),p['version'],prospective_policy=p)
    assert before['due']==before['mark_rows_read']==0 and requested==[]
    after=run_phase15b.observe(app,mature,p['version'],prospective_policy=p)
    assert after['new_outcomes']==1 and after['mark_rows_read']==6 and len(requested)==3
    record=after['outcomes'][0]
    assert record['horizon_sessions']==20 and record['status']=='observed'
    assert record['cost_sensitivity']['75']['benchmark_relative_net']==pytest.approx({'IWM':.0325,'SPY':.0325})
    again=run_phase15b.observe(app,mature,p['version'],prospective_policy=p)
    assert again['new_outcomes']==0 and len(requested)==3


def test_registration_uses_full_discovery_roster_and_keeps_rejects(tmp_path,case,monkeypatch):
    from types import SimpleNamespace

    now,p,event,identity,view=case
    cal=exchange_calendars.get_calendar('XNYS')
    known={**event,'event_id':'previous','mode':'demonstration'}
    ctx=SimpleNamespace(cutoff=now,calendar=cal,identity=lambda *args:identity)
    monkeypatch.setattr(phase,'freeze_view',lambda *args:view)
    with Journal(tmp_path) as j:
        j.append([('candidate','known',known),('candidate','fresh',event)])
        rows,n,excluded=phase.register_daily(j,ctx,[known,event],p,{},lambda *args:{'status':'unavailable'},object())
        assert n==1 and sum(excluded.values())==1
        assert rows[1]['detector_disposition']=='rejected'
        assert rows[1]['arm_views']['hybrid']['relation']=='evidence_conflict'
        repeated=phase.register_daily(j,ctx,[known,event],p,{},lambda *args:{'status':'unavailable'},object())
        assert repeated[1]==0
        assert len(j.values('observation_registration'))==1
