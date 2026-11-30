from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import exchange_calendars
import pytest

from alpha_engine.disclosures.context import clock, paper_windows
from alpha_engine.disclosures.journal import Journal, digest
from alpha_engine.disclosures import prospective_references as ref
from test_phase20 import case


def windows():
    cal=exchange_calendars.get_calendar('XNYS')
    now=datetime(2026,11,30,22,tzinfo=UTC)
    return cal,now,paper_windows(cal,now)


def test_exact_economic_duplicate_and_overlapping_issuer_do_not_remove_events():
    _,now,w=windows(); p=ref.policy()
    ctx=SimpleNamespace(cutoff=now)
    a={'event_id':'A','cik':1,'economic_fingerprint':'contract','phase':'v1','families':[]}
    s={'cik':1}
    first=ref.freeze_reference(ctx,a,s,{},p,w,[],set(),None)
    prev={'event_id':'A','cik':1,'information_cutoff':now,'observation_windows':w,'phase23_reference':first}
    b={**a,'event_id':'B','phase':'v2'}
    second=ref.freeze_reference(ctx,b,s,{},p,w,[prev],set(),None)
    assert first['duplicate_of'] is None and first['capacity']=={'20':True,'40':True}
    assert first['control']['status']=='verified_control_discovery_scope_unavailable'
    assert second['episode_id']=='A' and second['duplicate_of']=='A'
    assert second['detector_version']=='v2' and second['capacity']=={'20':False,'40':False}
    other=ref.freeze_reference(ctx,{**b,'economic_fingerprint':'other'},s,{},p,w,[prev],set(),None)
    assert other['duplicate_of'] is None and other['episode_id']=='B'
    assert other['capacity']=={'20':False,'40':False}
    assert ref.freeze_reference(SimpleNamespace(cutoff=clock(p['activated_at'])-timedelta(seconds=1)),
                               b,s,{},p,w,[],set(),None) is None


def test_same_currency_and_accounting_basis_are_part_of_guidance_episode_key():
    a={'metric':'EPS','fiscal_period':'FY27','currency':'USD','accounting_basis':'GAAP','scope':'issuer',
       'new_range':[2,3],'comparison':'raised'}
    event=lambda fact:{'families':[{'family':'guidance_revision','observations':[fact]}]}
    assert ref.development_keys(event(a))!=ref.development_keys(event({**a,'accounting_basis':'adjusted'}))
    assert ref.development_keys(event(a))!=ref.development_keys(event({**a,'currency':'EUR'}))
    assert ref.development_keys(event(a))==ref.development_keys(event({**a,'comparison':'reiterated'}))


def test_controls_respect_receipts_cap_calipers_and_sic():
    _,now,w=windows(); p=ref.policy()
    scope={'expected_day':'2026-11-30','indexes':[{'day':'2026-11-30','source':{
        'sha256':'q'*64,'observed_at':now-timedelta(minutes=1)}}]}
    assert ref.eligible_source_scope({**scope,'errors':{'partial':1}},now) is None
    assert ref.eligible_source_scope(scope,now-timedelta(minutes=2)) is None
    identity={'cik':1,'ticker':'A','security_id':'a'}
    days=[x.date() for x in exchange_calendars.get_calendar('XNYS').sessions_in_range('2026-10-01','2026-11-30')][-21:]
    price={d:{'close':10.+(-1.)**i*.005,'volume':200_000,'digest':f'bar-{i}'} for i,d in enumerate(days)}
    candidate={'cik':2,'ticker':'B','security_id':'b','market_cap':120_000_000}
    def query(query,params):
        assert params[0]==days[-1] and params[1]==now and params[7]==['b']
        return [candidate]
    ctx=SimpleNamespace(cutoff=now,days=days,db=SimpleNamespace(query=query),
         industry_groups=lambda:{'73':[identity,candidate,{'cik':3,'security_id':'c'}]},
         identity=lambda cik,symbols:candidate,action_dates=lambda s:set(),series=lambda *a,**kw:{'alpaca':price})
    view={'quantitative':{'market':{'latest_session':days[-1],'daily_volatility_20_annualized':.016,
                                    'median_20_session_dollar_volume':2_000_000}},
          'provenance':{'valuation_share_basis':{'shares_availability_at':now,'market_cap':100_000_000}}}
    result=ref.freeze_reference(ctx,{'cik':1,'event_id':'event'},identity,view,p,w,[],{3},scope)
    assert result['control']['status']=='matched_as_of'
    assert result['control']['identity']['cik']==2 and len(result['control']['market_input_hashes'])==21
    view['quantitative']['market']['daily_volatility_20_annualized']=.001
    assert ref.freeze_reference(ctx,{'cik':1,'event_id':'event'},identity,view,p,w,[],{3},scope)['control']['status']=='no_control_passes_frozen_calipers'


def test_random_is_coverage_matched_precommitted_and_respects_cash(tmp_path):
    cal,now,w=windows(); p=ref.policy()
    entry=cal.session_open(w['20']['entry']).to_pydatetime(); maturity=clock(w['20']['maturity_at'])
    rows=[]
    with Journal(tmp_path) as j:
        # Journal fixture contains a legacy row plus two currently eligible observations and actual pre-entry decisions.
        j.append([('observation_registration','legacy',{'event_id':'old'})])
        for name,rank,net in [('selected','z',.1),('random','a',.2)]:
            r={'event_id':name,'observation_windows':w,'entry_at':entry,'phase23_reference':{
                  'capacity':{'20':True,'40':True},'random_order':{'20':rank,'40':rank},'control':{'status':'missing'}}}
            label={'cohort':p['phase20_cohort'],'event_id':name,'horizon_sessions':20,'status':'observed',
                   'observed_at':maturity,'cost_sensitivity':{str(b):{'benchmark_relative_net':{'IWM':net,'SPY':net}}
                                                       for b in p['cost_bps']}}
            j.append([('observation_registration',name,r),('observation_outcome',name+'.return',label)])
            for a in ('business','quantitative','hybrid'):
                if name=='selected' or a!='hybrid':
                    received=now
                else:
                    received=entry+timedelta(seconds=1)
                rows.append(('hybrid_arm_review',name+a,{'cohort':p['phase20_cohort'],'event_id':name,
                  'arm':a,'decision':'advance_diligence' if name=='selected' else 'abstain','received_at':received}))
        # The late hybrid review keeps the second case out of all three paired policy comparisons.
        j.append(rows)
        sample=ref.evaluate(j,p)['horizons'][20]
        assert sample['arm_0_canonical_capital_constrained']['slots']==2
        assert sample['coverage_matched_random_comparison']['business']['coverage_matched_random']['slots']==1
        assert sample['coverage_matched_random_comparison']['business']['arm']['closed_date_equal_weight_net_excess']['75']['IWM']==.1
        def timely(action):
            return [{**r,'received_at':now} if r.get('arm')=='hybrid' and r['event_id']=='random' else r
                    for r in j.values(action)]
        sample=ref.evaluate(SimpleNamespace(values=timely),p)['horizons'][20]['coverage_matched_random_comparison']['business']
        assert sample['coverage_matched_random']['slots']==sample['arm']['slots']==1
        assert sample['arm']['closed_date_equal_weight_net_excess']['75']['IWM']==pytest.approx(.05)
        assert sample['coverage_matched_random']['closed_date_equal_weight_net_excess']['75']['IWM']==pytest.approx(.10)


def test_matched_control_matures_once_with_two_original_marks(tmp_path,monkeypatch):
    cal,now,w=windows(); p=ref.policy(); app=SimpleNamespace()
    window=w['20']; start,end=map(date.fromisoformat,(window['entry'],window['exit']))
    checked=[]; s={'security_id':'c','ticker':'CTRL','cik':2}
    class MockContext:
        calendar=cal
        def __init__(self,*args):
            pass
        def __enter__(self):
            return self
        def __exit__(self,*args):
            pass
        def identity(self,*args):
            return s
        def action_dates(self,security):
            return set()
        def series(self,*args,**kwargs):
            checked.append(args)
            return {'alpaca':{start:{'open':100.,'digest':'a','retrieved_at':now},
                              end:{'open':102.,'digest':'b','retrieved_at':now}}}
    monkeypatch.setattr(ref,'Context',MockContext)
    mature=clock(window['maturity_at'])
    with Journal(tmp_path) as j:
        j.append([('observation_registration','event',{'event_id':'E','registered_at':now,'observation_windows':w,
                  'phase23_reference':{'policy_sha256':digest(p),'capacity':{'20':True,'40':False},
                  'control':{'status':'matched_as_of','identity':s}}})])
        assert ref.settle_controls(j,app,p,mature-timedelta(seconds=1))==0 and checked==[]
        assert ref.settle_controls(j,app,p,mature+timedelta(days=2))==1 and len(checked)==1
        assert ref.settle_controls(j,app,p,mature+timedelta(days=5))==0 and len(checked)==1
        assert j.values(ref.ACTION)[0]['raw_return']==pytest.approx(.02)


def test_outcome_blind_financial_definition_and_concentration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    from phase23_history import interval_coverage, same_basis

    a={'concept':'Revenue','period_start':date(2022,4,1),'period_end':date(2022,6,30)}
    b={'concept':'Revenue','period_start':date(2021,4,1),'period_end':date(2021,6,30)}
    assert same_basis(a,b)
    assert not same_basis(a,{**b,'concept':'Different definition'})
    assert not same_basis(a,{**b,'period_start':date(2021,2,1)})
    rules={'paired_cases':200,'issuers':85,'quarters':10,'years':3,'coverage':.75,
           'maximum_quarter_share':.25,'assumed_cluster_sd':.04,'stress_cluster_sd':.06,'maximum_mde':.025}
    pack=interval_coverage([{'cik':i,'decision_session':'2021-01-22'} for i in range(250)],rules,
                        {'power':{'two_sided_alpha':.05,'target_power':.8}},250,price=False)
    assert pack['numeric_checks']['paired_cases'] and not pack['numeric_gate_passed']
    assert pack['effective_information_upper_bound']==1 and not pack['numeric_checks']['power']


def test_reference_freezes_inside_new_phase20_registration_only(tmp_path,case,monkeypatch):
    from alpha_engine.disclosures import prospective_hybrid as hybrid

    now,p20,event,identity,view=case
    p=ref.policy()
    p['activated_at']=(now-timedelta(days=1)).isoformat()
    ctx=SimpleNamespace(cutoff=now,calendar=exchange_calendars.get_calendar('XNYS'),identity=lambda *args:identity)
    monkeypatch.setattr(hybrid,'freeze_view',lambda *args:view)
    with Journal(tmp_path) as j:
        j.append([('candidate','candidate',event)])
        run=lambda **kw:hybrid.register_daily(j,ctx,[event],p20,{},lambda *a:{'status':'unavailable'},
                                              object(),references=p,**kw)
        assert run(preview=True)[1]==0
        packet,n,_=run()
        assert n==1
        row=j.values('observation_registration')[0]
        assert row['phase23_reference']['policy_sha256']==digest(p)
        assert row['phase23_reference']['control']['status']=='verified_control_discovery_scope_unavailable'
        assert row['detector_disposition']=='rejected'
        assert all('phase23_reference' not in v['markdown'] for v in packet[0]['packets'].values())
        assert run()[1]==0
        assert len(j.values('observation_registration'))==1
