"""Fixtures for Phase 22 use isolated data and clocks."""
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
import json

import exchange_calendars
import pytest

from alpha_engine.disclosures import continuous_learning as learning, journal as source, learning_store as store
from alpha_engine.disclosures import prospective_hybrid as phase
from alpha_engine.disclosures.context import clock, paper_windows
from alpha_engine.disclosures.learning_train import authorize, purged_folds
from test_phase20 import case


@pytest.fixture
def enrolled(tmp_path,case):
    now,p20,event,identity,view=case
    p=learning.policy()
    event['information_cutoff']=now
    view['business']['families'][0]['facts'][0].update(midpoint_revision_fraction=.20,prior_accession='old')
    market=view['quantitative']['market']
    market.update(recent_returns={'20':{'asset':.08,'asset_minus_iwm':.04}},daily_volatility_20_annualized=.20,
                  median_20_session_dollar_volume=1e7,state_context={'beta':1.2,'regime':'low','market_volatility':.12})
    view['quantitative']['statistical_business_forecast'].update(baseline_growth=.15,baseline_margin=.10)
    view['provenance']['market_input_receipts']=[{'retrieved_at':now-timedelta(minutes=10),'sha256':'1'*64}]
    cal=exchange_calendars.get_calendar('XNYS')
    windows=paper_windows(cal,now)
    entry=cal.session_open(windows['20']['entry']).to_pydatetime()
    settings=SimpleNamespace(data_dir=tmp_path)
    root=tmp_path/'event_intelligence/phase14'
    with source.Journal(root) as j:
        forecast={'status':'unavailable'}
        r,n=phase.register_event(j,event,identity,view,p20,now,now,windows,entry,forecast,learning=p,calendar=cal)
        assert n==1
        assert phase.register_event(j,event,identity,view,p20,now,now,windows,entry,forecast,learning=p,calendar=cal)[1]==0
    return settings,root,p,p20,r,cal,identity,view


def test_source_version_features_and_unchanged_20_40(enrolled):
    _,root,p,_,r,cal,_,view=enrolled
    x=r['learning_snapshot']
    assert x['complete'] and x['missing_fields']
    assert x['values']['guidance_revision_fraction']==.20
    assert x['values']['market_beta']==1.2
    assert x['values']['backlog_growth'] is None
    assert r['observation_windows']==paper_windows(cal,r['discovery_cutoff'])
    assert set(r['learning_windows'])=={'5','10'}
    assert {w['entry'] for w in r['learning_windows'].values()}=={r['observation_windows']['20']['entry']}
    view['business']['families'][0]['facts'][0]['midpoint_revision_fraction']=.99
    with source.Journal(root) as j:
        frozen=j.values('observation_registration')[0]['learning_snapshot']
        assert frozen['values']['guidance_revision_fraction']==.20
    cutoff=clock(r['information_cutoff'])
    view['provenance']['market_input_receipts'][0]['retrieved_at']=cutoff+timedelta(seconds=1)
    with pytest.raises(ValueError,match='unavailable'):
        learning.freeze_features(view,cutoff,p)


def test_missed_windows_resolve_once_and_project(enrolled,tmp_path,monkeypatch):
    app,root,p,p20,r,cal,identity,_=enrolled
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_phase15b

    queries=[]
    class FixtureContext:
        def __init__(self,app,cutoff):
            self.calendar=cal
            self.cutoff=cutoff
        def __enter__(self):
            return self
        def __exit__(self,*exc):
            pass
        def identity(self,*args):
            return identity
        def action_dates(self,*args,**kwargs):
            return set()
        def series(self,ticker,sid,start,end,*,alpaca_only,include_range=False):
            queries.append((ticker,start,end,include_range))
            order=[x.date() for x in cal.sessions_in_range(str(start),str(end))]
            rows={d:{'open':100.,'high':115.,'low':89.,'digest':'a'*64,'retrieved_at':self.cutoff} for d in order}
            rows[end].update(open=107. if ticker==r['ticker'] else 102.,low=1.,high=300.)
            return {'alpaca':rows}

    class JournalClock(datetime):
        current=None
        @classmethod
        def now(cls,tz=None):
            return cls.current

    monkeypatch.setattr(run_phase15b,'Context',FixtureContext)
    start=clock(r['learning_windows']['5']['maturity_at'])
    assert run_phase15b.observe(app,start-timedelta(seconds=1),p20['version'],prospective_policy=p20,learning_policy=p)['due']==0
    assert queries==[]
    late=clock(r['observation_windows']['40']['maturity_at'])+timedelta(days=2)
    JournalClock.current=late+timedelta(seconds=1)
    monkeypatch.setattr(source,'datetime',JournalClock)
    receipt=run_phase15b.observe(app,late,p20['version'],prospective_policy=p20,learning_policy=p)
    assert receipt['new_outcomes']==4
    assert [row['horizon_sessions'] for row in receipt['outcomes']]==[20,40,10,5]
    primary=receipt['outcomes'][0]
    assert primary['mfe']==pytest.approx(.15) and primary['mae']==pytest.approx(-.11)
    assert primary['downside_tail_excursion'] and primary['positive_after_cost']['75']['IWM']
    assert primary['cost_sensitivity']['75']['benchmark_relative_net']['IWM']==pytest.approx(.0425)
    assert run_phase15b.observe(app,late,p20['version'],prospective_policy=p20,learning_policy=p)['new_outcomes']==0
    assert len(queries)==12
    with source.Journal(root) as j, store.connect(tmp_path/'test.duckdb') as db:
        assert store.sync(db,j.rows,p)==5
        assert store.sync(db,j.rows,p)==0
        assert db.execute('SELECT count(*) FROM event_features').fetchone()==(1,)
        assert db.execute('SELECT min(horizon),count(*) FROM price_labels').fetchone()==(5,4)
        assert db.execute('SELECT target FROM prospective_learning_v1').fetchone()[0]==pytest.approx(.0425)
        first=store.export(db,tmp_path)
        assert first['export_changed'] and first['rows']==1
        assert not store.export(db,tmp_path)['export_changed']
        assert db.execute('SELECT count(*) FROM read_parquet(?)',[str(tmp_path/'prospective-learning.parquet')]).fetchone()==(1,)


def test_projector_rolls_back_premature_label(enrolled,tmp_path,monkeypatch):
    _,root,p,_,r,_,_,_=enrolled
    w=r['learning_windows']['5']
    early=clock(w['maturity_at'])-timedelta(days=1)
    class JournalClock(datetime):
        @classmethod
        def now(cls,tz=None):
            return early
    monkeypatch.setattr(source,'datetime',JournalClock)
    with source.Journal(root) as j, store.connect(tmp_path/'invalid.duckdb') as db:
        j.append([('observation_outcome','early',{'cohort':p['prospective_cohort'],'event_id':r['event_id'],
                  'window':w,'horizon_sessions':5,'observed_at':early,'status':'observed'})])
        with pytest.raises(ValueError,match='maturity'):
            store.sync(db,j.rows,p)
        assert db.execute('SELECT count(*) FROM event_features').fetchone()==(0,)
        assert db.execute('SELECT count(*) FROM learning_checkpoint').fetchone()==(0,)


def test_missing_excursion_then_price_censor(enrolled,tmp_path,monkeypatch):
    app,root,p,p20,r,cal,identity,_=enrolled
    missing=learning.price_path_statistics({},[date(2026,11,27),date(2026,11,30)],10,11,p)
    assert missing['mae'] is None and missing['missing_excursion_sessions']==1
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_phase15b
    class FixtureContext:
        calendar=cal
        def __init__(self,*args):
            pass
        def __enter__(self):
            return self
        def __exit__(self,*exc):
            pass
        def identity(self,*args):
            return identity
        def action_dates(self,*args):
            return set()
        def series(self,*args,**kwargs):
            return {'alpaca':{}}
    monkeypatch.setattr(run_phase15b,'Context',FixtureContext)
    initial=clock(r['learning_windows']['5']['maturity_at'])
    first=run_phase15b.observe(app,initial,p20['version'],prospective_policy=p20,learning_policy=p)
    assert first['still_pending']==1 and first['new_outcomes']==0
    later=run_phase15b.observe(app,initial+timedelta(days=10),p20['version'],prospective_policy=p20,learning_policy=p)
    marked=later['outcomes'][0]
    assert marked['status']=='censored' and not marked['marks'] and not marked['cost_sensitivity']


def test_business_actual_errors_and_revision_receipt(tmp_path):
    t=datetime.now(UTC)-timedelta(days=10)
    f={'forecast_key':'F','event_id':'event','recorded_at':t,'denominator_usd':100,'baseline_revenue_usd':110,
       'baseline_growth':.10,'baseline_margin':.12,'all_revenue_baselines':{'persistence':.10,'trend':.15},
       'guidance':{'usd_range':[109,118]}}
    a={'forecast_key':'F','status':'observed_original','actual_revenue_usd':115,'original_revenue_value':'115.000000',
       'actual_margin':.11,'published_proxy':t+timedelta(days=1),'settled_at':t+timedelta(days=2)}
    rev={'revision_id':'v2','forecast_key':'F','available_at':t+timedelta(days=5),'value':'120.000000','version_id':'v2'}
    p=learning.policy()
    with source.Journal(tmp_path) as j, store.connect(tmp_path/'business.duckdb') as db:
        j.append([('business_forecast','forecast',f),('business_actual','out',a)])
        store.sync(db,j.rows,p)
        first=json.loads(db.execute('SELECT values_and_errors FROM business_outcomes').fetchone()[0])
        assert first['signed_errors_actual_minus_prediction']['revenue_yoy']==pytest.approx(.05)
        assert first['absolute_errors']['operating_margin']==pytest.approx(.01)
        assert first['guidance_range_met'] and first['qualitative_thesis_result'] is None
        assert first['revenue_and_margin_baselines']['trend']['absolute_error']==pytest.approx(0)
        j.append([('business_actual_revision','rev',rev)])
        store.sync(db,j.rows,p)
        assert json.loads(db.execute('SELECT values_and_errors FROM business_outcomes').fetchone()[0])==first
        assert db.execute('SELECT count(*) FROM business_revisions').fetchone()==(1,)


def test_readiness_rejects_outcomes_unavailable_at_asof(enrolled):
    _,_,p,_,r,cal,_,_=enrolled
    win=r['observation_windows']['20']
    mature=clock(win['maturity_at'])
    row={'maturity_at':mature,'entry_session':date.fromisoformat(win['entry']),'exit_session':date.fromisoformat(win['exit']),
         'feature_complete':True,'label_available_at':mature+timedelta(days=1),'outcome_status':'observed',
         'target':.05,'cik':1,'families':['guidance_revision']}
    assert learning.readiness([row],p,cal,mature)['usable_training_examples']==0
    late=learning.readiness([row],p,cal,mature+timedelta(days=1))
    assert late['usable_training_examples']==1 and late['nonoverlap']==1 and not late['readiness_passed']
    with pytest.raises(ValueError,match='readiness'):
        authorize(None,p,late,'digest')
    with pytest.raises(ValueError,match='Separate human approval'):
        authorize(None,p,{'readiness_passed':True},'digest')
    receipt={'approved':True,'reviewer':'fixture reviewer','dataset_sha256':'different',
             'policy_sha256':source.digest(p),'training_protocol':p['training_protocol']['id']}
    with pytest.raises(ValueError,match='exact'):
        authorize(receipt,p,{'readiness_passed':True},'digest')


def test_chronological_purge_excludes_overlapping_and_future_labels():
    def row(cik,forecast,entry,exit,label):
        return {'cik':cik,'forecast_at':forecast+'T00:00:00+00:00','entry_session':entry,'exit_session':exit,
                'label_available_at':label+'T00:00:00+00:00'}
    prior=row(1,'2026-01-02','2026-01-05','2026-02-04','2026-02-05')
    overlaps=row(2,'2026-03-01','2026-03-02','2026-04-02','2026-04-03')
    after=row(3,'2026-03-21','2026-03-23','2026-03-31','2026-04-04')
    test=row(4,'2026-04-01','2026-04-02','2026-05-04','2026-05-05')
    folds=purged_folds([prior,overlaps,after,test],{'minimum_train':1,'minimum_train_issuers':1})
    assert folds==[((2026,2),[prior],[test])]


def test_shadow_training_comparison_on_fixture_only():
    from alpha_engine.disclosures.learning_train import compare

    p=learning.policy()
    p['training_protocol'].update(minimum_train=2,minimum_train_issuers=2,minimum_validation=4,
                                 minimum_validation_quarters=2,bootstrap_replicates=10)
    cal=exchange_calendars.get_calendar('XNYS')
    rows=[]
    for j,t in enumerate((datetime(2026,1,9,21,tzinfo=UTC),datetime(2026,4,9,21,tzinfo=UTC),
                          datetime(2026,7,9,21,tzinfo=UTC),datetime(2026,10,9,21,tzinfo=UTC))):
        w=paper_windows(cal,t)['20']
        for cik in (1,2,3):
            rows.append({'event_id':f'{j}-{cik}','cik':cik,'forecast_at':t,'entry_session':date.fromisoformat(w['entry']),
                         'exit_session':date.fromisoformat(w['exit']),'entry_at':cal.session_open(w['entry']).to_pydatetime(),
                         'maturity_at':clock(w['maturity_at']),'label_available_at':clock(w['maturity_at'])+timedelta(days=1),
                         'target':(cik-2)*.02,'feature_values':{'insider_purchase_usd':cik*10_000,'return_20':cik/100}})
    approval={'approved':True,'reviewer':'fixture reviewer','dataset_sha256':'fixture',
              'policy_sha256':source.digest(p),'training_protocol':p['training_protocol']['id'],
              'independent_source_audit':{'cases':24,'agreement':1.,'critical_errors':0,'independent':True,
                                          'review_receipt_sha256':'a'*64}}
    authorize(approval,p,{'readiness_passed':True},'fixture')
    out=compare(rows,p,cal)
    assert out['evaluated_rows']==9
    assert out['deployment_status'].startswith('shadow_candidate_only')
    assert out['metrics']['hybrid']['selection_eligible_dates']==3
    assert out['metrics']['hybrid']['mae']<out['metrics']['zero_excess']['mae']
    assert out['hybrid_paired_differences']['zero_excess']['dependence_aware_sensitivity']['issuer_clusters']==3


def test_later_comparable_requires_matching_raw_receipt_and_never_resettles(tmp_path):
    from decimal import Decimal

    t=datetime.now(UTC)-timedelta(days=10)
    f={'forecast_key':'F','event_id':'event','cik':12,'fiscal_year':2026,'fiscal_quarter':2,'recorded_at':t,
       'denominator_start':'2025-04-01','denominator_end':'2025-06-30','denominator_concept':'Revenues',
       'denominator_usd':100,'baseline_revenue_usd':110,'baseline_growth':.10}
    a={'forecast_key':'F','status':'observed_original','actual_revenue_usd':115,'original_revenue_value':'115.00000',
       'original_period_start':'2026-04-01','original_period_end':'2026-06-30',
       'published_proxy':t+timedelta(days=1),'settled_at':t+timedelta(days=2)}
    available=t+timedelta(days=3)
    p=learning.policy()
    with store.connect(tmp_path/'raw.duckdb') as raw, source.Journal(tmp_path/'journal') as j:
        raw.execute("""
            CREATE TABLE sec_normalized_v1(cik INTEGER,accession TEXT,version_id TEXT,vintage TEXT,metric TEXT,
               value DECIMAL(38,9),unit TEXT,period_start DATE,period_end DATE,input_concepts TEXT[],
               input_observation_ids TEXT[],acceptance_proxy_at TIMESTAMPTZ, verified_available_at TIMESTAMPTZ,
               fiscal_year INTEGER,fiscal_quarter INTEGER,period_kind TEXT,method TEXT);
            CREATE TABLE filings(cik INTEGER,accession TEXT,provider TEXT,document_url TEXT,payload_sha256 TEXT,
               acceptance_at TIMESTAMPTZ,retrieved_at TIMESTAMPTZ);
            CREATE TABLE fundamental_facts(observation_id TEXT,cik INTEGER,accession TEXT,provider TEXT,taxonomy TEXT,
               concept TEXT,unit TEXT,period_start DATE,period_end DATE,value_raw TEXT,retrieved_at TIMESTAMPTZ,payload_sha256 TEXT);
        """)
        raw.execute("""INSERT INTO sec_normalized_v1 VALUES
             (12,'amended','v2','amendment','revenue',120,'USD','2026-04-01','2026-06-30',['Revenues'],['raw1'],?,NULL,
              2026,2,'quarter','reported_standalone')""",[available])
        raw.execute("INSERT INTO filings VALUES (12,'amended','sec','original link','filing sum',?,?)",[available,available])
        def query(sql,args):
            res=raw.execute(sql,args)
            return [dict(zip([col[0] for col in res.description],row)) for row in res.fetchall()]
        db=SimpleNamespace(query=query)
        j.append([('business_forecast','f',f),('business_actual','a',a)])
        now=datetime.now(UTC)
        assert store.revision_receipts(j,db,now)==0
        raw.execute("""INSERT INTO fundamental_facts VALUES
            ('raw1',12,'amended','sec','us-gaap','Revenues','USD','2026-04-01','2026-06-30','120.00000',?,'raw sum')""",[available])
        assert store.revision_receipts(j,db,now)==1
        assert store.revision_receipts(j,db,now)==0
        revision=j.values('business_actual_revision')[0]
        assert Decimal(revision['value'])==120 and revision['changes_original_value']
        assert revision['raw_observation_sha256']=='raw sum'
        with store.connect(tmp_path/'derived.duckdb') as derived:
            store.sync(derived,j.rows,p)
            original=json.loads(derived.execute('SELECT values_and_errors FROM business_outcomes').fetchone()[0])
            assert original['actuals']['revenue_usd']==115
            assert derived.execute('SELECT count(*) FROM business_revisions').fetchone()==(1,)
