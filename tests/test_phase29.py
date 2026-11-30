from copy import deepcopy
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
import gzip
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import exchange_calendars
import pytest

from alpha_engine.data.normalization import TAGS
from alpha_engine.disclosures import business_state, continuous_learning, evidence_completion as phase, learning_store
from alpha_engine.disclosures import prospective_hybrid as daily
from alpha_engine.disclosures import multi_workflow
from alpha_engine.disclosures.context import paper_windows
from alpha_engine.disclosures.journal import Journal
from alpha_engine.insider.rules import NY
from test_phase20 import case
from test_phase28 import ASOF, LATEST, fact, statement


Q1=4*2026
Q2=Q1+1
Q3=Q1+2
OCF=TAGS['operating_cash_flow'][0]
CAPEX=TAGS['capital_expenditures'][0]


def period(slot,day):
    acc=f'0000000017-26-{slot:06d}'
    return {'slot':slot,'day':day,'accession':acc,'known_at':ASOF,'payload_sha256':'f'*64,
            'document_url':f'https://www.sec.gov/Archives/edgar/data/17/{acc.replace("-", "")}/report.htm'}


def raw(p,tag,n,start=None,*,unit='USD',identity='fixture',end=None):
    return {'accession':p['accession'],'concept':tag,'unit':unit,'value':Decimal(n),'period_start':start,
            'period_end':end or p['day'],'observation_id':f"{p['slot']}:{tag}:{identity}",
            'payload_sha256':'b'*64,'retrieved_at':ASOF,'availability_at':None}


def cash_example():
    periods={s:period(s,date(2026,m,d)) for s,m,d in ((Q1,3,31),(Q2,6,30),(Q3,9,30))}
    by={v['accession']:[raw(v,OCF,n,date(2026,1,1)),raw(v,CAPEX,cap,date(2026,1,1))]
        for v,n,cap in zip(periods.values(),(100,250,420),(10,35,55),strict=True)}
    return periods,by


def test_ytd_difference_recovers_signed_ocf_and_carries_both_original_clocks():
    periods,by=cash_example()
    rows,reasons,_=phase.reconcile(periods,by,{})
    q2={r['metric']:r for r in rows if r['slot']==Q2}
    assert q2['operating_cash_flow']['value']==150 and q2['capital_expenditures']['value']==25
    assert q2['operating_cash_flow']['start']==date(2026,4,1)
    assert q2['operating_cash_flow']['method']=='calculated_original_fiscal_ytd_difference'
    assert len(q2['operating_cash_flow']['inputs'])==2 and q2['operating_cash_flow']['known_at']==ASOF
    assert not reasons[Q2].get('operating_cash_flow')
    by[periods[Q2]['accession']][0]['value']=Decimal(70)
    rows,_,_=phase.reconcile(periods,by,{})
    assert next(r for r in rows if r['metric']=='operating_cash_flow' and r['slot']==Q2)['value']==-30


def test_scope_restatement_amendment_and_incompatible_currency_remain_missing():
    periods,by=cash_example(); p=periods[Q2]; acc=p['accession']
    acquisitions=next(k for k,v in phase.SCOPE.items() if v=='acquisition_cash_tag')
    by[acc].append(raw(p,acquisitions,80,date(2026,1,1)))
    rows,reasons,scope=phase.reconcile(periods,by,{})
    assert scope and not any(r['slot']==Q2 and r['metric']=='operating_cash_flow' for r in rows)
    assert reasons[Q2]['operating_cash_flow']=='cumulative_pair_reporting_scope_review'
    by[acc].pop()
    by[acc].append(raw(p,OCF,102,date(2026,1,1),end=periods[Q1]['day'],identity='revised'))
    assert phase.reconcile(periods,by,{})[1][Q2]['operating_cash_flow']=='cumulative_prior_amount_revised_in_current_filing'
    by[acc].pop()
    p['known_amendment']=True
    assert phase.reconcile(periods,by,{})[1][Q2]['operating_cash_flow']=='known_amendment_requires_reconciliation'
    p.pop('known_amendment'); by[acc][0]['unit']='EUR'
    assert phase.reconcile(periods,by,{})[1][Q2]['operating_cash_flow']=='incompatible_units'


def test_original_tax_inclusive_revenue_tag_is_preserved_and_conflicts_are_visible():
    periods,by=cash_example(); p=periods[Q2]; acc=p['accession']
    tag='RevenueFromContractWithCustomerIncludingAssessedTax'
    by[acc].append(raw(p,tag,100,date(2026,4,1)))
    rows,_,_=phase.reconcile(periods,by,{})
    rev=next(r for r in rows if r['metric']=='revenue')
    assert rev['concepts']==[tag] and rev['method']=='reported_exact_original_quarter_raw'
    by[acc].append(raw(p,tag,1,date(2026,4,1),identity='scale_disagreement'))
    rows,reasons,_=phase.reconcile(periods,by,{})
    assert not any(r['metric']=='revenue' for r in rows)
    assert reasons[Q2]['revenue']=='conflicting_original_values_or_tag_definitions'


def test_original_display_scale_and_financing_terms_are_separate_from_net_debt():
    periods,by=cash_example(); q4=Q3+1; p=period(q4,date(2026,12,31)); periods[q4]=p
    published=ASOF+timedelta(days=90)
    by[p['accession']]=[raw(p,'Revenues',100050000,date(2026,1,1))]
    table={'text':'CONDENSED CONSOLIDATED STATEMENT OF OPERATIONS (DOLLARS IN MILLIONS) '
                '(UNAUDITED) Three Months Ended Year Ended December 31, December 31, 2026 2025 2026 2025 '
                'Revenues $ 28.0 $ 20.0 $ 100.0 $ 80.0','id':'annual','url':p['document_url'],
                'accession':p['accession'],'sha256':'a'*64,'available_at':published.isoformat()}
    financing={**table,'text':'At September 30, 2026, we had $5.5 million in outstanding letters of credit and '
        'no outstanding borrowings under our revolving credit facility. On October 5, 2026, in connection with our acquisition '
        'of Widget Corp, we borrowed $80 million under our credit facility. Through November 19, 2026, '
        'we have repaid $20 million of the borrowings.'}
    rows,facility=phase.quarter_refs([table,financing],periods,by,{})
    assert rows[0]['value']==28e6 and rows[0]['known_at']==published
    assert rows[0]['same_release_comparative']['reported_growth_fraction']==.4
    assert facility[0]['net_disclosed_new_borrowing_usd']==60e6
    assert facility[0]['qualification']=='reported_facility_activity_not_total_net_debt'
    changed={**table,'text':table['text'].replace('$ 100.0','$ 1.0')}
    assert phase.quarter_refs([changed],periods,by,{})[0]==[]


def test_plan_prefers_scope_review_and_has_an_exact_bounded_sec_route():
    p=period(Q2,date(2026,6,30)); labeled=business_state.label(Q2)
    s={'statement':{'latest_period':labeled,'features':{'cash':{'value':4e6}}}}
    d={'gaps':{labeled:{'operating_cash_flow':'cumulative_pair_reporting_scope_review'}},'financing':[],
       'period_sources':{labeled:{'source_ready':True,'accession':p['accession'],'url':p['document_url']}}}
    result=phase.plan(s,d,{},ASOF)
    assert not result['targeted_request_urls'] and result['prioritized_gaps'][0]['importance']=='critical'
    assert any(r['route']=='local_scope_review' and r['interpretation_required'] for r in result['prioritized_gaps'])
    d['period_sources'][labeled]['source_ready']=False
    assert phase.plan(s,d,{},ASOF)['targeted_request_urls']==[p['document_url']]


def test_checkpoint_pending_confirmed_contradicted_and_unobservable():
    check={'kind':'issuer_guidance','metric':'revenue','period':'FY2027Q1','range':[110,120],
           'basis':'reported','unit':'USD','scope':'issuer_consolidated'}
    actual={'frozen_checkpoint':{'metric':'revenue','target_fiscal_period':'FY2027 Q1','quoted_issuer_range':[110,120]},
            'actual_source':{'accession':'q1'},'result':'within_range'}
    assert phase.checkpoint_status(check)['status']=='pending'
    assert phase.checkpoint_status(check,actual=actual)['status']=='confirmed'
    assert phase.checkpoint_status({**check,'period':'FY2027'},actual=actual)['status']=='pending'
    assert phase.checkpoint_status(check,actual={**actual,'result':'below_range'})['status']=='contradicted'
    rpo={'kind':'rpo_recognition','period':'2027-09-30','metric':'original_rpo'}
    assert phase.checkpoint_status(rpo,reported_through='2027-09-29')['status']=='pending'
    assert phase.checkpoint_status(rpo,actual=actual,reported_through='2027-09-30')['status']=='unobservable'


def test_fixture_filing_flows_through_capture_arms_settlement_and_learning(case,tmp_path,monkeypatch):
    now,p,event,identity,_=case
    journal_root=tmp_path/'event_intelligence/phase14'
    raw_root=journal_root.with_name('phase15')
    (raw_root/'payloads').mkdir(parents=True)
    accession=event['accession']
    accepted=event['acceptance_at'].replace(microsecond=0)
    source_url=f"https://www.sec.gov/Archives/edgar/data/17/{accession.replace('-', '')}/{accession}.txt"
    raw_html=(f"ACCESSION NUMBER: {accession}\nCONFORMED SUBMISSION TYPE: 8-K\n"
              f"<ACCEPTANCE-DATETIME>{accepted.astimezone(NY):%Y%m%d%H%M%S}\n"
              "<DOCUMENT>\n<TYPE>EX-99.1\n<FILENAME>press.htm\n<TEXT><p>Fixture management raised fourth "
              "quarter fiscal 2027 revenue guidance from US$80 million to US$100 million "
              "to US$100 million through US$120 million.</p></TEXT></DOCUMENT>").encode()
    h=sha256(raw_html).hexdigest()
    (raw_root/'payloads'/f'{h}.gz').write_bytes(gzip.compress(raw_html))
    source={'url':source_url,'sha256':h,'observed_at':event['first_local_observation'],
            'bytes':len(raw_html),'kind':'submission'}
    text=multi_workflow.earnings({'sources':[source],'accession':accession,'form':'8-K','archive':'phase15'},raw_root)
    family=multi_workflow.guidance(text,[])
    assert text['acceptance_at']==accepted
    assert family['status']=='research_worthy' and family['observations'][0]['fiscal_period']=='FY2027Q4'
    event={**event,'acceptance_at':accepted,'source_receipts':[source],'families':[family],'evidence':family['evidence'],
           'research_decision':'research_worthy','information_cutoff':now}
    cal=exchange_calendars.get_calendar('XNYS')
    periods,by=cash_example()
    recoveries,_,_=phase.reconcile(periods,by,{})
    base=statement()
    supplied=[r for r in recoveries if (r['slot'],r['metric'])==(Q2,'operating_cash_flow')]
    base['rows']=[r for r in base['rows'] if (r['slot'],r['metric'])!=(Q2,'operating_cash_flow')]
    base['rows'].append(fact(LATEST,'cash',30,start=None))
    ctx=SimpleNamespace(cutoff=now,calendar=cal,days=[],identity=lambda *args:identity,
          market=lambda *args,**kwargs:{'status':'eligible_market','latest_close':44.},
          finance=lambda *args:{},business_statement=lambda cik:base,
          complete_statement=lambda event,s:({**s,'rows':s['rows']+supplied},
                  {'recoveries':supplied,'financing':[],'gaps':{},'annual_original':None}))
    common={'revenue_b':.2,'operating_margin':.2,'operating_cash_to_ebit':.8,'capex_b':.01,'starting_cash_b':.02,
            'minimum_cash_b':.01,'new_debt_b':0.,'debt_repayments_b':0.,'new_equity_proceeds_b':0.,
            'starting_shares_b':.01,'incremental_shares_b':0.,'price_to_fcf':20.}
    assumptions={'cases':[{**common,'name':name} for name in ('downside','reference','upside')],
                 'available_at':now.isoformat(),'fiscal_period':'FY2027'}
    forecast={'status':'forecast','reconstructed_pre_disclosure':False,'target_slot':8107,'target_period':'FY2027 Q4',
              'model_version':'fixture-persistence','denominator_concept':'Revenues',
              'denominator_usd':90e6,'baseline_revenue_usd':108e6}
    learning=continuous_learning.policy()
    with Journal(journal_root) as journal:
        journal.append([('candidate','first-synthetic-candidate',event)])
        rows,n,excluded=daily.register_daily(journal,ctx,[event],p,{identity['ticker']:{'phase27_cash_assumptions':assumptions}},
                         lambda *args:forecast,(None,None,None,None,{'version':'fixture'}),learning=learning)
        assert n==1 and not excluded
        registration=rows[0]
        entry=daily.clock(registration['entry_at'])
        checkpoint=journal.values('business_forecast')[0]['economic_checkpoint']
        assert checkpoint['target_fiscal_period']=='FY2027 Q4'
        b,q,h=(registration['arm_views'][k] for k in ('business','quantitative','hybrid'))
        assert b['economic_assessment']['families']['guidance'][0]['absolute_revision']==20e6
        assert b['trajectory']['statement']['consecutive_growth_points']==8
        completion=b['evidence_completion']
        assert completion['historical_local_recovery_count']==1
        assert completion['evidence_plan']['prioritized_gaps'][0]['metric']=='same_date_cash_and_funded_debt'
        assert q['valuation']['cash_scenarios']['cases'][1]['implied_equity_value_per_share']==pytest.approx(44)
        assert not h['economic_expectations']['comparisons']  # Annual valuation and quarterly guidance have different periods.
        packets=registration['packets']
        assert 'Fixture management' in packets['business']['markdown']
        assert 'Fixture management' not in packets['quantitative']['markdown']
        assert 'cash_scenarios' not in packets['business']['markdown']
        assert 'Fixture management' in packets['hybrid']['markdown']
        for arm,ticket in packets.items():
            answer={**daily.project(ticket,('packet_id','packet_sha256','arm')),'isolated_evidence_only':True,
                    'decision':'abstain','reviewer':f'fixture {arm}','model_version':'fixture',
                    'thesis':'Fixture thesis','counter_thesis':'Fixture counterpoint','invalidation':'Fixture falsifier'}
            assert daily.arm_review(journal,p,answer,datetime.now(UTC))
        assert daily.evaluation(journal,p)['pre_entry_all_three_reviewed']==1
        assert entry>now and not registration['paper_approved']

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_phase15b
    from alpha_engine.disclosures import journal as journal_module

    def fixture_series(symbol,sid,start,end,*,alpaca_only,**kwargs):
        assert alpaca_only
        return {'alpaca':{s.date():{'open':105 if s.date()==end else 100,'high':110,'low':95,
                                   'digest':'a'*64,'retrieved_at':cal.session_open(s).to_pydatetime()}
                          for s in cal.sessions_in_range(str(start),str(end))}}

    class MarkContext:
        calendar=cal
        def __init__(self,*args): pass
        def __enter__(self): return self
        def __exit__(self,*exc): pass
        def identity(self,*args): return identity
        def action_dates(self,security): return set()
        series=staticmethod(fixture_series)

    monkeypatch.setattr(run_phase15b,'Context',MarkContext)
    app=SimpleNamespace(data_dir=tmp_path)
    earliest=daily.clock(registration['learning_windows']['5']['maturity_at'])
    maturity=daily.clock(registration['observation_windows']['20']['maturity_at'])

    class SettlementClock(datetime):
        @classmethod
        def now(cls,tz):
            return maturity.astimezone(tz)

    monkeypatch.setattr(journal_module,'datetime',SettlementClock)
    def observe(at):
        return run_phase15b.observe(app,at,p['version'],prospective_policy=p,learning_policy=learning)

    assert observe(earliest-timedelta(seconds=1))['mark_rows_read']==0
    assert observe(maturity)['new_outcomes']==3
    assert observe(maturity)['mark_rows_read']==0
    maturity=daily.clock(registration['observation_windows']['40']['maturity_at'])
    assert observe(maturity)['new_outcomes']==1
    with Journal(journal_root) as journal, learning_store.connect(tmp_path/'learning.duckdb') as db:
        assert learning_store.sync(db,journal.rows,learning)==len(journal.rows)
        assert learning_store.sync(db,journal.rows,learning)==0
        assert db.execute('SELECT count(*) FROM event_features').fetchone()[0]==1
        assert db.execute('SELECT count(*) FROM arm_reviews').fetchone()[0]==3
        assert db.execute('SELECT horizon FROM price_labels ORDER BY horizon').fetchall()==[(5,),(10,),(20,),(40,)]


def test_later_local_recovery_appends_without_rewriting_the_original_arms(case,tmp_path):
    now,p,event,identity,view=case; original_time=now-timedelta(minutes=10)
    e={**event,'information_cutoff':original_time,'first_local_observation':original_time-timedelta(minutes=5)}
    econ={'families':{},'financial_context':{'contradictions':[]},'missing':[]}
    base=statement()
    base['rows']=[r for r in base['rows'] if (r['slot'],r['metric'])!=(LATEST,'operating_cash_flow')]
    trajectory=business_state.freeze_state(base,e,econ,original_time)
    diag={'recoveries':[],'financing':[],'gaps':{},'annual_original':None}
    view['business']['trajectory']=trajectory
    view['business']['evidence_completion']=phase.assessment(trajectory,diag,econ,original_time)
    view['hybrid']['valuation_evidence_completion']={}
    cal=exchange_calendars.get_calendar('XNYS'); windows=paper_windows(cal,original_time)
    entry=cal.session_open(windows['20']['entry']).to_pydatetime(); learning=continuous_learning.policy()
    latest=deepcopy(base)
    recovered=next(r for r in statement()['rows'] if (r['slot'],r['metric'])==(LATEST,'operating_cash_flow'))
    recovered.update(known_at=now-timedelta(minutes=1),method='reported_exact_original_quarter_raw')
    latest['rows'].append(recovered)

    class Context:
        cutoff=now
        def business_statement(self,cik): return base
        def finance(self,cik): return {}
        def complete_statement(self,event,statement): return latest,{**diag,'recoveries':[recovered]}

    with Journal(tmp_path/'ledger') as journal:
        r,added=daily.register_event(journal,e,identity,view,p,original_time,original_time,windows,entry,
                                    {'status':'unavailable'},learning=learning,calendar=cal)
        assert added and r['learning_snapshot']['business_trajectory']['statement']['features']['operating_cash_flow'] is None
        assert 'evidence_completion' in r['packets']['business']['markdown']
        assert 'evidence_completion' not in r['packets']['quantitative']['markdown']
        with Journal(tmp_path/'independent-fixture') as dummy:
            assert phase.later_reviews(dummy,Context(),[],{}, {})=={}
        originals=journal.values('observation_registration')
        reviewed=phase.later_reviews(journal,Context(),originals,{e['event_id']:e},{})
        assert reviewed[e['event_id']]['previous_state_id']==trajectory['state_id']
        phase.later_reviews(journal,Context(),originals,{e['event_id']:e},{})
        assert len(journal.values('economic_evidence_update'))==1
        with learning_store.connect(tmp_path/'features.duckdb') as db:
            assert learning_store.sync(db,journal.rows,learning)==2
            orig=json.loads(db.execute('SELECT feature_values FROM event_features').fetchone()[0])
            later=json.loads(db.execute('SELECT payload FROM economic_evidence_updates').fetchone()[0])
            assert orig['business_trajectory']['statement']['features']['operating_cash_flow'] is None
            assert later['trajectory']['statement']['features']['operating_cash_flow']['value']==49
