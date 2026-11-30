from copy import deepcopy
from datetime import UTC, date, datetime, timedelta
import json

import exchange_calendars
import pytest

from alpha_engine.data.normalization import DDL
from alpha_engine.disclosures import business_state as state, continuous_learning, learning_store, prospective_hybrid as phase
from alpha_engine.disclosures.context import paper_windows
from alpha_engine.disclosures.journal import Journal
from test_phase20 import case


ASOF=datetime(2026,11,28,16,tzinfo=UTC)
LATEST=4*2026+2


def fact(slot,metric,value,**changes):
    year,q=divmod(slot,4)
    start=date(year,q*3+1,1)
    end=(date(year+1,1,1) if q==3 else date(year,q*3+4,1))-timedelta(days=1)
    original=f'{year}-{q}'
    return dict({'slot':slot,'metric':metric,'value':value,'unit':'USD','start':start,'end':end,
          'known_at':datetime.combine(end+timedelta(days=30),datetime.min.time(),UTC),'concepts':[metric],
          'version_id':f'{original}-{metric}','accession':original,'url':'https://www.sec.gov/example'},**changes)


def statement():
    rows=[fact(s,m,v) for i,s in enumerate(range(LATEST-11,LATEST+1)) for m,v in (
          ('revenue',100+10*i+2*i*i),('operating_income',40+2*i),('operating_cash_flow',60-i),('free_cash_flow',50-i))]
    return {'rows':rows,'scope':[],'status':'source_screened'}


def test_growth_trend_acceleration_and_compatible_cash_disagreement():
    raw=statement(); s=state.statement_state(raw,ASOF,17)
    f=s['features']
    revenues=[r['value'] for r in raw['rows'] if r['metric']=='revenue']
    y=revenues[-1]/revenues[-5]-1; previous=revenues[-2]/revenues[-6]-1
    assert f['revenue_growth_yoy']['value']==pytest.approx(y)
    assert f['revenue_growth_acceleration_pp']['value']==pytest.approx(100*(y-previous))
    assert f['cash_conversion']['value']==pytest.approx(49/62)
    assert f['revenue_growth_mad_pp']['value']>0 and f['positive_revenue_growth_share']['value']==1
    assert s['consecutive_growth_points']==8 and s['previous_fiscal_state_id']
    assert any('cash flow fell' in item['detail'] for item in state.state_evidence(s,{},[]))
    scope=fact(LATEST-1,'revenue',350)
    raw['scope']=[dict(scope,kind='acquisition_cash_tag')]
    tracked=state.statement_state(raw,ASOF,17)['features']
    assert tracked['revenue_growth_yoy']['qualification']=='reported_comparability_scope_warning'
    assert tracked['revenue_growth_trend_pp_per_quarter'] is None


def test_missing_or_incompatible_quarters_and_future_rows_are_not_filled():
    raw=statement()
    raw['rows']=[r for r in raw['rows'] if not (r['metric']=='revenue' and r['slot']==LATEST-1)]
    late=fact(LATEST-1,'revenue',200,known_at=ASOF+timedelta(seconds=1))
    raw['rows'].append(late)
    result=state.statement_state(raw,ASOF,17)
    assert result['features']['revenue_change_qoq'] is None
    assert result['features']['revenue_growth_acceleration_pp'] is None
    assert result['features']['revenue_growth_trend_pp_per_quarter'] is None
    assert late['version_id'] not in result['source_receipts']
    raw['rows'].append(fact(LATEST,'operating_income',-29,version_id='conflict'))
    conflicts=state.statement_state(raw,ASOF,17)
    assert conflicts['features']['operating_margin'] is None and conflicts['accounting_conflicts']


def test_sql_requires_raw_and_every_calendar_receipt(store):
    end=date(2026,9,30); start=date(2026,7,1); old=ASOF-timedelta(days=5); future=ASOF+timedelta(seconds=1)
    store.db.execute(DDL)
    store.db.execute("""INSERT INTO sec_normalized_v1 VALUES
        ('version',17,'revenue',2026,3,'quarter',?,?,'USD',100,'acc','acc',['calendar'],
         'reported_standalone','current_period',NULL,?,['input'],['Revenues'],1)""",[start,end,old])
    for acc,at in [('acc',old),('calendar',future)]:
        store.db.execute("""INSERT INTO filings(cik,accession,provider,form,filed_date,period_end,acceptance_at,document_url,
              payload_sha256,retrieved_at,ingested_at,source_url) VALUES (17,?,'sec','10-Q','2026-11-20',?,?,
              'https://www.sec.gov/example','filing-digest',?,?,'https://www.sec.gov/example')""",[acc,end,old,at,at])
    store.db.execute("""INSERT INTO fundamental_facts(observation_id,cik,provider,taxonomy,concept,unit,value_raw,period_start,
          period_end,accession,source_url,payload_sha256,retrieved_at,ingested_at)
          VALUES ('input',17,'sec','us-gaap','Revenues','USD','100',?,?,'acc','https://www.sec.gov/example','raw',?,?)""",
          [start,end,future,future])
    assert state.statement_inputs(store,17,ASOF)['rows']==[]
    store.db.execute("UPDATE fundamental_facts SET retrieved_at=?",[old])
    assert state.statement_inputs(store,17,ASOF)['rows']==[]
    store.db.execute("UPDATE filings SET retrieved_at=? WHERE accession='calendar'",[ASOF])
    read=state.statement_inputs(store,17,ASOF)['rows'][0]
    assert read['known_at']==ASOF and read['calendar_sources'][0]['accession']=='calendar'
    assert read['inputs']=={'input':'raw'}


def event_state_details(t, event):
    current=event['accession']; prior='0000000017-26-000003'
    proof=[{'accession':a,'available_at':(t-timedelta(minutes=1)).isoformat(),'url':'https://www.sec.gov/example'} for a in (current,prior)]
    return {'families':{'guidance':[{'metric':'revenue','fiscal_period':'FY2027','accounting_basis':'reported','currency':'USD',
            'scope':'issuer_consolidated','new_midpoint':150.0,'prior_comparison_basis':'original_earlier_issuer_release_same_period','sources':proof}]}}


def test_related_disclosures_keep_source_event_predecessor_and_deduplicate():
    e={'cik':17,'event_id':'one','accession':'current'}
    econ=event_state_details(ASOF,e)
    first=state.freeze_state(statement(),e,econ,ASOF)
    assert first['episode_links'][0]['kind']=='same_guidance_metric_and_window'
    later=ASOF+timedelta(hours=1)
    row={'cik':17,'event_id':'one','registered_at':ASOF,'first_local_observation':ASOF,'retrospective_forecast':False,
         'arm_views':{'business':{'trajectory':first}}}
    assert state.latest_prior([row],17,'two',ASOF,ASOF) is None
    admitted=state.latest_prior([row],17,'two',later,later)
    again=state.freeze_state(statement(),{**e,'event_id':'two'},econ,later,admitted)
    assert again['previous_state_id']==first['state_id'] and again['predecessor_basis']=='prior_prospective_state'
    assert again['episode_links'][0]['episode_id']==first['episode_links'][0]['episode_id']
    assert again['current_developments'][0]['first_event_id']=='one'
    assert again['current_developments'][0]['disposition']=='repeated_economic_evidence'
    assert len(again['economic_state'])==len(first['economic_state'])==1


def test_cross_family_link_requires_an_explicit_accession_in_current_original():
    older='0000000017-26-000017'; newer='0000000017-26-000025'
    url=f'https://www.sec.gov/Archives/edgar/data/17/{newer.replace("-", "")}/release.htm'
    source={'url':url,'sha256':'a'*64,'observed_at':ASOF.isoformat()}
    clause={'id':'proof','url':url,'sha256':'a'*64,'start':10,'end':175,
            'text':f'Revenue under the supply agreement disclosed in accession {older} is included in operating results.'}
    event={'cik':17,'accession':newer,'event_id':'new','acceptance_at':ASOF,'source_receipts':[source],'evidence':[clause]}
    previous={'source_accession':older,'episode_links':[],
              'economic_state':[{'facet':'contract','sources':[{'accession':older,'available_at':ASOF.isoformat()}]}]}
    related=state.episode_inputs(event,{'families':{}},ASOF,previous)
    assert related[0]['related_accession']==older and related[0]['kind']=='explicit_original_agreement_reference'
    event['evidence'][0]['text']='Revenue rose after a separate disclosure.'
    assert state.episode_inputs(event,{'families':{}},ASOF,previous)==[]


def test_forecast_and_issuer_checkpoint_resolve_only_compatible_original():
    f={'target_period':'FY2027 Q1','denominator_concept':'Revenues','denominator_usd':100,
       'baseline_revenue_usd':115,'baseline_growth':.15,'baseline_margin':.10,'recorded_at':ASOF}
    check={'metric':'revenue','target_fiscal_period':'FY2027Q1','currency':'USD','basis':'reported','scope':'issuer_consolidated',
           'quoted_issuer_range':[110,120],'sources':[{'available_at':ASOF.isoformat()}]}
    f['economic_checkpoint']=state.forecast_checkpoint({'checkpoints':[check]},f,ASOF)
    assert f['economic_checkpoint']['reported_fiscal_period']=='FY2027Q1'
    assert f['economic_checkpoint']['target_fiscal_period']==f['target_period']
    for period in ('FY2027','FY2027Q2','FY2027Q5'):
        assert state.forecast_checkpoint({'checkpoints':[{**check,'target_fiscal_period':period}]},f,ASOF) is None
    actual={'status':'observed_original','target_period':'FY2027 Q1','original_unit':'USD','original_concept':'Revenues',
            'published_proxy':ASOF+timedelta(days=31),'actual_revenue_usd':117,'actual_margin':.12,'source':{'accession':'reported'}}
    output=learning_store.link_business(f,actual)
    assert output['signed_errors_actual_minus_prediction']['revenue_yoy']==pytest.approx(.02)
    assert output['signed_errors_actual_minus_prediction']['operating_margin']==pytest.approx(.02)
    assert output['economic_checkpoint_result']['result']=='within_range'
    for wrong in [{'original_concept':'SalesRevenueNet'},{'published_proxy':ASOF},{'target_period':'FY2027 Q2'}]:
        result=learning_store.link_business(f,{**actual,**wrong})['economic_checkpoint_result']
        assert result['result']=='unresolved_original_scope_or_clock' and result['original_revenue_usd'] is None
    assert f['baseline_revenue_usd']==115 and f['economic_checkpoint']['quoted_issuer_range']==[110,120]


def test_valuation_suppresses_net_debt_when_cash_and_debt_are_from_different_periods():
    a={'available_at':ASOF.isoformat(),'period_end':'2026-09-30','accession':'original'}
    finance={'usd':{'cash':200e6,'debt':300e6},'lineage':{'cash':[a],'debt':[{**a,'period_end':'2025-09-30'}]}}
    v=phase.valuation_view({'latest_close':100.},finance,None,ASOF,None)
    assert v['observed_balance_as_of']=={'cash':'2026-09-30','debt':'2025-09-30'}
    assert 'net_debt_b' not in v['observed_metrics'] and v['net_debt_basis']
    finance['lineage']['debt']=[a]
    v=phase.valuation_view({'latest_close':100.},finance,None,ASOF,None)
    assert v['observed_metrics']['net_debt_b']==pytest.approx(.1)


def test_valuation_transition_separates_assumption_changes_and_dated_marks():
    def quantitative(period, margin, close, session):
        return {'valuation':{'cash_scenarios':{'fiscal_period':period,'cases':[{}, {'inputs':{'operating_margin':margin}},{}]}},
                'market':{'latest_close':close,'latest_session':session,'price_vendor':'alpaca'}}
    old=quantitative('FY2027',.10,30,'2026-11-20'); new=quantitative('FY2027',.15,40,'2026-11-27')
    prior={'identity':{'security_id':'issuer-class'},'arm_views':{'quantitative':old}}
    frozen={'state_id':'new-state','previous_state_id':'previous-state','assessment':[]}
    links=state.valuation_transition(frozen,new,prior,security_id='issuer-class')['sources_of_change']
    assert links['reference_cash_assumption_changes']['operating_margin']=={'prior_assumption':.10,'current_assumption':.15}
    assert links['dated_vendor_price_context']['previous']==30
    assert links['verified_state_id']=='new-state'
    new['valuation']['cash_scenarios']['fiscal_period']='FY2028'
    unrelated=state.valuation_transition(frozen,new,prior,security_id='different-class')['sources_of_change']
    assert not unrelated['compatible_prior_cash_case'] and unrelated['dated_vendor_price_context'] is None


def test_immutable_projection_and_arm_isolation(case,tmp_path):
    now,p,event,identity,view=case
    t=state.freeze_state(statement(),event,event_state_details(now,event),now)
    view['business']['trajectory']=t
    view['hybrid']['valuation_transition']=state.valuation_transition(t,view['quantitative'])
    cal=exchange_calendars.get_calendar('XNYS'); windows=paper_windows(cal,now)
    entry=cal.session_open(windows['20']['entry']).to_pydatetime()
    learning=continuous_learning.policy()
    with Journal(tmp_path/'journal') as journal:
        args=(journal,event,identity,view,p,now,now,windows,entry,{'status':'unavailable'})
        r,added=phase.register_event(*args,learning=learning,calendar=cal)
        assert added and not phase.register_event(*args,learning=learning,calendar=cal)[1]
        bodies={k:json.loads(v['markdown'].split('```json\n')[1].split('\n```')[0]) for k,v in r['packets'].items()}
        assert bodies['business']['business']==bodies['hybrid']['business']
        assert 'valuation_transition' in bodies['hybrid']['cross_check']
        assert bodies['quantitative']['quantitative']==bodies['hybrid']['quantitative']
        assert 'business_trajectory' not in bodies['quantitative']['quantitative']
        with learning_store.connect(tmp_path/'features.duckdb') as db:
            assert learning_store.sync(db,journal.rows,learning)==1
            assert learning_store.sync(db,journal.rows,learning)==0
            stored=json.loads(db.execute('SELECT feature_values FROM event_features').fetchone()[0])
            assert stored['business_trajectory']['state_id']==t['state_id']
    changed=deepcopy(t); changed['statement']['source_receipts']['late']={'known_at':(now+timedelta(seconds=1)).isoformat()}
    with pytest.raises(ValueError,match='postdates'):
        state.validate_state(changed,now)


def test_revised_checkpoint_appends_beside_original_forecast(case,tmp_path):
    now,p,event,identity,view=case
    check={'metric':'revenue','target_fiscal_period':'FY2027 Q1','currency':'USD','basis':'reported','scope':'issuer_consolidated',
           'quoted_issuer_range':[100,120],'sources':[{'available_at':now.isoformat()}]}
    view['business']['economic_assessment']={'families':{},'missing':[],'financial_context':{'contradictions':[]},'checkpoints':[check]}
    forecast={'status':'forecast','reconstructed_pre_disclosure':False,'target_slot':4*2027,'target_period':'FY2027 Q1',
              'model_version':'fixture','denominator_concept':'Revenues','denominator_usd':100,'baseline_growth':.1,
              'baseline_revenue_usd':110}
    cal=exchange_calendars.get_calendar('XNYS'); windows=paper_windows(cal,now)
    entry=cal.session_open(windows['20']['entry']).to_pydatetime()
    with Journal(tmp_path/'journal') as j:
        phase.register_event(j,event,identity,view,p,now,now,windows,entry,forecast)
        check['quoted_issuer_range']=[120,140]
        phase.register_event(j,{**event,'event_id':'new-id'},identity,view,p,now,now,windows,entry,forecast)
        assert len(j.values('business_forecast'))==1
        assert j.values('business_forecast')[0]['economic_checkpoint']['quoted_issuer_range']==[100,120]
        assert j.values('business_forecast_context_update')[0]['checkpoint']['quoted_issuer_range']==[120,140]
        with learning_store.connect(tmp_path/'features.duckdb') as db:
            assert learning_store.sync(db,j.rows,continuous_learning.policy())==4
            assert db.execute('SELECT count(*) FROM business_revisions').fetchone()==(1,)
