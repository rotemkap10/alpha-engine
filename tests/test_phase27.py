from copy import deepcopy
from datetime import UTC, datetime, timedelta
import json

import exchange_calendars
import pytest

from alpha_engine.disclosures import continuous_learning, economic_intelligence as econ, learning_store, prospective_hybrid as phase
from alpha_engine.disclosures.context import paper_windows
from alpha_engine.disclosures.journal import Journal
from alpha_engine.disclosures.valuation import cash_scenarios
from test_phase20 import case


CUTOFF = datetime(2026, 11, 28, 16, tzinfo=UTC)
ACC = '0000000017-26-000004'
OLDER = '0000000017-25-000003'


def proof(event, key, text, accession=ACC, observed=CUTOFF):
    url = f"https://www.sec.gov/Archives/edgar/data/17/{accession.replace('-', '')}/original.htm"
    sha = 'b'*64 if accession==ACC else 'a'*64
    event['evidence'].append(dict(id=key, text=text, url=url, sha256=sha, start=len(key), end=len(key)+len(text)))
    event['source_receipts'].append(dict(url=url,sha256=sha,observed_at=observed))


def example(*families):
    return dict(accession=ACC, acceptance_at=CUTOFF-timedelta(days=2), first_local_observation=CUTOFF,
                cik=17, mode='prospective', families=list(families), evidence=[], source_receipts=[])


def guidance(**overrides):
    return dict({'comparison':'raised','metric':'revenue','accounting_basis':'reported','currency':'USD',
                 'scope':'issuer_consolidated','fiscal_period':'FY2027','prior_range':[80e6,100e6],
                 'new_range':[100e6,120e6],'evidence_ids':['current','earlier'],'prior_accession':OLDER}, **overrides)


def test_guidance_preserves_basis_censors_late_evidence_and_nonpositive_base():
    f = {'family':'guidance_revision','observations':[guidance(),guidance(metric='operating_profit',
                                                   prior_range=[-2e6,0],new_range=[1e6,3e6])]}
    e = example(f)
    proof(e,'current','Current consolidated issuer full-year guidance.')
    proof(e,'earlier','Earlier consolidated issuer guidance.',OLDER)
    result = econ.assess_business(e,{},CUTOFF)
    rec, profit = result['families']['guidance']
    assert rec['absolute_revision']==20e6 and rec['revision_fraction']==pytest.approx(2/9)
    assert profit['absolute_revision']==3e6 and profit['revision_fraction'] is None
    assert result['families']['implied_guidance_margins'][0]['new_implied_margin']==pytest.approx(2/110)
    assert result['checkpoints'][0]['target_fiscal_period']=='FY2027'
    assert {r['accession'] for r in rec['sources']}=={ACC,OLDER}
    e['source_receipts'][-1]['observed_at']=CUTOFF+timedelta(seconds=1)
    assert econ.assess_business(e,{},CUTOFF)['families']['guidance']==[]


def test_contract_annualization_uses_full_term_floor_supplier_and_declared_cash_assumptions():
    e=example({'family':'commercial_agreement','observations':{'direction':{'status':'issuer_sells_or_supplies','evidence':['terms']},
        'terms':{'duration':{'evidence':['terms']}},'amounts':[{'amount':'80000000','currency':'USD','kind':'guaranteed_minimum','source':'terms'}]}})
    proof(e,'terms','The company agreed to supply. It has a guaranteed minimum of US$80 million over the entire initial term. The contract has an initial term of eight years.')
    assumption={'accession':ACC,'available_at':CUTOFF.isoformat(),'incremental_operating_margin':.20,'ocf_per_operating_income':.80,'annual_capex_usd':100_000}
    args=(e,{},CUTOFF)
    val=econ.assess_business(*args,contract_assumptions=assumption)['families']['contract']
    assert val['initial_term_years']==8
    assert val['reported_amounts'][0]['annualized_commitment_scenario_usd']==10e6
    assert val['reported_amounts'][0]['quoted_amount_to_ttm_revenue'] is None
    assert val['incremental_assumption_scenario']['scenario_annual_cash_after_capex_usd']==1.5e6
    e['evidence'][0]['text'] += ' The amount is conditional on approval.'
    assert econ.assess_business(*args,contract_assumptions=assumption)['families']['contract']['incremental_assumption_scenario'] is None
    e['families'][0]['observations']['direction']['status']='issuer_buys_or_procures'
    assert econ.assess_business(*args)['families']['contract']['reported_amounts'][0]['annualized_commitment_scenario_usd'] is None


def test_rpo_revenue_scale_and_reported_non_enforceable_components():
    shared={'dates':['September 30, 2026','September 30, 2025'],'period_basis':'dated_fiscal_year_over_year',
            'comparison':'material_reported_yoy_growth','basis':'issuer_reported_as_presented','currency':'reported_dollars',
            'evidence_ids':['head','total','old']}
    prior={'accession':OLDER,'matches_new_report_comparative':True,'accepted_at':(CUTOFF-timedelta(days=365)).isoformat()}
    rows=[dict(shared,metric='remaining_performance_obligations',current=400e6,previous=200e6,previous_original={**prior,'reported_value':200e6}),
          dict(shared,metric='backlog',current=500e6,previous=250e6,previous_original={**prior,'reported_value':250e6})]
    e=example({'family':'business_acceleration','observations':rows})
    proof(e,'head','(DOLLARS IN MILLIONS) Remaining Performance Obligations Agreements without an enforceable obligation (1) Backlog')
    proof(e,'total','Total $ 400.0 $ 100.0 $ 500.0 $ 350.0 $ 75.0 $ 425.0 $ 200.0 $ 50.0 $ 250.0')
    proof(e,'old','Previously reported 200 and 250 million.',OLDER)
    proof(e,'annual','CONDENSED CONSOLIDATED STATEMENT OF OPERATIONS (DOLLARS IN MILLIONS, EXCEPT PER SHARE DATA) '
          '(UNAUDITED) Three Months Ended Year Ended September 30, September 30, 2026 2025 2026 2025 Revenues $ 400 $ 250 $ 800 $ 700')
    proof(e,'sched','We expect to recognize approximately 60% of our remaining performance obligations as revenue in the next 12 months.')
    # Pronouns outside the registered recognition grammar only yield a source excerpt.
    result=econ.assess_business(e,{},CUTOFF)['families']['operations']
    assert result['balances'][0]['reported_growth_fraction']==1.
    assert result['balances'][0]['ttm_revenue_fraction']==.5
    assert result['backlog_components']['non_enforceable_current_fraction']==.2
    assert result['recognition_schedule'] is None
    e['evidence'][-1]['text']=e['evidence'][-1]['text'].replace('our remaining','the remaining')
    assert econ.assess_business(e,{},CUTOFF)['families']['operations']['recognition_schedule']['months']==12
    e['evidence'][-1]['text']='No direct percentage in this filing.'
    proof(e,'schedule-10k','At September 30, 2026, we had remaining performance obligations of $400,000. The Company expects to recognize revenue '
          'on approximately $240,000 of the remaining performance obligations over the next 12 months.',OLDER)
    result=econ.assess_business(e,{},CUTOFF)['families']['operations']['recognition_schedule']
    assert result['reported_expected_fraction']==.6 and result['sources'][0]['accession']==OLDER
    e['evidence'][-1]['text']=e['evidence'][-1]['text'].replace('September 30','August 31')
    assert econ.assess_business(e,{},CUTOFF)['families']['operations']['recognition_schedule'] is None
    rows[0]['previous_original']['reported_value']=.2 # An unverified unit-scale case.
    rejected=econ.assess_business(e,{},CUTOFF)['families']['operations']
    assert [r['metric'] for r in rejected['balances']]==['backlog'] and rejected['backlog_components'] is None


def test_insider_plan_and_late_prior_history_do_not_enter_purchase_features():
    raw={'status':'verified_direct_open_market','owner_cik':99,'relationship':'Director','cash_value':'1000',
         'inferred_before':'100','disclosed_shares_after':'120','shares':'20','share_increase_fraction':.2,
         'reference_ids':['line'],'transaction_key':['underlying','date'],'ownership':'D'}
    e=example({'family':'insider_buying','observations':[raw,{**raw,'status':'automatic_plan_identified'}]})
    proof(e,'line','Original ownership transaction evidence.')
    prev=example({'family':'insider_buying','observations':[raw]})
    prev.update(accession=OLDER,acceptance_at=CUTOFF-timedelta(days=8))
    proof(prev,'line','Prior ownership transaction evidence.',OLDER,CUTOFF-timedelta(days=7))
    future=deepcopy(prev); future['source_receipts'][0]['observed_at']=CUTOFF+timedelta(seconds=1)
    r=econ.assess_business(e,{},CUTOFF,[prev,deepcopy(prev),future])['families']
    assert r['insiders'][0]['purchase_to_prior_direct_holdings']==.2 and r['insiders'][1]['purchase_value_usd'] is None
    assert r['observed_insider_history']['observed_prior_purchases_14_days']==1
    assert econ.assess_business(e,{},CUTOFF,[future])['families']['observed_insider_history']['observed_prior_purchases_14_days']==0


def test_cash_case_financing_dilution_sensitivity_and_expectation_period_guard():
    common={'revenue_b':.2,'operating_margin':.2,'operating_cash_to_ebit':.8,'capex_b':.01,'starting_cash_b':.02,
        'minimum_cash_b':.01,'new_debt_b':0.,'debt_repayments_b':0.,'new_equity_proceeds_b':0.,'starting_shares_b':.01,
        'incremental_shares_b':0.,'price_to_fcf':20.}
    cases=[{**common,'name':'downside','debt_repayments_b':.10},{**common,'name':'reference'},{**common,'name':'upside','incremental_shares_b':.002}]
    output=cash_scenarios(44.,{'cases':cases,'available_at':CUTOFF.isoformat(),'fiscal_period':'FY2027'})
    low,ref,high=output['cases']
    assert low['unfunded_cash_gap_b']>0 and low['implied_equity_value_per_share'] is None
    assert ref['implied_equity_value_per_share']==pytest.approx(44) and high['implied_equity_value_per_share']<44
    assert output['reverse_reference']['required_revenue_b']==pytest.approx(.2)
    assert output['reference_mechanical_price_sensitivity']['one_hundred_million_more_capex']==pytest.approx(-200)
    e=example({'family':'guidance_revision','observations':[guidance(prior_accession=None,evidence_ids=['current'])]})
    proof(e,'current','Issued FY27 full-year guidance.')
    a=econ.assess_business(e,{},CUTOFF)
    assert econ.compare_expectations(a,{'cash_scenarios':output})['comparisons'][0]['required_less_guidance_b']==pytest.approx(.09)
    output['fiscal_period']='FY2028'
    assert econ.compare_expectations(a,{'cash_scenarios':output})['comparisons']==[]


def test_isolated_packets_and_immutable_learning_projection(case, tmp_path):
    now,p,event,identity,view=case
    e=example({'family':'guidance_revision','observations':[guidance(prior_accession=None,evidence_ids=['current'])]})
    proof(e,'current','Issuer full year guidance is from an original evidence span.')
    view['business']['economic_assessment']=econ.assess_business(e,{},now)
    view['hybrid']['economic_expectations']={'comparisons':[],'missing':[]}
    p22=continuous_learning.policy()
    cal=exchange_calendars.get_calendar('XNYS')
    windows=paper_windows(cal,now); entry=cal.session_open(windows['20']['entry']).to_pydatetime()
    event['information_cutoff']=now
    with Journal(tmp_path/'journal') as j:
        r,_=phase.register_event(j,event,identity,view,p,now,now,windows,entry,{'status':'unavailable'},learning=p22,calendar=cal)
        packets={k:json.loads(v['markdown'].split('```json\n')[1].split('\n```')[0]) for k,v in r['packets'].items()}
        assert 'economic_analysis' in packets['business']['business']
        assert 'economic_expectations' not in packets['quantitative']['quantitative']
        assert packets['hybrid']['business']==packets['business']['business']
        assert packets['hybrid']['quantitative']==packets['quantitative']['quantitative']
    with Journal(tmp_path/'journal') as j, learning_store.connect(tmp_path/'fixture.duckdb') as db:
        assert learning_store.sync(db,j.rows,p22)==1
        assert learning_store.sync(db,j.rows,p22)==0
        data=json.loads(db.execute('SELECT feature_values FROM event_features').fetchone()[0])
        assert data['event_economics']['version']==econ.VERSION
        assert data['event_economics']['values']['reported_rpo_yoy_fraction'] is None
    malformed=deepcopy(r['learning_snapshot']['event_economics'])
    malformed['business_assessment']['checkpoints'].append({'available_at':(now+timedelta(seconds=1)).isoformat()})
    with pytest.raises(ValueError,match='postdates'):
        econ.validate_snapshot(malformed,now)
