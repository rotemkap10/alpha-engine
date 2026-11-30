from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import phase25h_insiders as insiders
    import phase25h_market as market
    return insiders,market


def test_daily_wait_skips_the_short_session_after_thanksgiving(tools):
    _, market=tools
    cal=market.make_calendar()
    shape=market.make_window(date(2022,11,23),cal,20)
    assert shape['waiting_session']==date(2022,11,28)
    assert shape['decision_session']==date(2022,11,29)
    assert shape['last_trailing_session']==date(2022,11,25)
    assert shape['exit_index']-shape['entry_index']==20
    assert shape['hold_maturity_at'].date()<date(2023,1,1)
    assert market.make_window(date(2022,12,5),cal,20) is None


def test_original_filing_date_requires_concordance_but_is_administrative_only(tools):
    insider,_=tools
    day=date(2020,6,4)
    filing={'filing_date':day,'acceptance_at':datetime(2020,6,4,22,15,tzinfo=UTC),
            'accession':'0000000100-20-000001'}
    good=b'<SEC-HEADER>\nACCESSION NUMBER: 0000000100-20-000001\n'
    assert insider.administrative_date(filing,good,{day})==day
    assert insider.administrative_date(filing,good,{date(2020,6,3)}) is None
    assert insider.administrative_date(filing,b'',{day}) is None


def test_linked_plan_and_abbreviated_security_rules_preserve_distinct_dispositions(tools):
    insider,_=tools
    filing={'form':'4','plan_10b5_1':None,'remarks':None}
    owner=(44,'Owner','Director',None,None,True,False,False)
    base={'derivative':False,'code':'P','direction':'A','ownership':'D','value':Decimal('1200'),
          'transaction_date':date(2021,1,4),'equity_swap':False,'security_title':'Common Stock',
          'refs':['F1'],'evidence':'open-market purchase.'}
    assert insider.classification_for_original(filing,[owner],base)=='verified_direct_open_market'
    assert insider.classification_for_original(filing,[owner],dict(base,security_title='Common'))=='common_title_date_or_cash_unverified'
    plan=dict(base,evidence='open market purchase pursuant to a trading plan intended to comply with rule 10b5-1.')
    assert insider.classification_for_original(filing,[owner],plan)=='automatic_plan_identified'
    assert insider.classification_for_original(filing,[owner],dict(base,evidence='',refs=[]))=='code_p_lacks_explicit_open_market_evidence'


def test_case_dedup_ignores_future_amendments_and_counts_duplicate_economic_lines(tools):
    _,market=tools
    cal=market.make_calendar()
    spec={'publication':{'horizon_sessions':20},'ownership':{'episode_sessions':5}}
    examples=[
        {'event_id':'one','cik':1,'owner_cik':2,'administrative_date':date(2020,6,4),
         'known_matching_amendment_dates':[date(2020,9,1)],'economic_purchase_fingerprints':['original']},
        {'event_id':'two','cik':1,'owner_cik':2,'administrative_date':date(2020,7,4),
         'economic_purchase_fingerprints':['original']},
        {'event_id':'three','cik':2,'owner_cik':2,'administrative_date':date(2020,7,4),
         'known_matching_amendment_dates':[date(2020,7,5)],'economic_purchase_fingerprints':['other']},
    ]
    keeping,removed=market.compress(examples,cal,'administrative_date',spec)
    assert [r['event_id'] for r in keeping]==['one']
    assert removed=={'repeated_original_economic_purchase':1,'prior_visible_amendment_unresolved':1}


def test_assurance_has_no_posterior_for_zero_information_and_shrinkage_is_explicit(tools):
    _,market=tools
    design={'working_block_sd_bp':[400],'maximum_working_likelihood_half_width_bp':75,
            'prior_true_effect_sd_bp':[25,50,100],'practical_gross_effect_bp':[0,75,150]}
    empty=market.resolution(0,design)
    assert 'posterior_95pct_half_width_bp' not in empty[0]
    checked=market.resolution(10,design)
    assert checked[0]['minimum_effective_units_for_75bp_likelihood_half_width']==110
    assert checked[0]['posterior_sample_weight']<checked[1]['posterior_sample_weight']<checked[2]['posterior_sample_weight']
    for row in checked:
        power=row['conditional_assurance_posterior_lower_bound_gt_zero']
        assert 0<power['0']<power['75']<power['150']<1
