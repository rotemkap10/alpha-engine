from datetime import UTC,date,datetime,time,timedelta
from decimal import Decimal

import numpy as np
import pytest

from alpha_engine.features.historical_eligibility import REQUIREMENTS
from alpha_engine.features.inflection import evaluate,financial_score_inputs,load_policy
from alpha_engine.insider.text_compare import extract,compare


def inputs(revenue,operating,flow,capex,accession):
    values={"revenue":revenue,"operating_income":operating,"operating_cash_flow":flow,
            "capital_expenditures":capex,"free_cash_flow":flow-capex}
    return {k:{"value":Decimal(v),"accession":accession,"input_concepts":[k]} for k,v in values.items()}


def test_accounting_pass_uses_signed_fcf_margin_and_comparable_revenue():
    current=inputs(120,24,9,12,"new")
    old=inputs(100,10,0,15,"old")
    prev=inputs(99,10,10,2,"prev")
    prior=inputs(90,10,10,2,"prior")
    result,reason=financial_score_inputs(current,old,prev,prior)
    assert reason is None
    assert result[0]==pytest.approx((0.10,0.10,0.125))
    current["free_cash_flow"]["value"]=Decimal(999)
    assert financial_score_inputs(current,old,prev,prior)[1]=="free_cash_flow_reconciliation_failed"
    old["operating_income"]["input_concepts"]=["income_before_tax"]
    assert financial_score_inputs(current,old,prev,prior)[1]=="different_accounting_concept_basis"


def test_no_numeric_outcome_loader_for_censored_or_unqualified_candidates():
    gate=load_policy()
    ran=[]
    def should_never_run(rows):
        ran.extend(rows)
        raise AssertionError("An underpowered or locked panel must not load outcomes")
    data=[{"decision":date(2022,11,1),"maturity":date(2023,1,2),
           "evidence":dict.fromkeys(REQUIREMENTS,True)}]
    result=evaluate(data,gate,should_never_run)
    assert result["status"]=="readiness_gate_failed"
    assert not result["outcomes_accessed"] and not ran


def test_qualified_synthetic_interaction_and_matched_benchmark():
    policy={**load_policy(),"readiness_minimum_monthly_dates":2,"readiness_minimum_issuers":5,
            "readiness_minimum_occupied_holding_blocks":2,"minimum_names_per_corner_per_date":2,
            "bootstrap_replicates":49}
    data=[]
    rates={}
    proposed={(1,-1):0.10,(1,1):0.06,(-1,-1):0.04,(-1,1):0.03}
    for t in range(4):
        day=date(2021,1,4)+timedelta(days=95*t)
        for i,(fund,prior) in enumerate(proposed):
            for n in range(2):
                sid=f"{i}-{n}"
                rates[(sid,day)]=(proposed[(fund,prior)],0.02)
                data.append({"security_id":sid,"cik":i*2+n,"decision":day,"maturity":day+timedelta(days=85),
                             "entry":day+timedelta(days=1),"exit":day+timedelta(days=84),
                             "session_index":t*65,"component_values":[fund]*3,
                             "available_at":datetime.combine(day-timedelta(days=1),time(12),UTC),
                             "prior_price_through":day-timedelta(days=1),
                             "certified_prior_excess":prior,"evidence":dict.fromkeys(REQUIREMENTS,True)})
    result=evaluate(data,policy,lambda rows:rates)
    assert result["outcomes_accessed"]
    assert result["contrasts"]["primary"]["60"]["effect"]==pytest.approx(0.03)
    assert result["cost_sensitivity"]["corner_B_costs"]["40"]==pytest.approx(0.076)
    assert result["fundamental_quintiles_on_matched_corner_sample"]["4"]["issuer_months"]==16
    assert np.isfinite(result["rank_ic"]["effect"])
    rates[(data[0]["security_id"],data[0]["decision"])]=(0.10,.25)
    with pytest.raises(ValueError,match="Benchmark"):
        evaluate(data,policy,lambda rows:rates)


def test_repeated_ixbrl_tag_and_running_part_header():
    html="""<ix:nonnumeric name="dei:DocumentType">10-K</ix:nonnumeric>
    <ix:nonnumeric name="dei:DocumentType">10-K</ix:nonnumeric>
    <h1>PART II</h1><h2>Item 7. Management’s Discussion and Analysis</h2>
    <p>Operating performance is described here with additional detail about margin and the revenue mix.</p>
    <h1>PART II</h1>
    <p>Capital spending and demand commentary are continued on this page of the same document.</p>
    <h2>Item 7A. Quantitative Risks</h2>"""
    tags,result=extract(html,"10-K")
    text=result["md_and_a"]
    assert tags["dei:documenttype"]=="10-K"
    assert text["next_heading"].text.startswith("Item 7A")
    assert len(text["blocks"])==2


def test_formatting_only_block_regrouping_preserves_semantic_token_order():
    starts="<h1>PART II</h1><h2>Item 7. Management’s Discussion and Analysis</h2>"
    first="Demand conditions affected products and corporate cash resources across the markets we serve."
    second="Capital spending remained allocated to production and distribution capacity during the reporting period."
    ends="<h2>Item 7A. Quantitative Disclosures</h2>"
    two=extract(starts+f"<p>{first}</p><p>{second}</p>"+ends,"10-K")[1]["md_and_a"]["blocks"]
    one=extract(starts+f"<p>{first} {second}</p>"+ends,"10-K")[1]["md_and_a"]["blocks"]
    result=compare(two,one)
    assert result["formatting_equivalent_replaced_spans"]==1
    assert result["jaccard_unique_terms"]==1


def test_empty_duplicate_fiscal_tag_does_not_override_nonempty_original():
    tags,_=extract('''<ix:nonnumeric name="dei:DocumentType"></ix:nonnumeric>
                       <ix:nonnumeric name="dei:DocumentType">10-K</ix:nonnumeric>''',"10-K")
    assert tags["dei:documenttype"]=="10-K"
    conflict,_=extract('''<ix:nonnumeric name="dei:DocumentType">10-K/A</ix:nonnumeric>
                           <ix:nonnumeric name="dei:DocumentType">10-K</ix:nonnumeric>''',"10-K")
    assert "dei:documenttype" not in conflict


def test_public_disclosure_after_the_decision_does_not_enter_sample():
    p=load_policy()
    day=date(2022,1,3)
    late={"decision":day,"maturity":date(2022,4,6),
          "available_at":datetime(2022,1,3,14,tzinfo=UTC),
          "evidence":dict.fromkeys(REQUIREMENTS,True)}
    result=evaluate([late],p,lambda rows:pytest.fail("Outcome loader must remain closed"))
    assert result["sample"]["eligible_dates"]==0 and not result["outcomes_accessed"]
