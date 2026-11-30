from collections import defaultdict
from datetime import date

import pytest

from alpha_engine.features.conditional_paths import compatible_actions,cover,load_policy
from alpha_engine.features.conditional_study import prices,summarise
from alpha_engine.insider.hybrid_research import business_checks


def sec_cover(ticker,title,venue,cik="0000000123"):
    return f'''<ix:nonNumeric name="dei:EntityCentralIndexKey" contextRef="all">{cik}</ix:nonNumeric>
    <ix:nonNumeric name="dei:TradingSymbol" contextRef="equity">{ticker}</ix:nonNumeric>
    <ix:nonNumeric name="dei:Security12bTitle" contextRef="equity">{title}</ix:nonNumeric>
    <ix:nonNumeric name="dei:SecurityExchangeName" contextRef="equity">{venue}</ix:nonNumeric>'''.encode()


def test_dated_identity_matches_exact_symbol_and_venue_and_preserves_class():
    target={"cik":123,"ticker":"ACME","exchange":"XNYS"}
    receipt={"filed_date":"2020-01-20"}
    r=cover(sec_cover("ACME","Class A Common Stock, par value $0.01","NYSE"),receipt,target)
    assert r=={"share_class":"class a","ticker":"ACME","venue":"XNYS","indexed_filing_date":"2020-01-20"}
    assert cover(sec_cover("ACME","Preferred shares","NYSE"),receipt,target) is None
    assert cover(sec_cover("ACME","Common shares","Nasdaq"),receipt,target) is None


def test_action_screen_retains_ordinary_price_ex_distribution_without_imputation():
    events=defaultdict(list)
    events["ABC"]=[
        ("cash_dividends",{"ex_date":"2020-02-03","special":False}),
        ("cash_dividends",{"ex_date":"2020-02-05","special":True}),
        ("forward_splits",{"ex_date":"2020-02-08"}),
        ("name_changes",{"process_date":"2020-02-09"})
    ]
    excluded,cash=compatible_actions("ABC",events,date(2020,2,1),date(2020,2,6))
    assert cash==1 and [row["kind"] for row in excluded]==["cash_dividends","name_changes"]
    assert "economic_value" not in excluded[0]


def test_numeric_outcome_guard_rejects_locked_date_before_any_store_read():
    row={"decision":date(2022,12,1),"entry":date(2022,12,2),"exit":date(2022,12,30),
         "maturity":date(2023,1,3),"security_id":"a"}
    with pytest.raises(ValueError,match="Held-out"):
        prices(None,[row],"entry","exit")
    row.update({"lookback":date(2022,9,5),"anchor":row["decision"],"maturity":date(2022,12,15)})
    with pytest.raises(ValueError,match="decision clock"):
        prices(None,[row],"lookback","anchor")


def test_conditional_interaction_is_same_month_only_and_counts_relevant_corner():
    months=[date(2021,1,4),date(2021,5,3),date(2021,8,2)]
    rows=[]
    for i,day in enumerate(months):
        for g,value in (("strong_weak",.03),("strong_strong",.10),("weak_weak",.02),("weak_strong",.01)):
            if i==2 and g=="weak_strong":
                continue
            rows.append({"decision":day,"session_index":i*65,"security_id":g,"cik":g,"corner":g,"excess":value,
                         "fundamental_rank":1. if g.startswith("strong") else 0.})
    result=summarise(rows,load_policy())
    b=result["contrasts"]["strong_weak_price"]
    interaction=result["contrasts"]["interaction"]
    assert b["matched_dates"]==3 and b["observed_issuer_months"]==3 and b["issuer_groups"]==1
    assert interaction["matched_dates"]==2 and interaction["mean_excess"]==pytest.approx(-.08)
    assert interaction["interval_95"] is None and not result["formal_inference_gate"]
    assert result["formal_inference_support"]["eligible_dates"]==0
    assert b["mean_on_four_corner_dates"]==pytest.approx(.03)


def test_dossier_keeps_mixed_operating_and_market_evidence():
    result=business_checks({"acceleration":{"revenue_acceleration":-.01,"operating_margin_yoy_change":.02,
                                            "free_cash_flow_yoy_growth":None},
                            "market":{"sixty_session_iwm_relative_raw_price_change":.05},
                            "insiders":[],"textual_changes":[{"metadata":"observed"}]})
    assert any("mixed operating" in r for r in result["counterevidence_and_limits"])
    assert any("led IWM" in r for r in result["counterevidence_and_limits"])
    assert result["possible_follow_up_catalysts"]
