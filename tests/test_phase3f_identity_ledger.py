from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from alpha_engine.data.providers.transport import ProviderError
from alpha_engine.features.identity_ledger import build_events, day, identity_claims, resolve_dated_ticker, terms_legs
from scripts.audit_phase3e_enrichment import action_summary
from scripts.run_phase3f_ledger import TRADES, TradesHTTP, trade_presence


def test_reused_ticker_resolves_by_interval_and_evidence_clock():
    policy = {"ticker_claims":[["old","SAME","NYSE","2020-01-01","2021-01-01","old_notice","test"],
                               ["new","SAME","NYSE","2021-03-01","2022-01-01","new_notice","test"]],
              "identifier_claims":[]}
    sources = {label:{"document_date":when,"as_of_basis":"document_date_only"} for label,when in
               (("old_notice","2019-12-31"),("new_notice","2021-03-01"))}
    tickers,_ = identity_claims(policy,{"old","new"},sources)
    ledger = {"ticker_claims":tickers,"sources":sources}
    assert resolve_dated_ticker(ledger,"SAME","NYSE",date(2020,6,1),date(2020,6,2))=="old"
    assert resolve_dated_ticker(ledger,"SAME","NYSE",date(2021,3,1),date(2021,3,1)) is None
    assert resolve_dated_ticker(ledger,"SAME","NYSE",date(2021,3,1),date(2021,3,2))=="new"
    assert resolve_dated_ticker(ledger,"SAME","NYSE",date(2021,1,1),date(2021,1,1)) is None
    with pytest.raises(ValueError,match="holdout"):
        day("2023-01-01")


def test_unbounded_claim_never_becomes_verified_membership():
    src = {"f":{"document_date":"2020-01-01","as_of_basis":"document_date_only"}}
    policy = {"ticker_claims":[["inst","OLD","NYSE",None,"2021-01-01","f","test"]],"identifier_claims":[]}
    ticker,_ = identity_claims(policy,{"inst"},src)
    assert not ticker[0]["eligible_universe_interval"]
    assert resolve_dated_ticker({"ticker_claims":ticker,"sources":src},
                                "OLD","NYSE",date(2020,6,1),date(2020,6,1)) is None


def test_split_and_cash_terms_maintain_exact_separate_legs():
    legs = terms_legs({"basis":"terminal_cash_and_stock_entitlement","cash":"26.79",
                       "numerator":776,"denominator":10000,"instrument":"old","successor":"new"})
    assert Decimal(legs[0]["amount"])==Decimal("26.79")
    assert legs[0]["observed_holder_settlement_date"] is None
    assert legs[1]["instrument_id"]=="new"
    assert Decimal(legs[1]["numerator"])/legs[1]["denominator"]==Decimal("0.0776")
    with pytest.raises(ValueError,match="zero"):
        terms_legs({"basis":"terminal_cash_entitlement","cash":"0"})


def test_no_distribution_requires_plan_and_effectiveness_proof():
    event = {"case":"jcp_cancellation","instrument":"jcp","market_session":"2021-02-01",
             "basis":"terminal_explicit_no_distribution","cash":"0","sources":["jcp_plan"]}
    sources = {"jcp_plan":{"archive_check_status":"matched"},"jcp_effective":{"archive_check_status":"matched"}}
    with pytest.raises(ValueError,match="explicit zero"):
        build_events({"events":[event]},sources,{"jcp"},{"jcp_cancellation":[]})
    event["sources"].append("jcp_effective")
    row, = build_events({"events":[event]},sources,{"jcp"},{"jcp_cancellation":[]})
    assert row["consideration_legs"][0]["amount"]=="0"
    assert row["actual_terminal_return"] is None


def test_trade_report_caps_to_presence_and_handles_empty_continuation():
    start = datetime(2022,6,7,13,30,tzinfo=UTC)
    end = start+timedelta(minutes=1)
    assert trade_presence({"trades":{}},"AAPL",start,end)["status"]=="no_sip_print_returned"
    assert trade_presence({"trades":{},"next_page_token":"another"},"AAPL",start,end)["status"]=="unresolved_empty_page"
    report = trade_presence({"trades":{"AAPL":[{"t":start.isoformat(),"c":["I"],"p":123.45}]}},
                            "AAPL",start,end)
    assert report["trade_rows_on_page"]==1 and report["reported_conditions"]==["I"]
    assert "123.45" not in str(report)
    client = object.__new__(TradesHTTP)
    client._headers,client.user_agent = {}, "local test"
    assert client._request(TRADES+"?symbols=AAPL").host=="data.alpaca.markets"
    with pytest.raises(ProviderError,match="historical stock trades"):
        client._request("https://paper-api.alpaca.markets/v2/orders")


def test_alpha_action_summary_requires_registered_date_and_correct_exact_terms():
    rows = [{"effective_date":"2020-08-31","split_factor":"4"},
            {"effective_date":"2023-01-03","split_factor":"2"}]
    report = action_summary({"data":rows},"splits_aapl")
    assert report["preholdout_rows"]==1
    assert report["registered_case"]["terms_match"]
