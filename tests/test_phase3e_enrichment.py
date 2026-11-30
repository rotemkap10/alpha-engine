from pathlib import Path

import pytest

from scripts.audit_phase3e_enrichment import (
    alpha_key, demo_requests, earnings_summary, eod_checks, estimates_summary, listing_summary, preholdout,
)


def test_listing_snapshot_is_metadata_only_and_checks_historical_consistency():
    payload = ("symbol,exchange,ipoDate,delistingDate,status\n"
               "GO,NYSE,2018-01-01,2022-08-02,Delisted\n"
               "BAD,NYSE,2023-02-01,2024-08-02,Delisted\n")
    report = listing_summary(payload, {"GO", "BAD"}, "2022-12-01", "delisted")
    assert report["record_count"] == 2
    assert report["ipo_after_requested_snapshot"] == 1
    assert report["delisting_after_requested_snapshot"] == 1
    assert report["watch_memberships"]["BAD"][0]["ipo_date"] is None
    assert report["watch_memberships"]["GO"][0]["exchange"] == "NYSE"
    assert listing_summary("{}", set(), "2022-12-01", "active")["status"] == "empty_response_no_listing_csv"


def test_earnings_vintage_is_independent_of_fiscal_period_or_release_date():
    data = {"symbol":"IBM","quarterlyEarnings":[
        {"fiscalDateEnding":"2022-09-30","reportedDate":"2022-10-19","reportedEPS":"1.81",
         "estimatedEPS":"1.78","reportTime":"post-market"},
        {"fiscalDateEnding":"2022-12-31","reportedDate":"2023-01-06","reportedEPS":"99"}]}
    report = earnings_summary(data, "2022-09-30")
    assert report["preholdout_quarters"] == 1
    assert report["target_check"]["eps_matches_issuer_nongaap_continuing"]
    assert not report["target_check"]["eps_matches_issuer_gaap_total"]
    assert not report["original_estimate_as_of_field_visible"]
    assert not preholdout({"reportedDate":"bad-date","fiscalDateEnding":"2022-09-30"})


def test_relative_estimate_revision_columns_do_not_imply_dated_snapshots():
    report = estimates_summary({"estimates":[
        {"date":"2022-06-30","eps_estimate_average_30_days_ago":"1.02","eps_estimate_revision_up_trailing_30_days":"4"},
        {"date":"2024-03-31","eps_estimate_average_30_days_ago":"1.14"}]})
    assert report["preholdout_period_count"] == 1
    assert not report["contains_dated_snapshot_field"]
    assert len(report["relative_revision_columns"]) == 2


def test_eodhd_action_validation_checks_terms_and_preholdout_boundary():
    assert eod_checks([{"date":"2020-08-31","split":"4.000000/1.000000"}],
                      "aapl_split","2020-08-31")["issuer_ratio_matches"]
    assert not eod_checks([{"date":"2020-08-31","split":"3.000000/1.000000"}],
                          "aapl_split","2020-08-31")["issuer_ratio_matches"]
    assert eod_checks([{"date":"2021-11-17","unadjustedValue":0.62,"value":0.5}],
                      "msft_dividend","2021-11-17")["matches_declared_cash_dividend"]
    with pytest.raises(ValueError,match="out-of-bound"):
        eod_checks([{"date":"2023-01-01","volume":100}], "aapl_daily", "2020-08-31")


def test_authenticated_probe_has_a_bounded_plan_and_no_inline_key(monkeypatch,tmp_path):
    specs = list(demo_requests(True))
    assert len(specs)==15
    assert all("apikey" not in args for _,args,_ in specs)
    monkeypatch.delenv("ALPHA_VANTAGE_API_KEY",raising=False)
    dotenv = tmp_path/".env"
    dotenv.write_text("ALPHA_VANTAGE_API_KEY=TESTKEY123\n")
    assert alpha_key(dotenv)=="TESTKEY123"
    with pytest.raises(ValueError,match="missing or invalid"):
        alpha_key(Path(tmp_path/"missing"))
