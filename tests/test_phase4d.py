from datetime import date, datetime, timedelta
from threading import Barrier
from types import SimpleNamespace

import pytest

from alpha_engine.config import StorageSettings
from alpha_engine.data.models import Action,Price
from alpha_engine.data.providers.transport import RequestBudget
from alpha_engine.data.reconciliation import action_comparison,price_overlap
from alpha_engine.features.historical_eligibility import REQUIREMENTS,vendor_history_reasons
from alpha_engine.features.yahoo_pilot import adjustment_fixture,policy
from alpha_engine.insider import queue
from alpha_engine.insider.backpressure import receipts
from alpha_engine.insider.ledger import database
from alpha_engine.insider.ownership_xml import date_value,ingest_live,parse_original
from alpha_engine.insider.rules import NY
from alpha_engine.insider.shadow import persist_decision
from alpha_engine.insider.text_compare import compare,extract,passages,valid_pair
from test_phase4a_insiders import ACCESSION,XML


def test_vendor_history_gates_do_not_require_local_historical_download_clock():
    good = dict.fromkeys(REQUIREMENTS,True)
    good["original_local_retrieval"]=False
    assert vendor_history_reasons(good,date(2021,2,1),date(2021,5,1))==[]
    assert vendor_history_reasons({**good,"action_path_supported":False},date(2021,2,1),date(2021,5,1))==[
        "action_path_supported"]
    assert vendor_history_reasons(good,date(2022,11,1),date(2023,1,1))==["locked_or_invalid_maturity"]


def test_provider_comparison_respects_missing_values_and_adjustment_basis():
    day = date(2021,8,2)
    a = Price(day,100,101,89,96,500,None,"USD","raw")
    b = Price(day,12.5,12.6,11.2,12,500,11.9,"USD","vendor_adjusted")
    assert price_overlap([a],[b])["unresolved_adjustment_pairs"]==1
    assert price_overlap([a],[b],split_factors={day:0.125})["max_abs_close_gap_bps"]==0
    empty = Price(day,None,None,None,None,None,None,"USD","vendor_adjusted")
    assert price_overlap([a],[empty])["overlap_with_missing_or_different_currency"]==1
    with pytest.raises(ValueError,match="duplicate"):
        price_overlap([a,a],[b])


def test_action_terms_keep_source_conflicts_and_absence():
    day=date(2021,8,2)
    expected=[("split",day,0.125),("dividend",day,1)]
    actions=[Action(day,"split",0.125,split_numerator=1,split_denominator=8)]
    assert [r["status"] for r in action_comparison(expected,actions)]==["matched_terms","missing"]
    conflict=action_comparison(expected,actions+[Action(day,"split",8)])
    assert conflict[0]["status"]=="conflicting_or_unresolved"
    assert conflict[0]["observed"]==[0.125,8]


def test_bounded_yahoo_adjustment_fixture_and_dates():
    pytest.importorskip("yfinance")
    value=adjustment_fixture()
    assert value["auto_adjust_open"]==72
    assert value["auto_adjust_close"]==90
    assert value["back_adjust_close"]==100
    assert value["auto_adjust_volume"]==500
    assert value["initial_pilot_settings"]==dict(auto_adjust=False,back_adjust=False,repair=False)
    assert not value["provider_data_downloaded"]
    assert len(policy()["cases"])==16


def test_index_participant_is_advisory_and_watched_precedes_other_fresh(tmp_path):
    seen = datetime(2026,11,25,8,31,tzinfo=NY)
    a,b,c = ("0000000001-26-00000"+str(i) for i in (1,2,3))
    idx = ("CIK|Company Name|Form Type|Date Filed|File Name\n"
           f"123|Person|4|2026-11-24|edgar/data/123/{a}.txt\n"
           f"111|Listed Company|4|2026-11-24|edgar/data/111/{b}.txt\n"
           f"123|Prior Day|4|2026-11-23|edgar/data/123/{c}.txt\n").encode()
    with database(tmp_path/"queue.duckdb",StorageSettings()) as db:
        queue.save_receipt(db,idx,"prior_master_reconciliation","fixture",seen)
        for accession in (a,b,c):
            db.execute("INSERT INTO shadow_discoveries VALUES (?,?,?,?,?,?)",
                       [accession,"fixture","4",seen,"prior_master_reconciliation","fixture"])
        rows = queue.inventory(db,date(2026,11,24),date(2026,11,25),[123],
                               research_issuers=[111,123],carry_floor=date(2026,11,23))
        assert next(r for r in rows if r["accession"]==a)["relevance"]=="possible_watched_participant"
        assert not next(r for r in rows if r["accession"]==a)["watched_issuer_hint"]
        result=queue.prioritize(rows,fresh_limit=2,backfill_limit=0,deadline_allows_backfill=False)
        assert [(r["accession"],lane) for r,lane in result]==[(a,"fresh"),(c,"watched_carry")]


def test_two_requests_are_concurrent_but_share_the_same_budget():
    budget=RequestBudget(1000,3)
    wave=Barrier(2,timeout=3)
    def get(url):
        budget.before_request()
        wave.wait()
        return url.encode(),url
    client=SimpleNamespace(budget=budget,get=get)
    out=list(receipts(client,[({"url":"one"},"fresh"),({"url":"two"},"fresh")],lambda:True,workers=2))
    assert [r[4] for r in out]==["one","two"] and budget.counters.requests==2


def test_cutoff_and_recovery_do_not_backdate_parse_time(tmp_path):
    assert date_value("2026-11-23-05:00")==date(2026,11,23)
    assert date_value("20261123")==date(2026,11,23)
    with pytest.raises(ValueError):
        date_value("2026-11-23+14:59")
    first=datetime(2026,11,25,8,40,tzinfo=NY)
    repaired=first+timedelta(minutes=30)
    with database(tmp_path/"recovery.duckdb",StorageSettings()) as db:
        ingest_live(db,*parse_original(XML,ACCESSION),sha="sample",path=tmp_path/"sample",
                    url="https://www.sec.gov/sample",seen=first,recovered_at=repaired)
        result=persist_decision(db,[ACCESSION],first,first,[],mode="replay")
        assert result["exclusion_counts"]["complete_document_not_available_at_cutoff"]==1
        assert db.execute("SELECT first_seen_at FROM filings").fetchone()==(first,)


HTML='''<html><body><ix:hidden><ix:nonnumeric name="dei:DocumentFiscalPeriodFocus">Q2</ix:nonnumeric></ix:hidden>
<p><a href="#toconly">Item 1A. Risk Factors</a></p>
<h1>PART I — FINANCIAL INFORMATION</h1>
<h2>Item 2. Management’s Discussion and Analysis</h2>
<p id="m">Management discussed cash requirements and demand for its new products across markets this quarter.</p>
<h2>Item 3. Controls</h2>
<h1>PART II — OTHER INFORMATION</h1>
<h2>Item 1A. Risk Factors</h2>
<p id="r">There have been no material changes to the risk factors disclosed in the previous annual report.</p>
<h2>Item 2. Issuer Transactions</h2></body></html>'''


def test_filing_part_extraction_keeps_raw_pointers_and_no_change_notice():
    fields,sections=extract(HTML,"10-Q")
    assert fields["dei:documentfiscalperiodfocus"]=="Q2"
    md=sections["md_and_a"]
    assert md["status"]=="extracted" and md["blocks"][0].anchor=="m"
    block=md["blocks"][0]
    assert "cash requirements" in HTML[block.start:block.end]
    assert sections["risk_factors"]["status"]=="incorporated_or_no_material_change"
    assert extract(HTML,"10-K")[1]["md_and_a"]["status"]=="missing_section"
    assert extract(HTML,"10-Q/A")[1]["md_and_a"]["status"]=="extracted"


def test_diff_reproducibility_and_passage_provenance():
    a=extract(HTML,"10-Q")[1]["md_and_a"]["blocks"]
    changed=HTML.replace("demand for its new products","pricing pressure on its existing products")
    b=extract(changed,"10-Q")[1]["md_and_a"]["blocks"]
    result=compare(a,b)
    assert result==compare(a,b)
    assert 0<result["jaccard_unique_terms"]<1 and 0<result["cosine_raw_term_counts"]<1
    tags=passages(a,b,result["edits"])
    assert any(r["topic"]=="pricing_pressure" and r["side"]=="later" for r in tags)
    assert compare(a,a)["jaccard_unique_terms"]==1


def test_fiscal_slot_and_original_observed_clock_are_both_required():
    now=datetime(2026,11,25,8,40,tzinfo=NY)
    fields={"cik":123,"form":"10-Q","fiscal_slot":"Q2","period_end":"2021-03-27",
            "retrieved_at":(now-timedelta(days=1)).isoformat()}
    later={**fields,"period_end":"2022-03-26"}
    assert valid_pair(fields,later,now)
    assert not valid_pair(fields,{**later,"retrieved_at":now.isoformat()},now)
    assert not valid_pair(fields,{**later,"fiscal_slot":"Q1"},now)
    assert not valid_pair(fields,{**later,"form":"10-Q/A"},now)


def test_yahoo_normalization_keeps_vendor_basis_and_reverse_split_side_by_side():
    from datetime import UTC
    from alpha_engine.data.models import Source
    from alpha_engine.data.providers.yahoo import ADJUSTMENT,normalize_chart
    import json

    clock=datetime(2021,8,2,tzinfo=UTC)
    epoch=int(datetime(2021,8,2,13,30,tzinfo=UTC).timestamp())
    chart={"chart":{"error":None,"result":[{
        "meta":{"exchangeTimezoneName":"America/New_York","currency":"USD"},
        "timestamp":[epoch],"indicators":{"quote":[{"open":[80],"high":[90],"low":[70],"close":[82],
                                                    "volume":[None]}],"adjclose":[{"adjclose":[80]}]},
        "events":{"splits":{"test":{"date":epoch,"numerator":1,"denominator":8}}},
    }]}}
    raw=json.dumps(chart).encode()
    result=normalize_chart(raw,Source("yahoo","fixture",clock),date(2021,8,2),date(2021,8,3))
    row=result.prices[0]
    assert (row.close,row.adj_close,row.volume,row.adjustment)==(82,80,None,ADJUSTMENT)
    assert result.actions[0].value==0.125 and result.actions[0].split_denominator==8
    assert result.source.payload_sha256 and result.source.retrieved_at==clock
