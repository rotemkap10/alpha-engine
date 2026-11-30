from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import csv
import io
from zipfile import ZipFile

import duckdb
import pytest

from alpha_engine.config import StorageSettings
from alpha_engine.insider.archive import ingest, quarter_url
from alpha_engine.insider.ledger import database
from alpha_engine.insider.ownership_xml import ingest_live, parse_original
from alpha_engine.insider.rules import NY, amendment_pairs, behavior, classification_sql, combine_purchases, historical_proxy
from alpha_engine.insider.rules import parse_acceptance, prior_ownership, transaction_value
from alpha_engine.insider.shadow import atom_rows, daily_index_rows, persist_decision, session_policy

ACCESSION = "0000000001-22-000001"
XML = f"""
<ACCEPTANCE-DATETIME>20220822184318
ACCESSION NUMBER: {ACCESSION}
FILED AS OF DATE: 20220822
<ownershipDocument><documentType>4</documentType><periodOfReport>2022-08-21</periodOfReport>
<issuer><issuerCik>123</issuerCik><issuerName>Example</issuerName><issuerTradingSymbol>EXM</issuerTradingSymbol></issuer>
<reportingOwner><reportingOwnerId><rptOwnerCik>741</rptOwnerCik><rptOwnerName>A</rptOwnerName></reportingOwnerId>
<reportingOwnerRelationship><isOfficer>true</isOfficer><officerTitle>CEO</officerTitle></reportingOwnerRelationship>
</reportingOwner>
<nonDerivativeTable><nonDerivativeTransaction><securityTitle><value>Common Stock</value></securityTitle>
<transactionDate><value>2022-08-21</value></transactionDate><transactionCoding><transactionCode>P</transactionCode></transactionCoding>
<transactionAmounts><transactionShares><value>1000</value></transactionShares>
<transactionPricePerShare><value>50.25</value><footnoteId id="F1"/></transactionPricePerShare>
<transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode></transactionAmounts>
<postTransactionAmounts><sharesOwnedFollowingTransaction><value>2000</value></sharesOwnedFollowingTransaction></postTransactionAmounts>
<ownershipNature><directOrIndirectOwnership><value>D</value></directOrIndirectOwnership></ownershipNature>
</nonDerivativeTransaction></nonDerivativeTable><footnotes><footnote id="F1">An open-market purchase.</footnote></footnotes>
</ownershipDocument>
""".encode()


def make_fixture(path, include_plan=False):
    def tsv(values):
        buff = io.StringIO()
        csv.writer(buff,delimiter="\t",lineterminator="\n").writerows(values)
        return buff.getvalue()
    filing = ["ACCESSION_NUMBER","FILING_DATE","PERIOD_OF_REPORT","DATE_OF_ORIG_SUB","DOCUMENT_TYPE",
              "ISSUERCIK","ISSUERNAME","ISSUERTRADINGSYMBOL","REMARKS"]
    values = [ACCESSION,"22-AUG-2022","21-AUG-2022","","4","123","Example","EXM",""]
    if include_plan:
        filing.append("AFF10B5ONE")
        values.append("0")
    owner = ["ACCESSION_NUMBER","RPTOWNERCIK","RPTOWNERNAME","RPTOWNER_RELATIONSHIP","RPTOWNER_TITLE","RPTOWNER_TXT"]
    fields = ["SECURITY_TITLE","TRANS_DATE","DEEMED_EXECUTION_DATE","TRANS_CODE","TRANS_ACQUIRED_DISP_CD","TRANS_SHARES",
              "TRANS_PRICEPERSHARE","SHRS_OWND_FOLWNG_TRANS","DIRECT_INDIRECT_OWNERSHIP","NATURE_OF_OWNERSHIP",
              "TRANS_PRICEPERSHARE_FN","EQUITY_SWAP_INVOLVED"]
    with ZipFile(path,"w") as zipfile:
        zipfile.writestr("SUBMISSION.tsv",tsv([filing,values]))
        zipfile.writestr("REPORTINGOWNER.tsv",tsv([owner,[ACCESSION,"741","A","Officer","CEO",""],
                                                    [ACCESSION,"742","B","Director","",""]]))
        zipfile.writestr("NONDERIV_TRANS.tsv",tsv([
             ["ACCESSION_NUMBER","NONDERIV_TRANS_SK",*fields],
             [ACCESSION,"1","Common Stock","21-AUG-2022","","P","A","1000","50.25","2000","D","","F1","0"],
             [ACCESSION,"2","Common Stock","21-AUG-2022","","P","A","10","4","2000","I","Trust","","0"]]))
        zipfile.writestr("DERIV_TRANS.tsv",tsv([["ACCESSION_NUMBER","DERIV_TRANS_SK",*fields]]))
        zipfile.writestr("FOOTNOTES.tsv",tsv([["ACCESSION_NUMBER","FOOTNOTE_ID","FOOTNOTE_TXT"],
                                             [ACCESSION,"F1","An open-market purchase."]]))
    return {"sha256":sha256(path.read_bytes()).hexdigest(),"source_url":quarter_url("2022q3"),"bytes":path.stat().st_size}


@pytest.mark.parametrize("include_plan",[True,False])
def test_archive_idempotency_joint_ownership_and_holdout(tmp_path,include_plan):
    path = tmp_path/"sample.zip"
    meta = make_fixture(path,include_plan)
    with database(tmp_path/"insider.duckdb",StorageSettings()) as db:
        assert ingest(db,path,meta,"2022q3")["transactions"]==2
        assert ingest(db,path,meta,"2022q3")["status"]=="already_ingested"
        txs = db.execute("""SELECT classification,value,shares_before_inferred,direct_indirect
                            FROM historical_transactions ORDER BY source_row""").fetchall()
        assert txs==[("verified_open_market_purchase",Decimal("50250"),Decimal("1000"),"D"),
                     ("ambiguous_purchase",Decimal("40"),Decimal("1990"),"I")]
        assert db.execute("SELECT plan_10b5_1 FROM historical_filings").fetchone()==((False if include_plan else None),)
        assert db.execute("SELECT count(*) FROM owners").fetchone()==(2,)
        assert db.execute("SELECT count(*) FROM historical_transactions").fetchone()==(2,)


@pytest.mark.parametrize("direction,text,expected",[
    ("A","open-market purchases","verified_open_market_purchase"),
    ("A","a privately negotiated transaction","private_purchase"),
    ("A","pursuant to a private placement","financing_related"),
    ("A","not an open-market purchase","ambiguous_purchase"),
    ("D","open market","ambiguous_purchase"),
])
def test_classification_keeps_code_p_ambiguity(direction,text,expected):
    row = duckdb.connect().execute("SELECT "+classification_sql()+" FROM (VALUES ('P',?,false,?)) AS x(code,direction,derivative,evidence)",
                                   [direction,text]).fetchone()
    assert row==(expected,)


def test_transaction_numbers_and_filing_clocks():
    assert transaction_value("2.5","20.125")==Decimal("50.3125")
    assert transaction_value("2","-3") is None
    assert prior_ownership("20","25","A") is None
    assert prior_ownership("5","10","D")==Decimal(15)
    assert parse_acceptance("20220822184318")==datetime(2022,8,22,22,43,18,tzinfo=UTC)
    assert parse_acceptance("20221205223000")==datetime(2022,12,6,3,30,tzinfo=UTC)
    assert historical_proxy(date(2022,8,22))==datetime(2022,8,23,4,tzinfo=UTC)


def test_amendments_identify_unique_correction_without_consuming_other_lines():
    base = {"title":"Common Stock","derivative":False,"date":date(2020,1,2),"shares":1,"price":10,
            "direction":"A","code":"P","ownership":"D"}
    other = {**base,"shares":2,"price":7}
    fixed = {**base,"date":date(2020,1,3)}
    assert amendment_pairs([base,other],[fixed])==[(0,0)]
    assert amendment_pairs([base,base],[fixed]) is None


def test_history_cannot_use_late_disclosure_or_incomplete_calendar():
    prior = [{"date":date(y,2,7),"available_at":datetime(y,2,9,tzinfo=NY)} for y in [2017,2018,2019]]
    assert behavior(2020,prior,archive_years_complete={2017,2018,2019})=="routine"
    changed = [*prior[:2],{**prior[2],"date":date(2019,3,7)}]
    assert behavior(2020,changed,archive_years_complete={2017,2018,2019})=="opportunistic"
    changed[-1]["available_at"] = datetime(2020,1,4,tzinfo=NY)
    assert behavior(2020,changed,archive_years_complete={2017,2018,2019})=="insufficient_history"
    assert behavior(2020,prior,archive_years_complete={2017,2019})=="insufficient_history"


def test_cluster_needs_distinct_owners_and_expiry_is_as_of_its_cutoff():
    cutoff = datetime(2020,2,6,8,30,tzinfo=NY)
    row = dict(security_id="s",session_index=30,owner=1,value=Decimal(60000),
               decision_cutoff=cutoff-timedelta(days=1),expires_at=cutoff+timedelta(hours=1))
    right = dict(security_id="s",session_index=31,owner=2,value=Decimal(55000),decision_cutoff=cutoff)
    assert combine_purchases([row,right],10,2,Decimal(100000))[0]["owners"]==2
    assert not combine_purchases([{**row,"expires_at":cutoff-timedelta(minutes=1)},right],10,2,Decimal(100000))
    assert not combine_purchases([row,{**right,"owner":1}],10,2,Decimal(100000))


def test_feed_and_master_index_preserve_accession_dedup_keys():
    base = f"https://www.sec.gov/Archives/edgar/data/123/{ACCESSION}"
    payload = f"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><category term="4/A"/>
        <link href="{base}-index.htm"/></entry></feed>""".encode()
    refs = atom_rows(payload)
    idx = f"CIK|Company Name|Form Type|Date Filed|File Name\n123|Name|4/A|20220822|edgar/data/123/{ACCESSION}.txt"
    assert daily_index_rows(idx.encode())==refs
    assert refs[0][0]==ACCESSION
    with pytest.raises(ValueError,match="official"):
        daily_index_rows(b"<html>no index</html>")


def test_live_records_actual_clocks_and_retries_without_duplication(tmp_path):
    filing,owners,fn,tx = parse_original(XML,ACCESSION)
    assert filing["plan_10b5_1"] is None
    assert tx[0]["refs"]==["F1"]
    seen = datetime(2026,11,25,8,42,tzinfo=NY)
    with database(tmp_path/"live.duckdb",StorageSettings()) as db:
        kw = dict(sha="test",path=Path("fixture"),url="https://www.sec.gov/Archives/sample",seen=seen)
        first,inserted = ingest_live(db,filing,owners,fn,tx,**kw)
        assert inserted and ingest_live(db,filing,owners,fn,tx,**{**kw,"seen":seen+timedelta(hours=2)})==(first,False)
        assert db.execute("SELECT first_seen_at,dissemination_at FROM filings").fetchone()==(seen,None)
        assert db.execute("SELECT count(*) FROM historical_transactions").fetchone()==(0,)
        observed = { (123,"EXM","common stock"):{"market_gate_passed":True} }
        run = persist_decision(db,[ACCESSION],seen,seen+timedelta(minutes=5),[],market_evidence=observed)
        assert run["status"]=="on_time_recording" and run["eligible"]==1
        assert db.execute("SELECT rank FROM shadow_candidates WHERE eligible").fetchone()==(1,)
        replay = persist_decision(db,[ACCESSION],seen,seen,[],mode="replay",market_evidence=observed)
        assert replay["status"]=="historical_replay" and replay["eligible"]==0
        assert session_policy(seen.replace(hour=9))[2]=="missed_cutoff_deferred"
        assert session_policy(seen.replace(day=26))[2]=="non_session_recording"


def test_advisory_mapping_requires_cik_and_exact_reported_ticker(tmp_path):
    from alpha_engine.insider.readiness import advisory_identity
    reports = tmp_path/"reports"
    reports.mkdir()
    (reports/"phase1d_alpaca_cohort.json").write_text('["s1"]')
    class Catalog:
        def query(self,sql,params):
            assert params==[["s1"]]
            return [{"cik":1,"ticker":"NEW","security_id":"s1"}]
    rows = [{"issuer_cik":1,"ticker":"OLD"},{"issuer_cik":1,"ticker":"NEW"},{"issuer_cik":2,"ticker":"NEW"}]
    assert advisory_identity(Catalog(),tmp_path,rows)["phase3f_dated_issue_hits"]==0
    assert [r["security_id"] for r in rows]==[None,"s1",None]


def test_archive_receipt_mismatch_rolls_back(tmp_path):
    path = tmp_path/"sample.zip"
    meta = make_fixture(path)
    with database(tmp_path/"insider.duckdb",StorageSettings()) as db:
        with pytest.raises(ValueError,match="receipt"):
            ingest(db,path,{**meta,"sha256":"wrong"},"2022q3")
        assert db.execute("SELECT count(*) FROM transactions").fetchone()==(0,)
