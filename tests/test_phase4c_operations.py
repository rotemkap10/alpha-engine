from datetime import UTC,date,datetime,timedelta
from types import SimpleNamespace
from urllib.parse import urlencode
import json

import exchange_calendars
import pytest

from alpha_engine.config import StorageSettings
from alpha_engine.insider import followups, prospective_market, queue
from alpha_engine.insider.ledger import database
from alpha_engine.insider.ownership_xml import ingest_live, parse_original
from alpha_engine.insider.rules import NY
from alpha_engine.insider.shadow import persist_decision
from test_phase4a_insiders import ACCESSION, XML


def test_feed_issuer_hint_excludes_reporting_owner_and_preserves_updated():
    body = b'''<feed xmlns="http://www.w3.org/2005/Atom">
      <entry><category term="4"/><title>4 - Example (0000000123) (Issuer)</title>
      <updated>2026-11-25T21:00:00-05:00</updated>
      <link href="https://www.sec.gov/Archives/edgar/data/123/0000000123-26-000005-index.htm"/></entry>
      <entry><category term="4"/><title>4 - Owner (0000000999) (Reporting)</title>
      <updated>2026-11-25T21:00:00-05:00</updated>
      <link href="https://www.sec.gov/Archives/edgar/data/999/0000000123-26-000005-index.htm"/></entry>
    </feed>'''
    rows = queue.metadata(body,"latest_atom_form4")
    assert rows[0][5]==123 and rows[1][5] is None
    assert rows[0][3].astimezone(UTC).date()==date(2026,11,26)


def test_fresh_budget_and_backfill_are_separate():
    when = datetime(2026,11,25,7,tzinfo=NY)
    def item(key,*,fresh,watched=False,attempts=0,source_id=None):
        return {"accession":key,"fresh":fresh,"watched_issuer_hint":watched,"attempts":attempts,
                "updated_at":None,"first_discovered_at":when,"source_id":source_id,"form":"4"}
    rows = [item("old",fresh=False,watched=True),item("unwatched",fresh=True),
            item("watched",fresh=True,watched=True),item("seen",fresh=True,source_id="live:fixture")]
    assert [(row["accession"],lane) for row,lane in queue.prioritize(rows,fresh_limit=1,backfill_limit=2,
            deadline_allows_backfill=True)]==[("watched","fresh")]
    assert not queue.prioritize(rows,fresh_limit=0,backfill_limit=2,deadline_allows_backfill=False)
    assert [(row["accession"],lane) for row,lane in queue.prioritize(rows,fresh_limit=0,backfill_limit=2,
            deadline_allows_backfill=True)]==[("old","backfill")]
    date_requested=date(2026,11,25)
    for row in rows:
        row["filing_date"]=date_requested if row["accession"]=="unwatched" else date(2026,11,24)
    assert [(row["accession"],lane) for row,lane in queue.prioritize(rows,fresh_limit=0,backfill_limit=2,
            deadline_allows_backfill=True,index_dates=(date_requested,))]==[("unwatched","backfill")]


def test_opening_trade_ignores_reference_prices_and_non_primary_trades():
    def record(condition, venue="Q", price=10):
        return {"x":venue,"c":condition,"s":1400,"p":price,"t":"2026-11-25T14:30:01.000000001Z"}
    day = date(2026,11,25)
    series = [{"d":str(day),"o":[record("Q"),record("O","P")]}]
    assert prospective_market.opening_evidence(series,day,"Q") is None
    series[0]["o"].append(record("O"))
    assert prospective_market.opening_evidence(series,day,"Q")["condition"]=="O"
    series[0]["o"].append(record("O",price=15))
    assert prospective_market.opening_evidence(series,day,"Q") is None


def test_cover_requires_distinct_issue_and_accepts_labeled_debt():
    def field(name,ctx,value):
        return f'<ix:nonNumeric name="dei:{name}" contextRef="{ctx}">{value}</ix:nonNumeric>'
    body = "".join([field("EntityCentralIndexKey","company","0000320193"),
                    field("Security12bTitle","common","Common Stock, $0.00001 par value per share"),
                    field("TradingSymbol","common","AAPL"),field("SecurityExchangeName","common","NASDAQ"),
                    field("Security12bTitle","debt","1.625% Notes due 2026")])
    assert prospective_market.apple_identity(body.encode())["symbol"]=="AAPL"
    with pytest.raises(ValueError):
        prospective_market.apple_identity((body+field("Security12bTitle","class_b","Class B Common Stock")).encode())


@pytest.mark.parametrize("rejected",[False,True])
def test_prospective_followup_admission_and_maturity(tmp_path,rejected):
    seen = datetime(2026,11,25,8,31,tzinfo=NY)
    storage = StorageSettings()
    path = tmp_path/"ops.duckdb"
    settings = SimpleNamespace(storage=storage)
    issue = {"market_gate_passed":not rejected,"security_id":"example","ticker":"EXM","exchange":"XNAS",
             "entry_eligibility_basis":"prior_regular_session_primary_opening_auction_observed",
             "reasons":["vendor_median_dollar_volume_below_floor"] if rejected else []}
    evidence = {(123,"EXM","common stock"):issue}
    with database(path,storage) as db:
        ingest_live(db,*parse_original(XML,ACCESSION),sha="fixture",path=tmp_path/"raw",
                    url="https://www.sec.gov/Archives/sample",seen=seen)
        replay = persist_decision(db,[ACCESSION],seen,seen,[],mode="replay",operational=True,market_evidence=evidence)
        assert replay["prospective_followups_enrolled"]==0
        actual = persist_decision(db,[ACCESSION],seen,seen,[],operational=True,market_evidence=evidence)
        expected = "rejected_candidate" if rejected else "eligible_shadow_signal"
        assert actual["event_states"]=={expected:1}
        assert actual["prospective_followups_enrolled"]==3
        row = db.execute("""SELECT entry_session,target_session,review_session,costs_bps,entry_eligible
                            FROM shadow_followups WHERE horizon=20""").fetchone()
        assert row[3]==[40,75,150] and row[4] is (not rejected)
        entry,target,maturity = row[:3]
        calendar = exchange_calendars.get_calendar("XNYS")
        for day in (entry,target):
            receipt_at = calendar.session_close(day.isoformat()).to_pydatetime()+timedelta(minutes=10)
            details = {ticker:{"price":10,"condition":"O"} for ticker in ("EXM","IWM")}
            db.execute("INSERT INTO shadow_market_receipts VALUES (?,?,?,?,?,?,?,?,?)",
                       [f"auction-{day}","auctions",day,["EXM","IWM"],"fixture","hash",receipt_at,"fixture",json.dumps(details)])
        # Empty corporate-action receipt with a window covering the prospective pair.
        receipt_at = datetime.combine(maturity,seen.time(),NY)
        url = prospective_market.ACTIONS+"?"+urlencode({"start":entry,"end":target})
        db.execute("INSERT INTO shadow_market_receipts VALUES (?,?,?,?,?,?,?,?,?)",
                   ["action","actions",target,["EXM","IWM"],url,"hash",receipt_at,"fixture","{}"])
    assert followups.review(settings,path,now=seen)["reviewed_due_rows"]==0
    assert followups.review(settings,path,now=receipt_at)["status_counts"]=={"observed_legs":1}
    assert followups.review(settings,path,now=receipt_at)["reviewed_due_rows"]==0


def test_missing_outcomes_are_eventually_censored(tmp_path):
    seen = datetime(2026,11,25,8,31,tzinfo=NY)
    storage = StorageSettings()
    path = tmp_path/"ops.duckdb"
    settings = SimpleNamespace(storage=storage)
    with database(path,storage) as db:
        ingest_live(db,*parse_original(XML,ACCESSION),sha="fixture",path=tmp_path/"raw",
                    url="https://www.sec.gov/Archives/sample",seen=seen)
        approved = {(123,"EXM","common stock"):{"market_gate_passed":True,"security_id":"example",
                                                "ticker":"EXM","exchange":"XNAS"}}
        persist_decision(db,[ACCESSION],seen,seen,[],operational=True,market_evidence=approved)
        maturity = db.execute("SELECT review_session FROM shadow_followups WHERE horizon=20").fetchone()[0]
    now = datetime.combine(maturity,seen.time(),NY)
    assert followups.review(settings,path,now=now)["status_counts"]=={"waiting_for_evidence":1}
    assert followups.review(settings,path,now=now+timedelta(days=14))["status_counts"]=={"censored":1}


def test_cutoff_during_write_rolls_back_signal_and_followup(tmp_path):
    seen = datetime(2026,11,25,8,59,50,tzinfo=NY)
    storage = StorageSettings()
    with database(tmp_path/"late.duckdb",storage) as db:
        ingest_live(db,*parse_original(XML,ACCESSION),sha="fixture",path=tmp_path/"raw",
                    url="https://www.sec.gov/Archives/sample",seen=seen)
        evidence = {(123,"EXM","common stock"):{"market_gate_passed":True,"security_id":"example",
                                                "ticker":"EXM","exchange":"XNAS"}}
        clocks = iter([seen+timedelta(seconds=2),seen+timedelta(seconds=10)])
        result = persist_decision(db,[ACCESSION],seen,seen,[],operational=True,market_evidence=evidence,
                                  observed_clock=clocks.__next__)
        assert result["status"]=="missed_cutoff_deferred"
        assert db.execute("SELECT count(*) FROM shadow_runs").fetchone()==(1,)
        assert db.execute("SELECT count(*) FROM shadow_candidates WHERE eligible").fetchone()==(0,)
        assert db.execute("SELECT count(*) FROM shadow_followups").fetchone()==(0,)
