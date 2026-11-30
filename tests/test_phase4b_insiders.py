from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from alpha_engine.config import StorageSettings
from alpha_engine.insider.ledger import database
from alpha_engine.insider.ownership_xml import ingest_live, parse_original
from alpha_engine.insider.rules import NY, combine_purchases, senior_officer
from alpha_engine.insider.shadow import persist_decision, session_policy
from test_phase4a_insiders import ACCESSION, XML


@pytest.mark.parametrize(
    ("title", "expected"),
    [("Executive Vice President and Chief Financial Officer", True),
     ("Director, CEO & Vice President", True),("Corporate President", True),
     ("Senior Vice President", False),("Assistant CFO",False),("Former President and CEO",False),
     ("President of Americas",False),("Division President",False),(None,False)],
)
def test_senior_roles_preserve_explicit_secondary_title(title, expected):
    assert senior_officer(title) is expected


def test_ambiguous_old_purchase_cannot_enter_cluster_at_expiry():
    cutoff = datetime(2022,3,4,8,30,tzinfo=NY)
    first = dict(security_id="x",owner=1,session_index=1,value=Decimal(60_000),expires_at=cutoff)
    second = dict(security_id="x",owner=2,session_index=2,value=Decimal(60_000),decision_cutoff=cutoff)
    assert not combine_purchases([first,second],10,2,Decimal(100_000))


def test_collection_clock_through_dst_and_holiday():
    assert session_policy(datetime(2026,3,6,13,29,tzinfo=UTC))[2]=="before_collection_window"
    assert session_policy(datetime(2026,3,6,13,30,tzinfo=UTC))[2]=="on_time_recording"
    assert session_policy(datetime(2026,3,9,12,30,tzinfo=UTC))[2]=="on_time_recording"
    assert session_policy(datetime(2026,3,9,13,tzinfo=UTC))[2]=="missed_cutoff_deferred"
    assert session_policy(datetime(2026,11,26,13,30,tzinfo=UTC))[2]=="non_session_recording"


def test_prospective_check_is_live_and_idempotent(tmp_path):
    seen = datetime(2026,11,25,8,31,tzinfo=NY)
    approvals = {(123,"EXM","common stock"):{"market_gate_passed":True}}
    with database(tmp_path/"shadow.duckdb",StorageSettings()) as db:
        ingest_live(db,*parse_original(XML,ACCESSION),sha="fixture",path=tmp_path/"raw",
                    url="https://www.sec.gov/Archives/sample",seen=seen)
        kwargs = {"market_evidence":approvals}
        before = seen.replace(minute=29)
        assert persist_decision(db,[ACCESSION],before,before,[],**kwargs)["status"]=="before_collection_window"
        assert persist_decision(db,[ACCESSION],seen,seen,[],mode="replay",**kwargs)["eligible"]==0
        slipped = persist_decision(db,[ACCESSION],seen,seen,[],observed_clock=lambda:seen.replace(hour=9),**kwargs)
        assert slipped["status"]=="missed_cutoff_deferred"
        assert db.execute("SELECT count(*) FROM shadow_outcome_checks").fetchone()==(0,)
        incomplete = persist_decision(db,[ACCESSION],seen,seen,[],sources_ready=False,**kwargs)
        assert incomplete["status"]=="source_incomplete_collection_only"
        assert persist_decision(db,[ACCESSION],seen,seen,[],**kwargs)["outcome_checks_scheduled"]==3
        assert persist_decision(db,[ACCESSION],seen,seen,[],**kwargs)["outcome_checks_scheduled"]==0
        assert db.execute("""SELECT list(horizon_sessions ORDER BY horizon_sessions),
            bool_and(target_session<first_review_session AND entry_session=DATE '2026-11-25')
            FROM shadow_outcome_checks""").fetchone()==([20,60,90],True)


def test_stale_inputs_reason_is_retained(tmp_path):
    seen = datetime(2026,11,25,8,31,tzinfo=NY)
    reason = "stale_or_missing_prior_session_bar_at_cutoff"
    with database(tmp_path/"shadow.duckdb",StorageSettings()) as db:
        ingest_live(db,*parse_original(XML,ACCESSION),sha="fixture",path=tmp_path/"raw",
                    url="https://www.sec.gov/Archives/sample",seen=seen)
        run = persist_decision(db,[ACCESSION],seen,seen+timedelta(seconds=2),[],
            market_evidence={(123,"EXM","common stock"):{"market_gate_passed":False,"reasons":[reason]}})
        assert run["exclusion_counts"]=={reason:1}
        assert run["outcome_checks_scheduled"]==0
        assert db.execute("SELECT count(*) FROM shadow_candidate_evidence").fetchone()==(1,)


def test_replay_uses_only_documents_observed_at_recorded_time(tmp_path):
    seen = datetime(2026,11,25,8,31,tzinfo=NY)
    with database(tmp_path/"shadow.duckdb",StorageSettings()) as db:
        ingest_live(db,*parse_original(XML,ACCESSION),sha="later_fixture",path=tmp_path/"raw",
                    url="https://www.sec.gov/Archives/sample",seen=seen+timedelta(minutes=1))
        replay = persist_decision(db,[ACCESSION],seen,seen,[],mode="replay")
        assert replay["exclusion_counts"]["complete_document_not_available_at_cutoff"]==1
        assert db.execute("SELECT input_source_id FROM shadow_candidates").fetchone()==(None,)


def test_market_approval_rejects_late_ingestion_of_prior_session(tmp_path):
    from types import SimpleNamespace
    import json

    import exchange_calendars

    from alpha_engine.data.storage import Store
    from alpha_engine.insider.shadow import market_approvals

    storage = StorageSettings()
    settings = SimpleNamespace(data_dir=tmp_path,batch_size=1000,storage=storage)
    now = datetime(2026,11,25,8,35,tzinfo=NY)
    valid_at = now-timedelta(minutes=15)
    event_root = tmp_path/"event_intelligence"
    event_root.mkdir()
    (event_root/"prospective_issue_approvals.json").write_text(json.dumps([{
        "issuer_cik":123,"ticker":"EXM","security_id":"s1","security_title":"Common Stock",
        "known_at":valid_at.isoformat(),"valid_from":"2026-01-01","source_url":"https://www.sec.gov/example",
    }]))
    calendar = exchange_calendars.get_calendar("XNYS")
    position = calendar.sessions.searchsorted("2026-11-25")
    days = [d.date() for d in calendar.sessions[position-60:position]]
    with Store(settings.data_dir,settings.batch_size,resources=storage) as store:
        store.db.execute("""INSERT INTO securities_master
            (security_id,ticker,name,exchange,cik,security_type,listing_status,benchmark,source_url,observed_at)
            VALUES ('s1','EXM','Example','NYSE',123,'common_stock','active',false,'fixture',?)""",[valid_at])
        store.db.executemany("""INSERT INTO daily_prices
            (security_id,provider,session,close,volume,currency,adjustment,source_url,payload_sha256,
             retrieved_at,last_seen_at,ingested_at)
            VALUES ('s1','alpaca',?,10,150000,'USD','alpaca_sip_raw_ny_daily_vendor_volume',
                'fixture','receipt',?,?,?)""",[(day,valid_at,valid_at,valid_at) for day in days])
    key = (123,"EXM","common stock")
    assert market_approvals(settings,now)[key]["market_gate_passed"]
    with Store(settings.data_dir,settings.batch_size,resources=storage) as store:
        store.db.execute("UPDATE daily_prices SET ingested_at=? WHERE session=?",
                         [now+timedelta(minutes=1),days[-1]])
    result = market_approvals(settings,now)[key]
    assert not result["market_gate_passed"]
    assert result["known_sessions"]==59
    assert "stale_or_missing_prior_session_bar_at_cutoff" in result["reasons"]
