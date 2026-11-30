"""Bounded local prospective event operations."""
from argparse import ArgumentParser
from datetime import UTC,date,datetime
from pathlib import Path
from hashlib import sha256
import fcntl
import gzip
import json

import exchange_calendars

from alpha_engine.config import load_settings
from alpha_engine.insider import followups, operations, prospective_market, shadow
from alpha_engine.insider.ledger import database, query


def monitoring(settings, ledger, period):
    result = operations.monitoring(settings,ledger,period)
    with database(ledger,settings.storage,read_only=True) as db:
        latest = db.execute("""SELECT max(session),max(retrieved_at) FROM shadow_market_receipts
                           WHERE kind='bars'""").fetchone()
        result["operational_market"] = {"latest_snapshot_session":latest[0],"latest_actual_retrieval":latest[1],
                                        "active_issue_approvals":len(prospective_market.enrollments(settings,datetime.now(UTC)))}
        result["phase4c_followups"] = query(db,"""
          SELECT f.cohort,f.horizon,coalesce(o.status,'scheduled') AS status,count(*) AS records
          FROM shadow_followups f LEFT JOIN (
            SELECT * FROM shadow_followup_observations QUALIFY row_number() OVER
              (PARTITION BY run_id,accession,horizon ORDER BY observed_at DESC)=1
          ) o USING(run_id,accession,horizon) GROUP BY ALL
        """)
    now = datetime.now(UTC)
    calendar = exchange_calendars.get_calendar("XNYS")
    completed = [x for x in result["sessions"]
                 if calendar.session_close(x["session"].isoformat()).to_pydatetime()<=now]
    result["completed_exchange_sessions"] = len(completed)
    result["completed_sessions_with_on_time_run"] = sum(x["status"]=="on_time" for x in completed)
    return result


def verify(settings,ledger):
    checked = {}
    with database(ledger,settings.storage,read_only=True) as db:
        for table,field,directory in (
            ("shadow_queue_receipts","sha256","sec_insider_live"),
            ("shadow_market_receipts","payload_sha256","phase4c_market"),
            ("shadow_failed_document_receipts","payload_sha256","sec_insider_live"),
        ):
            digests = db.execute(f"SELECT DISTINCT {field} FROM {table}").fetchall()
            for (digest,) in digests:
                with gzip.open(settings.data_dir/"raw"/directory/(digest+".gz"),"rb") as payload:
                    content = payload.read(5*1024**2+1)
                if len(content)>5*1024**2 or sha256(content).hexdigest()!=digest:
                    raise ValueError("Retained prospectively observed source evidence failed validation")
            checked[table] = len(digests)
        invalid = db.execute("""
          SELECT count(*) FROM shadow_followups f LEFT JOIN shadow_runs r USING(run_id)
          WHERE r.run_id IS NULL OR r.mode!='live' OR r.status!='on_time_recording'
             OR f.decision_at>=r.cutoff_at OR f.decision_at<>r.recorded_at
             OR f.entry_session<f.decision_at::DATE OR f.target_session<=f.entry_session
        """).fetchone()[0]
        if invalid:
            raise ValueError("A follow-up was assigned an invalid observation schedule")
    return {"passed":True,"unique_payloads_checked":checked,
            "active_issue_approvals_validated":len(prospective_market.enrollments(settings,datetime.now(UTC))),
            "misdated_followup_records":invalid,"evaluated_returns":False,"cost_usd":0}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("daily","backfill","market","enroll-apple","review","monitor","package","verify"))
    parser.add_argument("--settings",type=Path,default=Path("config/settings.yaml"))
    parser.add_argument("--limit",type=int)
    parser.add_argument("--destination",type=Path)
    parser.add_argument("--sessions-only",action="store_true",help="Skip daily collection on exchange holidays")
    parser.add_argument("--smoke",action="store_true",help="Include SPY as an extra provider control")
    parser.add_argument("--start",type=date.fromisoformat,default=date(2026,11,27))
    parser.add_argument("--index-date",type=date.fromisoformat,action="append",default=[])
    args = parser.parse_args()
    if args.index_date and args.stage!="backfill":
        parser.error("--index-date is available only in collection-only backfill")
    settings = load_settings(args.settings)
    ledger = settings.data_dir/"event_intelligence/insider.duckdb"
    output = settings.data_dir/"reports/phase4c"
    ledger.parent.mkdir(parents=True,exist_ok=True)
    with ledger.with_name("phase4c.workflow.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=="package":
            if not args.destination:
                parser.error("Supply a new directory with --destination")
            from alpha_engine.insider.operational_seed import build_seed
            report = build_seed(settings,ledger,args.destination)
        elif args.stage=="enroll-apple":
            report = prospective_market.enroll_apple(settings)
        elif args.stage=="market":
            report = prospective_market.market_update(settings,ledger,smoke=args.smoke)
        elif args.stage=="review":
            report = followups.review(settings,ledger)
        elif args.stage=="verify":
            report = verify(settings,ledger)
        elif args.stage=="monitor":
            report = monitoring(settings,ledger,args.start)
        elif args.stage=="backfill":
            report = shadow.live(settings,ledger,0,operational=True,backfill_limit=40 if args.limit is None else args.limit,
                                 index_dates=args.index_date)
            operations.write_run(output/"daily",report)
        elif args.sessions_only and shadow.session_policy(datetime.now(UTC))[2]=="non_session_recording":
            report = {"status":"non_session_skipped","cost_usd":0}
        else:
            market = prospective_market.market_update(settings,ledger,smoke=args.smoke)
            report = shadow.live(settings,ledger,40 if args.limit is None else args.limit,operational=True)
            report["market_update"] = market
            operations.write_run(output/"daily",report)
            report["outcome_review"] = followups.review(settings,ledger)
            operations.write_run(output/"daily",report)
        content = json.dumps(report,indent=2,default=str)+"\n"
        operations.publish(output/(args.stage+".json"),content)
        print(content,end="")


if __name__=="__main__":
    main()
