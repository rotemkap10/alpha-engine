"""Local operating reports and a read-only prospective reliability register."""
from datetime import UTC, datetime, time
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import exchange_calendars

from alpha_engine.data.storage import Store
from alpha_engine.insider.ledger import database, query
from alpha_engine.insider.rules import NY
from alpha_engine.insider.shadow import POLICY, persist_decision


def publish(path, content):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False) as handle:
        staged = Path(handle.name)
        handle.write(content)
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def daily_report(result):
    recorded = result["recorded_at"].astimezone(NY)
    lines = [f"# Form 4 shadow research · {result['decision_session']}", "",
             f"Recorded {recorded:%Y-%m-%d %H:%M:%S %Z}. Status `{result['status']}`.",
             f"Decision cutoff {result['cutoff_at'].astimezone(NY):%H:%M %Z}. "
             f"Next operational session {result['next_execution_session']}.", "",
             f"- Candidate records retained {result['candidate_records']:,}",
             f"- Rankable shadow records {result['eligible']:,}",
             f"- Original submissions newly observed {result['actual_new_original_filings']:,}",
             f"- Original submissions awaiting hydration {result['original_document_backlog']:,}",
             f"- Dated issue approvals evaluated {result['issue_approvals_evaluated']:,}",
             f"- Scheduled 20, 60 and 90-session checks {result['outcome_checks_scheduled']:,}",
             f"- Historical replays {result['replay_observations']:,}", ""]
    if market := result.get("market_update"):
        day = market.get("requested_session")
        lines.extend([f"Market update for {day} · `{market['status']}`.", ""])
        for receipt in market.get("receipts",[]):
            covered = ", ".join(receipt.get("symbols_with_evidence") or [])
            lines.append(f"- {receipt['kind']} · `{receipt['status']}`" + (f" · {covered}" if covered else ""))
        lines.append("")
    if queue := result.get("queue"):
        pending = queue["after_hydration"]["composition"].get("fresh_form4_pending",0)
        lanes = ", ".join(f"{lane} {n}" for lane,n in queue["attempts_by_lane"].items()) or "none"
        lines.extend([f"Fresh Form 4 originals pending {pending:,}. Documents attempted by lane · {lanes}.",""])
        lines.extend(f"- {state.replace('_',' ')} · {n:,}" for state,n in sorted(result["event_states"].items()))
        lines.append("")
    if review := result.get("outcome_review"):
        lines.extend([f"Due prospective observations reviewed {review['reviewed_due_rows']:,}.",""])
    if result["ranked_accessions"]:
        lines.extend(["## Ranked research records",""]+[f"- {acc}" for acc in result["ranked_accessions"]])
    else:
        lines.append("No qualifying research records.")
    lines.extend(["","## Dispositions","","| Reason | Records |","| --- | ---: |"])
    lines.extend(f"| `{reason}` | {count:,} |" for reason,count in sorted(result["exclusion_counts"].items()))
    lines.extend(["","## Sources",""])
    for receipt in result["source_receipts"]:
        state = f"{receipt['rows']:,} records" if "rows" in receipt else receipt["status"]
        lines.append(f"- `{receipt['kind']}` · {state}. [EDGAR source]({receipt['url']})")
    lines.extend(["",f"Run `{result['run_id']}`. Cost USD 0."])
    return "\n".join(lines)+"\n"


def write_run(root, result):
    day = root / str(result["decision_session"])
    stem = result["run_id"]
    publish(day / (stem+".json"),json.dumps(result,default=str,indent=2)+"\n")
    publish(day / (stem+".md"),daily_report(result))


def replay(settings,path,run_id):
    """Re-exercise dispositions for a saved observed run at its recorded clock."""
    with database(path,settings.storage) as db:
        original = db.execute("""
          SELECT started_at,recorded_at,source_receipts FROM shadow_runs WHERE run_id=? AND mode='live'
        """,[run_id]).fetchone()
        if original is None:
            raise ValueError("Choose a previously observed live run")
        accessions = [r[0] for r in db.execute("SELECT accession FROM shadow_candidates WHERE run_id=?",
                                              [run_id]).fetchall()]
        started,recorded,receipts = original
        result = persist_decision(db,accessions,started,recorded,json.loads(receipts),mode="replay")
    return {**result,"source_live_run":run_id,"cost_usd":0,"replay_observations":1,
            "historical_outcomes_evaluated":False}


def monitoring(settings,path,start,*,now=None):
    now = now or datetime.now(UTC)
    day = now.astimezone(NY).date()
    calendar = exchange_calendars.get_calendar("XNYS")
    first = calendar.date_to_session(start.isoformat(),direction="next")
    position = calendar.sessions.searchsorted(first)
    dates = [x.date() for x in calendar.sessions[position:position+10]]
    policy = json.loads(POLICY.read_bytes())
    cutoff_time = time.fromisoformat(policy["shadow_decision_cutoff_et"])
    with database(path,settings.storage,read_only=True) as db:
        runs = query(db,"""
          SELECT r.*,count(c.accession) AS records,count_if(c.eligible) AS ranked
          FROM shadow_runs r LEFT JOIN shadow_candidates c USING(run_id)
          WHERE r.decision_session BETWEEN ? AND ? AND r.mode='live'
          GROUP BY ALL ORDER BY decision_session,recorded_at
        """,[dates[0],dates[-1]])
        ledgers = {r["table_name"] for r in query(db,"SELECT table_name FROM information_schema.tables")}
        outcome = query(db,"""
          SELECT s.run_id,s.accession,s.horizon_sessions,s.entry_session,s.target_session,
                 s.first_review_session,s.status,s.first_review_session<=? AS review_due
          FROM shadow_outcome_checks s ORDER BY s.first_review_session,s.run_id,s.accession
        """,[day]) if "shadow_outcome_checks" in ledgers else []
        actual = query(db,"SELECT mode,status,count(*) AS runs FROM shadow_runs GROUP BY ALL ORDER BY 1,2")
    sessions = []
    for session in dates:
        observed = [r for r in runs if r["decision_session"]==session]
        on_time = [r for r in observed if r["status"]=="on_time_recording" and r["recorded_at"]<r["cutoff_at"]]
        cutoff = datetime.combine(session,cutoff_time,NY)
        state = "on_time" if on_time else "awaiting_session_or_cutoff" if now<cutoff else (
            "collection_only" if observed else "missing")
        sessions.append({"session":session,"status":state,
                         "actual_runs":[{"run_id":r["run_id"],"status":r["status"],
                             "recorded_at":r["recorded_at"],"candidate_records":r["records"],
                             "ranked":r["ranked"] or 0,
                             "sources_succeeded":sum("sha256" in receipt for receipt in json.loads(r["source_receipts"]))}
                           for r in observed]})
    expected = calendar.previous_session(calendar.date_to_session(day.isoformat(),direction="next")).date()
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        latest,available = store.db.execute("""
          SELECT max(session),count(*) FILTER(WHERE session=? AND greatest(retrieved_at,ingested_at)<?)
          FROM daily_prices WHERE provider='alpaca' AND adjustment='alpaca_sip_raw_ny_daily_vendor_volume'
        """,[expected,now]).fetchone()
    approvals = settings.data_dir/"event_intelligence/prospective_issue_approvals.json"
    return {"monitor_start":dates[0],"actual_runs_by_mode_status":actual,"planned_sessions":10,
            "on_time_sessions":sum(s["status"]=="on_time" for s in sessions),"sessions":sessions,
            "prospective_checks":outcome,"historical_outcomes_evaluated":False,
            "market_status":{"expected_prior_session":expected,"latest_vendor_session":latest,
                             "expected_session_vendor_bars_known":available,"issue_approval_file_exists":approvals.is_file()}}
