"""Prospective observation clocks and receipt-backed review, without return calculations."""
from collections import Counter
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs,urlsplit
import json

import exchange_calendars

from alpha_engine.insider.ledger import database, query, transaction
from alpha_engine.insider.prospective_market import BENCHMARK_ID
from alpha_engine.insider.rules import NY

KNOWN_FAILURES = {"no_material_verified_direct_purchase","prior_close_below_floor",
                  "vendor_median_dollar_volume_below_floor"}


def state(row):
    why = set(row["reasons"])
    if not row["first_seen_at"]:
        return "pending_verification"
    if row["eligible"]:
        return "eligible_shadow_signal"
    if why & {"amendment_needs_explicit_lineage","open_market_purchase_unverified"}:
        return "pending_verification"
    if not row["supported"]:
        return "observed_corporate_event"
    if why & {"joint_or_missing_owner","possible_duplicate_transaction","already_ranked_prior_session"}:
        return "rejected_candidate"
    if why & KNOWN_FAILURES:
        return "rejected_candidate"
    if why & {"dated_issue_membership_unverified","stale_or_missing_prior_session_bar_at_cutoff",
              "incomplete_60_session_market_window_at_cutoff","prior_regular_session_primary_trade_unverified",
              "corporate_action_feed_unavailable","recent_corporate_action_requires_review",
              "single_verified_security_title_unavailable"}:
        return "pending_verification"
    return "research_candidate"


def freeze(db, rows, run_id, recorded, session, policy, on_time):
    cohort = Counter()
    outcomes = []
    calendar = exchange_calendars.get_calendar("XNYS")
    pos = calendar.sessions.searchsorted(session.isoformat())
    for row in rows:
        disposition = state(row)
        cohort[disposition]+=1
        evidence = row["market_evidence"]
        # Rejected comparisons require an independently mapped, attributable research event, positive trade
        # evidence and contemporaneous inputs. They may fail the existing dollar or liquidity thresholds.
        comparison = (disposition=="rejected_candidate" and set(row["reasons"])<=KNOWN_FAILURES and evidence
                      and evidence.get("entry_eligibility_basis")=="prior_regular_session_primary_opening_auction_observed")
        if not on_time or not evidence or not (row["eligible"] or comparison):
            continue
        for horizon in (20,60,90):
            outcomes.append((run_id,row["accession"],horizon,disposition,evidence["security_id"],evidence["ticker"],
                BENCHMARK_ID,recorded,session,calendar.sessions[pos+horizon].date(),
                calendar.sessions[pos+horizon+1].date(),row["eligible"],policy["cost_bps"],
                json.dumps({"source_id":row["source_id"],"public_document_first_seen":row["first_seen_at"],
                            "benchmark_ticker":"IWM","policy":"phase4c.prospective.observation.v1",
                            "predecision":evidence,"exchange":evidence["exchange"],"reasons":row["reasons"]},default=str)))
    if rows:
        db.executemany("INSERT INTO shadow_event_states VALUES (?,?,?) ON CONFLICT DO NOTHING",
                       [(run_id,row["accession"],state(row)) for row in rows])
    if outcomes:
        db.executemany("INSERT INTO shadow_followups VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",outcomes)
    return dict(cohort),len(outcomes)


def read_leg(db, eid, symbol, day, earliest, at):
    leg = db.execute("""
      SELECT receipt_id,details,retrieved_at FROM shadow_market_receipts
      WHERE session=? AND kind='auctions' AND retrieved_at BETWEEN ? AND ?
        AND list_contains(symbols,?) AND coalesce(json_type(details, ?),'NULL')<>'NULL'
      ORDER BY retrieved_at,receipt_id LIMIT 1
    """,[day,earliest,at,symbol,f'$."{symbol}"']).fetchone()
    if leg is None:
        return None
    value = json.loads(leg[1]).get(symbol)
    return {"security_id":eid,"market_session":str(day),"receipt_id":leg[0],
            "retrieved_at":leg[2],"opening_auction":value} if value else None


def review(settings,path,*,now=None):
    at = now or datetime.now(UTC)
    day = at.astimezone(NY).date()
    calendar = exchange_calendars.get_calendar("XNYS")
    counts = Counter()
    with database(path,settings.storage) as db, transaction(db):
        due = query(db,"""
          SELECT f.* FROM shadow_followups f JOIN shadow_runs r USING(run_id)
          WHERE r.mode='live' AND r.status='on_time_recording' AND f.decision_at<r.cutoff_at
            AND f.review_session<=? AND NOT EXISTS (
              SELECT 1 FROM shadow_followup_observations o WHERE o.run_id=f.run_id
              AND o.accession=f.accession AND o.horizon=f.horizon AND o.status IN ('observed_legs','censored'))
          ORDER BY f.review_session,f.run_id,f.accession,f.horizon
        """,[day])
        for row in due:
            legs = [read_leg(db,sid,symbol,when,calendar.session_close(when.isoformat()).to_pydatetime(),at)
                    for when in (row["entry_session"],row["target_session"])
                    for sid,symbol in ((row["security_id"],row["ticker"]),(row["benchmark_id"],"IWM"))]
            receipts = query(db,"""
              SELECT receipt_id,details,source_url,symbols FROM shadow_market_receipts
              WHERE kind='actions' AND session BETWEEN ? AND ? AND retrieved_at<=?
                AND list_contains(symbols,?) AND list_contains(symbols,'IWM')
            """,[row["entry_session"],day,at,row["ticker"]])
            action_flags, action_days = set(),set()
            for receipt in receipts:
                parameters = parse_qs(urlsplit(receipt["source_url"]).query)
                start,end = (datetime.fromisoformat(parameters[v][0]).date() for v in ("start","end"))
                action_days.update(start+timedelta(days=n) for n in range((end-start).days+1))
                for group in json.loads(receipt["details"]).values():
                    for action in group:
                        if not {row["ticker"],"IWM"} & {action.get(k) for k in ("symbol","old_symbol","new_symbol")}:
                            continue
                        dates = [action[k] for k in ("ex_date","effective_date","date") if action.get(k)]
                        if not dates or any(str(row["entry_session"])<=d<=str(row["target_session"]) for d in dates):
                            action_flags.add(str(action.get("id") or "action_terms_pending"))
            complete_actions = all(row["entry_session"]+timedelta(days=n) in action_days
                                   for n in range((row["target_session"]-row["entry_session"]).days+1))
            missing = []
            if not all(legs):
                missing.append("required_primary_auction_leg_missing")
            if not complete_actions:
                missing.append("action_process_date_coverage_incomplete")
            if action_flags:
                missing.append("corporate_action_terms_require_review")
            p = calendar.sessions.searchsorted(row["review_session"].isoformat())
            grace = calendar.sessions[p+5].date()
            status = ("observed_legs" if not missing else "censored" if day>=grace else "waiting_for_evidence")
            counts[status]+=1
            db.execute("""INSERT INTO shadow_followup_observations VALUES (?,?,?,?,?,?)
                          ON CONFLICT DO NOTHING""",
                       [row["run_id"],row["accession"],row["horizon"],at,status,json.dumps({
                         "legs":legs,"missing":missing,"action_ids":sorted(action_flags),
                         "action_receipt_ids":[r["receipt_id"] for r in receipts],
                         "action_basis":"provider_process_date_observation_only","reference_only":True,
                       },default=str)])
    return {"reviewed_due_rows":len(due),"status_counts":dict(counts),"evaluated_returns":False}
