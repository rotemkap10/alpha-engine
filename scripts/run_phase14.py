"""Run the bounded commercial-disclosure diligence workflow."""
from argparse import ArgumentParser
from collections import Counter
from datetime import date
from pathlib import Path
import json

from alpha_engine.config import load_settings
from alpha_engine.disclosures.capture import capture
from alpha_engine.disclosures.journal import Journal
from alpha_engine.disclosures.semantic import Budget, cost, import_response, prepare
from alpha_engine.disclosures.workflow import followup, followup_queue, record_decision, scan, settle


def capture_flags(cmd, default_days):
    cmd.add_argument("--days", type=int, default=default_days)
    cmd.add_argument("--limit", type=int, default=100)


def shortlist(candidates):
    rank = {"within_preferred_range": 0, "unknown": 1, "outside_preferred_range": 2}
    result = []
    for row in sorted((r for r in candidates if r["research_decision"] == "shortlisted"),
                      key=lambda r: (rank[r["market_context"]["market_cap_preference"]],
                                     -r["market_context"]["median_20_session_dollar_volume"], r["event_id"])):
        result.append({"event_id": row["event_id"], "ticker": row["identity"]["ticker"], "issuer": row["issuer"],
                       "market_cap_preference": row["market_context"]["market_cap_preference"], "dossier": row["dossier"]})
    return result


def show_scan(path):
    report = json.loads(path.read_text())
    return {"scan": path, "decisions": report["decision_counts"], "shortlist": shortlist(report["candidates"])}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=Path("config/settings.yaml"))
    commands = parser.add_subparsers(dest="command", required=True)
    capture_cmd = commands.add_parser("capture", help="retain an official SEC sample in demonstration mode")
    capture_flags(capture_cmd, 4)
    capture_cmd.add_argument("--through", type=date.fromisoformat)
    capture_flags(commands.add_parser("daily", help="run a bounded live prospective scan without invoking AI"), 1)
    scan_cmd = commands.add_parser("scan", help="filter a retained capture offline")
    scan_cmd.add_argument("capture_receipt", type=Path)
    pack = commands.add_parser("pack", help="prepare a copy/paste packet")
    pack.add_argument("event_id")
    for name, value in vars(Budget()).items():
        pack.add_argument("--" + name.replace("_", "-"), type=int, default=value)
    imported = commands.add_parser("import", help="validate and retain the manually supplied JSON")
    imported.add_argument("packet_key")
    imported.add_argument("response_file", type=Path)
    decision = commands.add_parser("decide", help="freeze a paper or review decision")
    decision.add_argument("event_id")
    decision.add_argument("status", choices=("selected", "rejected", "abstained", "unevaluable"))
    decision.add_argument("--reason", required=True)
    next_filing = commands.add_parser("followup", help="record a later issuer filing and a review note")
    next_filing.add_argument("event_id")
    next_filing.add_argument("accession")
    next_filing.add_argument("--note", required=True)
    commands.add_parser("followups", help="list newly observed same-issuer filings for review")
    commands.add_parser("settle", help="check matured paper decisions using locally observed data")
    commands.add_parser("verify", help="verify the complete journal and its head")
    price = commands.add_parser("cost", help="estimate costs at user-supplied hypothetical rates")
    price.add_argument("--input-rate", type=float, default=0.)
    price.add_argument("--output-rate", type=float, default=0.)
    price.add_argument("--events-per-day", type=int, default=5)
    price.add_argument("--trading-days", type=int, default=22)
    price.add_argument("--output-planning-tokens", type=int, default=500)
    args = parser.parse_args()
    settings = load_settings(args.settings)
    root = settings.data_dir / "event_intelligence" / "phase14"

    if args.command == "capture":
        result = {"capture": capture(settings, root, days=args.days, limit=args.limit, through=args.through)}
    elif args.command == "daily":
        receipt = capture(settings, root, days=args.days, limit=args.limit, mode="prospective")
        result = {"capture": receipt, **show_scan(scan(settings, root, receipt))}
    elif args.command == "scan":
        result = show_scan(scan(settings, root, args.capture_receipt))
    elif args.command == "pack":
        budget = Budget(**{name: getattr(args, name) for name in vars(Budget())})
        result = prepare(root, args.event_id, budget)
    elif args.command == "import":
        response = import_response(root, args.packet_key, args.response_file)
        result = {key: response[key] for key in ("event_id", "response_sha256", "usage", "review_status")}
    elif args.command == "decide":
        result = record_decision(root, args.event_id, args.status, args.reason)
    elif args.command == "followup":
        result = followup(settings, root, args.event_id, args.note, args.accession)
    elif args.command == "followups":
        result = {"filings_for_review": followup_queue(settings, root)}
    elif args.command == "settle":
        result = settle(settings, root)
    elif args.command == "cost":
        result = cost(root, input_rate=args.input_rate, output_rate=args.output_rate, events_per_day=args.events_per_day,
                      trading_days=args.trading_days, output_planning_tokens=args.output_planning_tokens)
    else:
        with Journal(root) as j:
            result = {"actions": dict(Counter(row["action"] for row in j.rows)),
                      "entries": len(j.rows), "digest": j.rows[-1]["digest"] if j.rows else None}
    print(json.dumps(result, default=str, indent=2))


if __name__ == "__main__":
    main()
