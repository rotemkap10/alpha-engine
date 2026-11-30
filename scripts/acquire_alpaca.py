"""Acquire authorized daily SIP history in gated cumulative stages."""

from argparse import ArgumentParser
from collections import Counter
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import shutil

from alpha_engine.cli import configure, ingest, parser
from alpha_engine.data.calendar import sessions
from alpha_engine.data.ingestion import Window
from alpha_engine.data.storage import Store

START = date(2016, 11, 25)
END = date(2026, 11, 25)
STAGES = (100, 500, 1500, 3000)
REPORTS = Path("data/reports")


def cohort(store):
    path = REPORTS / "phase1d_alpaca_cohort.json"
    rows = store.securities()
    by_id = {row.security_id: row for row in rows}
    if path.is_file():
        return [by_id[key] for key in json.loads(path.read_text())]
    ticker_counts = Counter(row.ticker for row in rows)
    previous = json.loads((REPORTS / "phase1b_sec_100_targets.json").read_text())
    priority = {row["security_id"] for row in previous}
    pilot = {"AAPL", "ASO", "CROX", "ELF", "MATX", "MSA", "UFPI"}
    candidates = [
        row for row in rows
        if row.security_type == "common_stock" and row.listing_status == "listed_observed"
        and row.exchange in {"XNYS", "XNAS", "XASE"} and ticker_counts[row.ticker] == 1
    ]
    reference = Path("data/raw/sec_validation_exchange/nasdaqlisted.txt")
    capital_market = set()
    if reference.is_file():
        for line in reference.read_text().splitlines():
            fields = line.split("|")
            if len(fields) >= 3 and fields[2] == "S":
                capital_market.add(fields[0])
    by_cik = set()
    chosen = []
    # Include previously checked issuers first, then distribute selection across the exchange universe.
    def rank(row):
        spread = int.from_bytes(sha256(row.ticker.encode()).digest()[:8], "big")
        return row.ticker not in pilot and row.security_id not in priority, spread // (2 if row.ticker in capital_market else 1)

    for row in sorted(candidates, key=rank):
        if row.cik is not None and row.cik in by_cik:
            continue
        by_cik.add(row.cik)
        chosen.append(row)
    selected = chosen[:STAGES[-1]] + [row for row in rows if row.benchmark and row.ticker in {"SPY", "IWM"}]
    assert len(selected) == STAGES[-1] + 2
    path.write_text(json.dumps([row.security_id for row in selected], indent=2)+"\n")
    return selected


def stage_quality(store, ids):
    dates = sessions(START, END)
    index = {day: i for i, day in enumerate(dates)}
    rows = store.query("""
        SELECT security_id,min(session) AS first, max(session) AS last, count(*) AS rows,
               count_if(session NOT IN (SELECT unnest(?::DATE[]))) AS off_calendar
        FROM daily_prices WHERE provider='alpaca' AND session>=? AND session<?
          AND security_id IN (SELECT unnest(?::VARCHAR[])) GROUP BY security_id
    """, [list(dates), START, END, ids])
    off_calendar = sum(row["off_calendar"] for row in rows)
    total = sum(row["rows"] for row in rows)
    expected = sum(index.get(row["last"],0)-index.get(row["first"],0)+1 for row in rows) if not off_calendar else 0
    interior_missing = max(0,expected-total)
    stale = sum(row["last"] < dates[-6] for row in rows)
    return {"securities":len(rows),"bars":total,"expected_between_endpoints":expected,"off_calendar":off_calendar,
            "interior_missing":interior_missing,"stale_symbols":stale,
            "earliest":min((row["first"] for row in rows),default=None),
            "latest":max((row["last"] for row in rows),default=None),
            "passed":bool(len(rows)==len(ids) and total and not off_calendar and
                          interior_missing <= expected * .01 and stale <= .02 * len(ids))}


def record_cohort_exclusions(store, run_id):
    evidence = REPORTS / "phase1d_alpaca_cohort_adjustments.json"
    if not evidence.is_file():
        return
    with store.transaction():
        for row in json.loads(evidence.read_text())["adjustments"]:
            target = row["removed_security_id"]
            code = row.get("reason_code") or (
                "unresolved_halt_overlap" if row["prior_raw_bar_count"] else "outside_historical_scope"
            )
            exists = store.db.execute("""
                SELECT 1 FROM data_quality_issues WHERE dataset='daily_prices' AND target=? AND code=? LIMIT 1
            """, [target,code]).fetchone()
            if not exists:
                detail = f"{row['reason']}. Reference {row['reference_url']}"
                store.issue(run_id,"daily_prices",target,"warning",code,detail)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--through", type=int, choices=STAGES, default=3000)
    args = cli.parse_args()
    REPORTS.mkdir(parents=True,exist_ok=True)
    options = parser().parse_args(["ingest-prices","--provider","alpaca","--request-limit","900",
                                   "--start",START.isoformat(),"--end",END.isoformat()])
    config = configure(options)
    with Store(config.data_dir,config.batch_size,resources=config.storage) as store:
        plan = cohort(store)
        benchmarks = [row for row in plan if row.benchmark]
        for stage in STAGES:
            if stage > args.through:
                break
            free = shutil.disk_usage(config.data_dir).free
            if free < 5*1024**3:
                raise SystemExit("Alpaca stage paused: insufficient working disk space")
            group = plan[:stage] + benchmarks
            result = ingest(store,config,options,group,Window(START,END))
            quality = stage_quality(store,[row.security_id for row in group])
            summary = {"stage":stage,"free_bytes_before":free,"metrics":result,"quality":quality}
            path = REPORTS / f"phase1d_alpaca_{stage}.json"
            previous = json.loads(path.read_text()) if path.is_file() else None
            changed_gate = previous and (
                previous["quality"] != json.loads(json.dumps(quality,default=str))
                or previous["metrics"]["status"] != result["status"]
            )
            if result["requests"] or not previous or changed_gate or not quality["passed"]:
                if previous:
                    summary["prior_runs"] = [*previous.pop("prior_runs",[]),previous]
                path.write_text(json.dumps(summary,indent=2,default=str)+"\n")
            print(json.dumps(summary,default=str),flush=True)
            if result["status"] != "complete" or not quality["passed"]:
                return 2
            if stage == STAGES[-1]:
                record_cohort_exclusions(store,result["run_id"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
