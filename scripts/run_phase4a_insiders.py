"""Bounded ingestion and operational commands for the SEC insider event ledger."""
from argparse import ArgumentParser
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
import json

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import RequestBudget, ProviderError
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.insider import archive, ledger
import acquire_sec_bulk as bulk


def build_quarters(start,end):
    return [f"{year}q{q}" for year in range(2013,2027) for q in range(1,5)
            if start <= f"{year}q{q}" <= end and f"{year}q{q}"<="2026q3"]


def ingest_archives(settings, db_path, quarters, allow_fetch):
    started = perf_counter()
    raw = settings.data_dir/"raw/sec_insider"
    raw.mkdir(parents=True,exist_ok=True)
    bulk.ROOT = raw
    bulk.MAX_BYTES = archive.MAX_ARCHIVE
    budget = RequestBudget(settings.sec_requests_per_second,len(quarters))
    contact = sec_contact(".env") if allow_fetch else None
    runs = []
    with ledger.database(db_path,settings.storage) as db:
        for quarter in quarters:
            url = archive.quarter_url(quarter)
            file = raw/f"{quarter}.zip"
            receipt = raw/f"{quarter}.json"
            try:
                if not file.exists() or not receipt.exists():
                    if not allow_fetch:
                        raise ValueError(f"Archive {quarter} is unavailable locally")
                    entry = bulk.acquire(quarter,url,contact,budget)
                    entry["retrieved_at"] = datetime.now(UTC).isoformat()
                    receipt.write_text(json.dumps(entry,indent=2)+"\n")
                runs.append(archive.ingest(db,file,json.loads(receipt.read_bytes()),quarter))
                print(json.dumps(runs[-1]),flush=True)
            except ProviderError as error:
                budget.counters.failed_requests += 1
                runs.append({"quarter":quarter,"status":"stopped","error":error.code})
                break
        db.execute("CHECKPOINT")
    return {"quarters":runs,"requests":asdict(budget.counters),"runtime_seconds":round(perf_counter()-started,4),
            "peak_rss_bytes":peak_rss_bytes(),"database_bytes":db_path.stat().st_size}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("archives","audit","shadow","verify","validate-source"))
    parser.add_argument("--start-quarter",default="2022q3")
    parser.add_argument("--end-quarter")
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--max-documents",type=int,default=8)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    settings = load_settings(Path("config/settings.yaml"))
    db_path = settings.data_dir/"event_intelligence/insider.duckdb"
    if args.stage=="archives":
        quarters = build_quarters(args.start_quarter,args.end_quarter or args.start_quarter)
        if not quarters:
            parser.error("Choose a nonempty range between 2013q1 and 2026q3")
        report = ingest_archives(settings,db_path,quarters,args.fetch)
    elif args.stage=="audit":
        from alpha_engine.insider.readiness import audit
        report = audit(settings,db_path)
    elif args.stage=="validate-source":
        from alpha_engine.insider.validation import check
        report = check(settings,db_path)
    elif args.stage=="shadow":
        from alpha_engine.insider.shadow import live
        report = live(settings,db_path,args.max_documents)
    else:
        from alpha_engine.insider.readiness import verify
        report = verify(settings,db_path)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open("x") as out:
            json.dump(report,out,default=str,indent=2)
            out.write("\n")
    print(json.dumps(report,default=str,indent=2),flush=True)


if __name__=="__main__":
    main()
