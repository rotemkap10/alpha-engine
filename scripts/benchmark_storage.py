"""Benchmark local storage with explicitly synthetic prices in a new directory."""

from argparse import ArgumentParser
from dataclasses import asdict
from datetime import date
from pathlib import Path
from random import Random
import json
import time

from alpha_engine.cli import export_prices
from alpha_engine.data.calendar import sessions
from alpha_engine.data.ingestion import Window, begin_run, finish_run, peak_rss_bytes, prices_ingestor, run_targets
from alpha_engine.data.models import MarketBatch, Price, Security, Source, utc_now
from alpha_engine.data.providers.transport import Counters
from alpha_engine.data.quality import audit, audit_scope, coverage, write_reports
from alpha_engine.data.storage import Store

BASE_START = date(2016, 11, 25)

class SyntheticMarket:
    name = "synthetic_benchmark"

    def __init__(self):
        self.calls = 0
        self.at = utc_now()

    def history(self, security, start, end):
        self.calls += 1
        rng = Random(security.security_id)
        base = rng.uniform(18, 160)
        rows = []
        for session in sessions(BASE_START, end):
            base *= rng.uniform(0.975, 1.026)
            open_, close = round(base * rng.uniform(0.98, 1.02), 4), round(base, 4)
            high = round(max(open_, close) * rng.uniform(1.001, 1.03), 4)
            low = round(min(open_, close) * rng.uniform(0.97, 0.999), 4)
            volume = rng.randrange(10_000, 10_000_000)
            if session >= start:
                rows.append(Price(session, open_, high, low, close, volume, round(close * 0.95, 4), "USD", "synthetic"))
        return MarketBatch(rows, [], Source(self.name, "fixture://generated", self.at))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--securities", type=int, default=100, choices=(10, 100, 500, 1500, 3000))
    args = parser.parse_args()
    directory = args.output_directory
    directory.mkdir(parents=True, exist_ok=False)
    market = SyntheticMarket()
    window = Window(BASE_START, date(2026, 11, 25))
    securities = [Security(f"synthetic-{i:04}", f"SYN{i:04}", f"Synthetic security {i}", "XNYS",
                           "fixture://generated", market.at, security_type="common_stock") for i in range(args.securities)]
    with Store(directory) as store:
        with store.transaction():
            store.save_securities(securities)
        targets = [row.security_id for row in securities]
        do_work = prices_ingestor(store, market, securities)
        first = run_targets(store, "daily_prices", market.name, targets, window, do_work, Counters())
        second = run_targets(store, "daily_prices", market.name, targets, window, do_work, Counters())
        later = Window(window.start, date(2026, 11, 27))
        # Direct fixture processing uses its own fixed time window independently of the CLI clock.
        incremental = run_targets(store, "daily_prices", market.name, targets[:10], later, do_work,
                                  Counters(), incremental=True)
        before = time.perf_counter()
        run_id = begin_run(store, "audit", market.name, asdict(window))
        with audit_scope(store, securities, window):
            rows = coverage(store, window, market.name)
            with store.transaction():
                issues = audit(store, run_id, window, market.name, rows)
        report = write_reports(directory / "reports", window, rows, issues, run_id=run_id)
        audit_seconds = time.perf_counter() - before
        finish_run(store, run_id, "complete", {"runtime_seconds": audit_seconds, "issue_groups": len(issues)})
        before = time.perf_counter()
        parquet = export_prices(store, directory / "prices.parquet", market.name)
        parquet_seconds = time.perf_counter() - before
        stored = store.db.execute("SELECT count(*) FROM daily_prices").fetchone()[0]
        db_path = store.path
    result = {
        "dataset": "synthetic only", "securities": len(securities), "rows_in_database": stored,
        "database_bytes": db_path.stat().st_size, "parquet_bytes": parquet["bytes"],
        "synthetic_provider_calls": market.calls, "first": first, "resume": second, "incremental": incremental,
        "audit_seconds": round(audit_seconds, 4), "parquet_seconds": round(parquet_seconds, 4),
        "price_coverage": report["prices"], "quality_issue_groups": report["quality_issue_groups"],
        "peak_rss_bytes": peak_rss_bytes(),
    }
    (directory / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
