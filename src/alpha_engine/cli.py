from argparse import ArgumentParser, Namespace, SUPPRESS
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os
import sys
import time

import duckdb

from alpha_engine.config import Settings, load_settings
from alpha_engine.data.ingestion import (
    Window, begin_run, filings_ingestor, finish_run, fundamentals_ingestor, peak_rss_bytes,
    prices_ingestor, run_targets,
)
from alpha_engine.data.models import Security, utc_now
from alpha_engine.data.providers.alpaca import AlpacaHTTP, AlpacaProvider, RATE as ALPACA_RATE
from alpha_engine.data.providers.market_history import (
    MAX_REQUEST_RATE, MarketHistoryProvider, validate_headers as market_history_headers,
    validate_window as market_history_window,
)
from alpha_engine.data.providers.sec import SECEdgarProvider, SecBulk, SecHTTP, require_contact
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.data.providers.yahoo import YahooFinanceProvider
from alpha_engine.data.quality import audit, audit_scope, coverage, write_reports
from alpha_engine.data.storage import Store
from alpha_engine.data.universe import NasdaqDirectory, enrich_ciks, seeds, selected
from alpha_engine.features import cli as features

INGEST_COMMANDS = ("ingest-prices", "ingest-filings", "ingest-fundamentals")
DATA_TABLES = ("securities_master", "security_identifiers", "daily_prices", "corporate_actions", "filings",
               "fundamental_facts", "earnings_events", "verified_share_counts", "ingestion_runs",
               "ingestion_checkpoints", "data_quality_issues", "market_revisions")


def parser() -> ArgumentParser:
    root = ArgumentParser(description="Alpha Engine data infrastructure")
    shared = ArgumentParser(add_help=False)
    shared.add_argument("--config", type=Path, default=SUPPRESS, help="Settings YAML (default config/settings.yaml)")
    shared.add_argument("--data-dir", type=Path, default=SUPPRESS)
    root.add_argument("--config", type=Path)
    root.add_argument("--data-dir", type=Path)
    commands = root.add_subparsers(dest="command", required=True)
    for command in ("init-db", "discover-universe", *INGEST_COMMANDS, "audit", "status", "coverage", "export-prices"):
        cli = commands.add_parser(command, parents=[shared])
        cli.add_argument("--memory-mib", type=int, help="DuckDB buffer memory budget in MiB")
        cli.add_argument("--threads", type=int, help="Maximum DuckDB worker threads")
        cli.add_argument("--temp-limit-mib", type=int, help="DuckDB spill budget in MiB")
        if command in ("status", "export-prices"):
            cli.add_argument("--read-only", action="store_true", help="Open an initialized database for shared read access")
        if command in (*INGEST_COMMANDS, "audit", "coverage"):
            cli.add_argument("--start", type=date.fromisoformat, help="Inclusive date")
            cli.add_argument("--end", type=date.fromisoformat, help="Exclusive date")
            cli.add_argument("--symbols", help="Comma-delimited tickers or security IDs")
            cli.add_argument("--max-securities", type=int, help="Maximum equities; benchmarks are additional")
        if command in (*INGEST_COMMANDS, "discover-universe"):
            cli.add_argument("--request-limit", type=int, help="Maximum HTTP requests for this command")
            cli.add_argument("--refresh", action="store_true", help="Bypass successful checkpoints and the provider disk cache")
        if command in INGEST_COMMANDS:
            cli.add_argument("--batch-size", type=int, help="Maximum rows per Arrow staging batch")
            cli.add_argument("--rate", type=float, help="Maximum requests per second for the selected provider")
            cli.add_argument("--no-resume", action="store_true", help="Reprocess completed work, reusing fresh cached payloads")
            cli.add_argument("--incremental", action="store_true", help="Start from contiguous completed windows with overlap")
            cli.add_argument("--overlap-days", type=int, help="Calendar days to re-fetch in incremental mode")
        if command in ("ingest-filings", "ingest-fundamentals"):
            cli.add_argument("--bulk-zip", type=Path, help="Use a previously acquired official SEC ZIP instead of network requests")
        if command == "ingest-prices":
            cli.add_argument("--provider", choices=("yahoo", "market_history", "alpaca"), default="yahoo",
                             help="Use an explicitly selected market data source")
        if command == "discover-universe":
            group = cli.add_mutually_exclusive_group()
            group.add_argument("--exchange-live", action="store_true", help="Fetch the two public Nasdaq Trader symbol directories")
            group.add_argument("--exchange-dir", type=Path, help="Read nasdaqlisted.txt and otherlisted.txt locally")
            cli.add_argument("--sec-map", action="store_true", help="Enrich matching exchange/ticker pairs using SEC's mapping")
        if command in ("audit", "coverage", "export-prices"):
            cli.add_argument("--provider", default="yahoo", help="Price provider name")
        if command == "export-prices":
            cli.add_argument("--output", required=True, type=Path, help="Destination Parquet file; destination must be new")
    features.add_commands(commands, shared)
    return root


def configure(args: Namespace) -> Settings:
    config = load_settings(args.config or Path("config/settings.yaml"))
    changes = {}
    for key in ("data_dir", "start", "end", "max_securities", "batch_size", "request_limit", "overlap_days"):
        value = getattr(args, key, None)
        if value is not None:
            changes[key] = value.resolve() if key == "data_dir" else value
    if getattr(args, "rate", None) is not None and not (args.command == "ingest-prices" and args.provider in ("market_history", "alpaca")):
        changes["yahoo_requests_per_second" if args.command == "ingest-prices" else "sec_requests_per_second"] = args.rate
    budgets = {key: value for key in ("memory_mib", "threads", "temp_limit_mib")
               if (value := getattr(args, key, None)) is not None}
    if args.command in features.COMMANDS and "memory_mib" not in budgets:
        budgets["memory_mib"] = 2304
    return replace(config, storage=replace(config.storage, **budgets), **changes)


def report_error(error: Exception) -> None:
    print(json.dumps({"code": getattr(error, "code", type(error).__name__), "detail": str(error)}), file=sys.stderr)


def http_client(config: Settings, name: str, budget: RequestBudget, agent: str, refresh: bool) -> HttpClient:
    cache = DiskCache(config.data_dir / "raw" / name, config.cache_days, budget)
    return HttpClient(name, agent, config.http, budget, cache, refresh=refresh)


def scoped_securities(store: Store, config: Settings, symbols: str | None) -> list[Security]:
    rows = store.securities()
    if symbols:
        requested = list(dict.fromkeys(item.strip() for item in symbols.split(",") if item.strip()))
        if not requested:
            raise ValueError("--symbols must contain a ticker or a security ID")
        by_id = {row.security_id: row for row in rows}
        matches = []
        for symbol in requested:
            choices = [by_id[symbol]] if symbol in by_id else [row for row in rows if row.ticker == symbol.upper()]
            if len(choices) != 1:
                raise ValueError(f"{'Ambiguous' if choices else 'Unknown'} symbol {symbol}; use a discovered security ID")
            if choices[0] not in matches:
                matches.append(choices[0])
        equities = [row for row in matches if not row.benchmark]
        kept = {row.security_id for row in equities[:config.max_securities]}
        return [row for row in matches if row.benchmark or row.security_id in kept]
    priority = {row.security_id: i for i, row in enumerate(seeds(config.universe_csv))}
    eligible = sorted((row for row in rows if selected(row, config.filters)),
                      key=lambda row: (priority.get(row.security_id, len(priority)), row.ticker, row.security_id))
    return [row for row in eligible if not row.benchmark][:config.max_securities] + [row for row in eligible if row.benchmark]


def discover(store: Store, config: Settings, args: Namespace) -> dict:
    if args.sec_map:
        require_contact(config.sec_user_agent)
    budget = RequestBudget(config.sec_requests_per_second, config.request_limit)
    started = time.perf_counter()
    run_id = begin_run(store, "universe", "reference", {"exchange_live": args.exchange_live, "exchange_dir": args.exchange_dir, "sec_map": args.sec_map})
    try:
        sample = seeds(config.universe_csv)
        directory: list[Security] = []
        source = None
        if args.exchange_live:
            client = http_client(config, "nasdaq_directory", budget, "alpha-engine/0.1 (personal research)", args.refresh)
            directory = NasdaqDirectory(client=client).securities()
        elif args.exchange_dir:
            directory = NasdaqDirectory(directory=args.exchange_dir).securities()
        if args.sec_map:
            client = http_client(config, "sec", budget, config.sec_user_agent, args.refresh)
            mapping, source = SECEdgarProvider(SecHTTP(client)).ticker_map()
            directory = enrich_ciks(directory, mapping)
        with store.transaction():
            store.save_securities(sample)
            store.save_securities(directory, cik_source=source)
            if args.sec_map and not directory:
                known = [row for row in sample if (row.ticker, row.exchange) in mapping]
                store.save_securities(enrich_ciks(known, mapping), cik_source=source)
        population = store.securities()
        counts: dict[str, int] = {}
        for row in population:
            counts[row.security_type] = counts.get(row.security_type, 0) + 1
        eligible = [row for row in population if selected(row, config.filters)]
        metrics = {"securities": len(population), "selected_by_filters": len(eligible), "types": counts,
                   "cik_mapped": sum(row.cik is not None for row in population), **asdict(budget.counters),
                   "runtime_seconds": round(time.perf_counter() - started, 4), "peak_rss_bytes": peak_rss_bytes()}
        return finish_run(store, run_id, "complete", metrics)
    except (ProviderError, ValueError, OSError) as error:
        return finish_run(store, run_id, "paused" if getattr(error, "stop", False) else "failed",
                          {**asdict(budget.counters), "runtime_seconds": round(time.perf_counter() - started, 4),
                           "peak_rss_bytes": peak_rss_bytes()}, f"{getattr(error, 'code', type(error).__name__)}: {error}")


def ingest(store: Store, config: Settings, args: Namespace, securities: list[Security], window: Window) -> dict:
    command = args.command
    prices = command == "ingest-prices"
    name = args.provider if prices else "sec"
    dataset = {"ingest-prices": "daily_prices", "ingest-filings": "filings", "ingest-fundamentals": "fundamental_facts"}[command]
    rate = config.yahoo_requests_per_second if prices else config.sec_requests_per_second
    if name == "alpaca":
        rate = ALPACA_RATE if args.rate is None else args.rate
        if not 0 < rate <= ALPACA_RATE:
            raise ValueError("Alpaca request rate must be between 0 and 2.5 requests per second")
    if name == "market_history":
        rate = MAX_REQUEST_RATE if args.rate is None else args.rate
        if not 0 < rate <= MAX_REQUEST_RATE:
            raise ValueError(f"Market History allows at most one dated request per 31 seconds (rate <= {MAX_REQUEST_RATE})")
    budget = RequestBudget(rate, config.request_limit)
    started = time.perf_counter()
    with ExitStack() as stack:
        scope = "remote"
        unmapped = ()
        try:
            if prices:
                cache = DiskCache(config.data_dir / "raw" / name, config.cache_days, budget)
                if name == "alpaca":
                    client = AlpacaHTTP(name, "alpha-engine/0.1 (private research)", config.http, budget,
                                        DiskCache(config.data_dir / "raw" / name, 0, budget), max_bytes=8 * 1024**2)
                    market = AlpacaProvider(client, securities)
                elif name == "market_history":
                    market_history_window(window.start, window.end)
                    previous = store.db.execute("""
                        SELECT max(finished_at) FROM ingestion_runs WHERE provider = 'market_history'
                        AND try_cast(json_extract_string(metrics, '$.requests') AS INTEGER) > 0
                    """).fetchone()[0]
                    if previous is not None:
                        budget.next_request = time.monotonic() + max(0, budget.interval - (utc_now() - previous).total_seconds())
                    client = HttpClient(name, "alpha-engine/0.1 (private research)", config.http, budget, cache,
                                        refresh=args.refresh or args.incremental, max_bytes=2 * 1024**2,
                                        validate_headers=market_history_headers)
                    market = MarketHistoryProvider(client)
                else:
                    market = YahooFinanceProvider(config.yahoo_authorized, config.http, budget, cache,
                                                  config.data_dir / "raw" / "yfinance_state", refresh=args.refresh or args.incremental)
                    stack.callback(market.close)
                targets = [row.security_id for row in securities]
                ingestor = prices_ingestor(store, market, securities)
            else:
                if args.bulk_zip:
                    bulk = stack.enter_context(SecBulk(args.bulk_zip, "filings" if command == "ingest-filings" else "fundamentals",
                                                       config.bulk_max_bytes, config.bulk_member_max_bytes))
                    documents = bulk
                    scope = f"bulk:{bulk.digest}"
                else:
                    documents = SecHTTP(http_client(config, name, budget, config.sec_user_agent, args.refresh or args.incremental))
                provider = SECEdgarProvider(documents)
                targets = list(dict.fromkeys(str(row.cik) for row in securities if row.cik is not None and not row.benchmark))
                unmapped = tuple(row.security_id for row in securities if row.cik is None and not row.benchmark)
                ingestor = filings_ingestor(store, provider) if command == "ingest-filings" else fundamentals_ingestor(store, provider)
        except (ProviderError, OSError) as error:
            run_id = begin_run(store, dataset, name, {**asdict(window), "targets": [row.security_id for row in securities]})
            return finish_run(store, run_id, "paused" if getattr(error, "stop", False) else "failed",
                              {**asdict(budget.counters), "runtime_seconds": round(time.perf_counter() - started, 4),
                               "peak_rss_bytes": peak_rss_bytes()}, f"{getattr(error, 'code', type(error).__name__)}: {error}")
        if not targets and not unmapped:
            raise ValueError("No selected securities have the required provider mapping")
        summary = run_targets(store, dataset, name, targets, window, ingestor, budget.counters,
                              resume=not (args.no_resume or args.refresh), incremental=args.incremental,
                              overlap_days=config.overlap_days, checkpoint_scope=scope,
                              progress=lambda line: print(line, file=sys.stderr, flush=True), unmapped=unmapped)
        summary["elapsed_seconds_including_setup"] = round(time.perf_counter() - started, 4)
        return summary


def status(store: Store, data_dir: Path) -> dict:
    sizes = {}
    for directory in ("raw", "processed", "reports"):
        sizes[directory] = sum(file.stat().st_size for file in (data_dir / directory).rglob("*") if file.is_file())
    available = {row[0] for row in store.db.execute("SHOW TABLES").fetchall()}
    derived = ("sec_normalized_v1", "sec_fiscal_calendar_v1", "sec_normalization_diagnostics_v1")
    tables = (*DATA_TABLES, *(name for name in derived if name in available))
    return {"database": str(store.path), "bytes_by_directory": sizes,
            "tables": {table: store.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in tables},
            "recent_runs": store.query("SELECT * FROM ingestion_runs ORDER BY started_at DESC LIMIT 10"),
            "checkpoints": store.query("SELECT dataset, status, count(*) AS windows FROM ingestion_checkpoints GROUP BY ALL ORDER BY 1, 2"),
            "quality_issues": store.query("SELECT dataset, severity, code, count(*) AS groups FROM data_quality_issues GROUP BY ALL ORDER BY 1, 2, 3")}


def export_prices(store: Store, output: Path, provider: str) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".parquet") as temp:
        store.db.execute("""COPY (SELECT * FROM daily_prices WHERE provider = $provider)
                         TO $destination (FORMAT PARQUET, COMPRESSION ZSTD)""",
                         {"provider": provider, "destination": temp.name})
        os.link(temp.name, output)
    return {"path": str(output), "bytes": output.stat().st_size}


def dispatch(store: Store, config: Settings, args: Namespace) -> tuple[dict, int]:
    cmd = args.command
    if cmd == "init-db":
        return {"database": str(store.path), "schema_version": 1}, 0
    if cmd == "discover-universe":
        result = discover(store, config, args)
        return result, 0 if result["status"] == "complete" else 2
    if cmd == "status":
        return status(store, config.data_dir), 0
    if cmd == "export-prices":
        return export_prices(store, args.output, args.provider), 0
    if not store.securities():
        with store.transaction():
            store.save_securities(seeds(config.universe_csv))
    securities = scoped_securities(store, config, args.symbols)
    window = Window(config.start, config.end)
    if cmd in INGEST_COMMANDS:
        result = ingest(store, config, args, securities, window)
        return result, 0 if result["status"] == "complete" else 2
    if cmd == "coverage":
        with audit_scope(store, securities, window):
            return write_reports(config.data_dir / "reports", window, coverage(store, window, args.provider)), 0
    run_id = begin_run(store, "audit", args.provider, {**asdict(window), "targets": [row.security_id for row in securities]})
    started = time.perf_counter()
    try:
        with audit_scope(store, securities, window):
            rows = coverage(store, window, args.provider)
            with store.transaction():
                issues = audit(store, run_id, window, args.provider, rows)
        summary = write_reports(config.data_dir / "reports", window, rows, issues, run_id=run_id)
    except BaseException as error:
        finish_run(store, run_id, "failed", {}, str(error))
        raise
    finish_run(store, run_id, "complete", {"issue_groups": len(issues), "runtime_seconds": time.perf_counter() - started})
    return summary, 0


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        config = configure(args)
        if args.command == features.LINEAR_COMMAND:
            for setting in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
                os.environ[setting] = "1"
            from alpha_engine.features.linear_study import run_linear_study

            result = run_linear_study(config.data_dir, args.output)
            print(json.dumps(result, indent=2))
            return 0
        if args.command == features.ACTION_COMMAND:
            from alpha_engine.features.action_pilot import reconcile_actions, run_actions

            result = run_actions("config/phase3c_pilot_v1.json", args.output)
            verified = reconcile_actions(args.output)
            print(json.dumps({**result, "matched_observations": verified["observations_logged"]}, indent=2))
            return 0
        with Store(config.data_dir, config.batch_size, resources=config.storage,
                   read_only=(getattr(args, "read_only", False)
                              or args.command in set(features.COMMANDS) - set(features.WRITE_COMMANDS))) as store:
            runner = features.dispatch if args.command in features.COMMANDS else dispatch
            result, exit_code = runner(store, config, args)
            print(json.dumps(result, default=str, indent=2))
            return exit_code
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except (ProviderError, ValueError, TypeError, KeyError, OSError, RuntimeError, duckdb.Error) as error:
        report_error(error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
