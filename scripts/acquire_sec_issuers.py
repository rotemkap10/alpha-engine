"""Run gated SEC ingestion against the persisted daily SIP cohort."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import replace
from datetime import date
import json
import os
from pathlib import Path
import shutil
from time import perf_counter
from zipfile import ZipFile

from alpha_engine.cli import configure, ingest, parser
from alpha_engine.data.ingestion import Window, peak_rss_bytes
from alpha_engine.data.normalization import materialize
from alpha_engine.data.storage import Store

from normalize_sec import validate_originals

WINDOW = Window(date(2016, 1, 1), date(2026, 11, 25))
STAGES = (500, 1500, 3000)


def sec_cohort(store):
    securities = {security.security_id:security for security in store.securities()}
    actual = {row["security_id"] for row in store.query("""
        SELECT security_id FROM daily_prices WHERE provider='alpaca' AND close>0
        GROUP BY security_id HAVING count(*)>=20
    """)}
    cohort = json.loads(Path("data/reports/phase1d_alpaca_cohort.json").read_text())
    picked = {}
    for stable_id in cohort:
        row = securities[stable_id]
        if stable_id in actual and row.cik is not None and not row.benchmark:
            picked.setdefault(row.cik, row)
    # Fill remaining issuer targets with listed SEC-mapped equities once the SIP overlap is exhausted.
    for row in securities.values():
        if (row.cik is not None and not row.benchmark and row.security_type == "common_stock"
                and row.listing_status == "listed_observed" and row.exchange in {"XNYS","XNAS","XASE"}):
            picked.setdefault(row.cik, row)
    return list(picked.values())


def archive_eligibility(plan, root):
    wanted = {f"CIK{row.cik:010}.json" for row in plan}
    members = {}
    for dataset in ("filings", "fundamentals"):
        with ZipFile(root / f"{dataset}.zip") as archive:
            members[dataset] = {name for entry in archive.infolist()
                                if (name := entry.filename.rsplit("/",1)[-1]) in wanted}
    eligible, missing = [], []
    for row in plan:
        home = f"CIK{row.cik:010}.json"
        absent = [dataset for dataset, names in members.items() if home not in names]
        if absent:
            missing.append({"cik":row.cik,"ticker":row.ticker,"missing_archive_members":absent})
        else:
            eligible.append(row)
    return eligible, missing


def coverage(store, ciks):
    return store.query("""
        SELECT
          count(DISTINCT f.cik) AS issuers_with_facts,
          count(DISTINCT d.cik) AS issuers_with_filings,
          count(DISTINCT n.cik) AS issuers_with_quarterly_metric,
          count(DISTINCT CASE WHEN n.metric='diluted_eps' THEN n.cik END) AS issuers_with_usable_diluted_eps
        FROM (SELECT unnest(?::BIGINT[]) AS cik) target
        LEFT JOIN (SELECT DISTINCT cik FROM fundamental_facts WHERE provider='sec') f USING (cik)
        LEFT JOIN (SELECT DISTINCT cik FROM filings WHERE provider='sec') d USING (cik)
        LEFT JOIN (SELECT DISTINCT cik,metric FROM sec_normalized_v1 WHERE period_kind='quarter'
                  AND coalesce(verified_available_at,acceptance_proxy_at) IS NOT NULL) n USING (cik)
    """, [ciks])[0]


def failed_gate(metrics, scope_size):
    unsuccessful = (metrics.get("failed") or 0) + (metrics.get("partial") or 0)
    return metrics["status"] in {"paused","failed"} or unsuccessful > .04 * scope_size


def bulk_memory_gib():
    try:
        physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return 1
    return max(1, min(5, physical // (3 * 1024**3)))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--through", type=int, choices=STAGES, default=3000)
    cli.add_argument("--bulk", type=Path, default=Path("data/raw/sec_bulk"))
    cli.add_argument("--remote", action="store_true", help="Use the SEC JSON endpoints instead of the bulk archives")
    cli.add_argument("--memory-mib", type=int, help="Override the backfill buffer budget")
    cli.add_argument("--threads", type=int, help="Override the DuckDB thread budget")
    cli.add_argument("--temp-limit-mib", type=int, help="Override the DuckDB spill budget")
    args = cli.parse_args()
    reports = Path("data/reports")
    options = parser().parse_args(["ingest-filings","--request-limit","7000",
                                   "--start",WINDOW.start.isoformat(),"--end",WINDOW.end.isoformat()])
    config = configure(options)
    with ExitStack() as connection:
        memory_mib = (bulk_memory_gib() * 1024 if args.through > 500 else config.storage.memory_mib)
        resources = replace(config.storage, memory_mib=memory_mib if args.memory_mib is None else args.memory_mib,
                            threads=config.storage.threads if args.threads is None else args.threads,
                            temp_limit_mib=(config.storage.temp_limit_mib if args.temp_limit_mib is None
                                            else args.temp_limit_mib),
                            checkpoint_mib=256 if args.through > 500 else config.storage.checkpoint_mib)

        def fresh_store():
            connection.close()
            store = connection.enter_context(Store(config.data_dir, config.batch_size, resources=resources))
            store.db.execute("SET preserve_insertion_order = false")
            return store

        store = fresh_store()
        ciks = [r["cik"] for r in store.query("SELECT DISTINCT cik FROM fundamental_facts WHERE provider='sec'")]
        baseline_start = perf_counter()
        materialize(store, ciks)
        baseline = validate_originals(store,reports)
        baseline.update(issuer_scope=len(ciks),runtime_seconds=round(perf_counter()-baseline_start,4),
                        peak_rss_bytes=peak_rss_bytes())
        baseline_path = reports / "phase1d_sec_normalization_baseline.json"
        baseline_output = json.dumps(baseline,indent=2,default=str)+"\n"
        if not baseline_path.exists():
            baseline_path.write_text(baseline_output)
        (reports / "phase1d_sec_normalization_latest.json").write_text(baseline_output)
        if not baseline["passed"]:
            return 2
        plan = sec_cohort(store)
        if not args.remote:
            plan, absent = archive_eligibility(plan, args.bulk)
            (reports / "phase1d_sec_unavailable_archive_members.json").write_text(json.dumps(absent,indent=2)+"\n")
        (reports / "phase1d_sec_cohort.json").write_text(json.dumps([
            {"cik":row.cik,"security_id":row.security_id,"ticker":row.ticker} for row in plan
        ],indent=2)+"\n")
        completed = {r["cik"] for r in store.query("""
            SELECT try_cast(target AS BIGINT) AS cik FROM ingestion_checkpoints
            WHERE provider='sec' AND status='complete' AND dataset IN ('filings','fundamental_facts')
              AND actual_start<=? AND actual_end>=?
            GROUP BY target HAVING count(DISTINCT dataset)=2
        """, [WINDOW.start,WINDOW.end])}
        for stage in STAGES:
            if stage > args.through:
                break
            chosen = plan[:stage]
            if stage > len(chosen) and stage != 3000:
                break
            pending = [row for row in chosen if row.cik not in completed]
            storage_free = shutil.disk_usage(config.data_dir).free
            if storage_free < max(7*1024**3, len(pending)*12*1024**2):
                print(json.dumps({"stage":stage,"paused":"free_disk_budget","bytes_free":storage_free}),flush=True)
                return 2
            timestamp = perf_counter()
            metrics = {}
            for command, dataset in (("ingest-filings","filings"),("ingest-fundamentals","fundamentals")):
                if not pending:
                    break
                store = fresh_store()
                options.command = command
                options.bulk_zip = None if args.remote else args.bulk / f"{dataset}.zip"
                metrics[dataset] = ingest(store,config,options,pending,WINDOW)
                if failed_gate(metrics[dataset], len(chosen)):
                    break
            result = {"stage":stage,"selected_issuer_targets":len(chosen),"new_targets":len(pending),
                      "scope_shortfall":stage-len(chosen),"free_bytes_before":storage_free,
                      "duckdb_memory_budget_mib":resources.memory_mib,
                      "duckdb_checkpoint_threshold":store.db.execute("SELECT current_setting('checkpoint_threshold')").fetchone()[0],
                      "metrics":metrics}
            metric_failure = any(failed_gate(r, len(chosen)) for r in metrics.values())
            if pending:
                # Release hot ART index buffers before running the calendar and fact joins.
                store = fresh_store()
                materialize(store, [row.cik for row in pending])
            result["quality"] = coverage(store, [row.cik for row in chosen])
            result["passed"] = not metric_failure and result["quality"]["issuers_with_quarterly_metric"] >= .8*len(chosen)
            result["elapsed_seconds"] = round(perf_counter()-timestamp,4)
            result["peak_rss_bytes"] = peak_rss_bytes()
            path = reports / f"phase1d_sec_{stage}.json"
            previous = json.loads(path.read_text()) if path.exists() else None
            if pending or not previous or previous["passed"] != result["passed"] or previous["quality"] != result["quality"]:
                if previous:
                    result["prior_runs"] = [*previous.pop("prior_runs", []), previous]
                path.write_text(json.dumps(result,indent=2,default=str)+"\n")
            print(json.dumps(result,default=str),flush=True)
            if not result["passed"]:
                return 2
            completed.update(row.cik for row in chosen)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
