"""Diagnose Yahoo access and run one authorized connection probe."""
from argparse import ArgumentParser
from pathlib import Path
import fcntl
import json

from alpha_engine.config import load_settings
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.yahoo_acceptance import probe, versions_and_methods


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("inventory", "probe", "status", "audit"))
    a = p.parse_args()
    settings = load_settings(Path("config/settings.yaml"))
    out = settings.data_dir/"reports/phase5c"
    out.mkdir(parents=True, exist_ok=True)
    with (out/"workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = out/"probe.json"
        if a.stage == "inventory":
            report = versions_and_methods(settings.data_dir)
            save_json(out/("offline_inventory_"+report["packages"]["yfinance"]+".json"), report)
        elif a.stage == "probe":
            report = probe(settings, out)
        elif a.stage == "audit":
            report = local_audit(settings)
            save_json(out/"local_audit.json", report)
        else:
            report = json.loads(path.read_bytes()) if path.is_file() else {"status": "probe_pending"}
    print(json.dumps(report, indent=2, default=str))


def local_audit(settings):
    """Read provider row counts and the existing eligibility evidence without prices."""
    from time import perf_counter
    from alpha_engine.data.ingestion import peak_rss_bytes
    from alpha_engine.data.storage import Store
    from alpha_engine.features.pead_evidence import digest

    started = perf_counter()
    reports = settings.data_dir/"reports"
    readiness = json.loads((reports/"phase5a/audit.json").read_bytes())["universe"]
    with Store(settings.data_dir, settings.batch_size, resources=settings.storage, read_only=True) as store:
        baseline = {
            table: store.query(f"SELECT provider,count(*) AS observations,count(DISTINCT security_id) AS securities "
                               f"FROM {table} GROUP BY provider ORDER BY provider")
            for table in ("daily_prices", "corporate_actions")
        }
        checkpoints = store.db.execute("SELECT count(*) FROM ingestion_checkpoints WHERE provider='yahoo'").fetchone()[0]
    return {"archive_provider_rows": baseline, "existing_yahoo_ingestion_checkpoints": checkpoints,
            "eligible_universe": {k: readiness[k] for k in
                                  ("conditional_reusable_universe", "strict_admissions", "vendor_total_return_admissions")},
            "historical_outcome_values_projected": False, "actual_provider_requests": 0,
            "phase5a_audit_sha256": digest(reports/"phase5a/audit.json"),
            "runtime_seconds": round(perf_counter()-started, 3), "peak_rss_bytes": peak_rss_bytes(), "cost_usd": 0}


if __name__ == "__main__":
    main()
