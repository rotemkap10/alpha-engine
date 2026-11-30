"""Read-only Phase 5A universe, momentum readiness and text inventory."""
from argparse import ArgumentParser
from datetime import date
from pathlib import Path
from time import perf_counter
import fcntl
import json

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.research_benchmark import build_universe, evaluate_momentum, registration
from alpha_engine.features.text_readiness import audit_text


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "prospective", "actions", "verify"))
    args = parser.parse_args()
    clock = perf_counter()
    settings = load_settings(Path("config/settings.yaml"))
    out = settings.data_dir/"reports/phase5a"
    out.mkdir(parents=True, exist_ok=True)
    with (out/"workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        result = execute(settings, out, args.stage)
        result.update(runtime_seconds=round(perf_counter()-clock, 3), peak_rss_bytes=peak_rss_bytes(), cost_usd=0)
        save_json(out/(args.stage+".json"), result)
    print(json.dumps(result, indent=2, default=str))


def execute(settings, out, stage):
    ledger = settings.data_dir/"event_intelligence/insider.duckdb"
    if stage == "actions":
        from alpha_engine.features.research_action_receipt import collect_missing
        return collect_missing(settings, out)
    if stage == "audit":
        with Store(settings.data_dir, settings.batch_size, resources=settings.storage, read_only=True) as store:
            audit, data = build_universe(settings, store, out)
            save_json(out/"text_readiness.json", audit_text(settings, store, data, registration()))
            return {"universe": audit, "momentum": evaluate_momentum(settings, store, out, audit, data)}
    if stage == "verify":
        from alpha_engine.features.pead_evidence import digest
        from alpha_engine.features.research_universe import POLICY
        from alpha_engine.insider.readiness import verify
        audit = json.loads((out/"audit.json").read_bytes())["universe"]
        expected = {settings.data_dir/path: value for path, value in audit["sources_sha256"].items()}
        expected.update({POLICY: audit["policy_sha256"], out/"intervals.json": audit["intervals_sha256"],
                         out/"issuer_months.parquet": audit["issuer_months_sha256"]})
        if any(digest(path) != value for path, value in expected.items()):
            raise ValueError("Phase 5A sources or derived archive failed checksum verification")
        return {**verify(settings, ledger), "phase5a_inputs_and_outputs_verified": len(expected)}
    from run_phase4c import monitoring, verify
    prior = json.loads((settings.data_dir/"reports/phase4c/daily.json").read_bytes())
    return {"monitor": monitoring(settings, ledger, date(2026, 11, 27)), "integrity": verify(settings, ledger),
            "pending_fresh_originals_at_latest_hydration":
                prior["queue"]["after_hydration"]["composition"]["fresh_form4_pending"]}


if __name__ == "__main__":
    main()
