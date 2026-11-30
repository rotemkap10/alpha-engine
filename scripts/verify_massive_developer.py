"""Independently reconcile retained Massive pilot evidence and frozen local inputs."""
from collections import Counter
from datetime import date, timedelta
from hashlib import sha256
from os import getuid
from pathlib import Path
from subprocess import check_output
from time import perf_counter
import gzip
import re
import shutil

import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.source import RAW_BASIS, grid
from audit_massive_probe import comparison
from massive_acceptance import LOCK, REGISTRY, load, path_for
from massive_archive import archive_listing, daily_paths, file_hash
from massive_gate_diagnostics import file_rows, reasons
from run_massive_developer import Client, PROCESSED, RAW, REPORT
from verify_phase9 import check_history


def latest_overlap(latest):
    """Compare marks under current symbol labels as an operational QA diagnostic."""
    market=Path(f"data/event_intelligence/prospective_momentum/{latest}/daily_bars.parquet")
    existing=pq.read_table(market,columns=["ticker","open","high","low","close","volume","adjustment"]).to_pylist()
    if any(r["adjustment"]!=RAW_BASIS for r in existing):
        raise ValueError("Unexpected basis in ongoing Alpaca sample")
    source=file_rows(latest)
    active={ticker for ticker,row in source.items() if reasons(row)=="trade_activity"}
    pairs=[(source[r["ticker"]],r,r["ticker"],latest) for r in existing if r["ticker"] in active and r["volume"]>0]
    paired={x[2] for x in pairs}
    return {"date":latest,"scope":"symbol-only technical overlap","alpaca_bars":len(existing),
            "alpaca_positive_volume":sum(r["volume"]>0 for r in existing),
            "alpaca_only_or_inactive_on_massive":sum(r["ticker"] not in active for r in existing),
            "alpaca_positive_paired":len(pairs),"massive_activity_ticker_strings":len(active),
            "both_benchmarks_paired":{"SPY","IWM"}<=paired,"raw_comparison":comparison(pairs)}


def verify_frozen(settings):
    reports=settings.data_dir/"reports/phase9"
    checks=load(reports/"reversal_replay.json")["digests"]
    checks["text_outcomes.parquet"]=load(reports/"text_replay.json")["digest"]
    for name,digest in checks.items():
        if file_hash(reports/name)!=digest:
            raise ValueError("A frozen Phase 9 artifact changed")
    return check_history(settings.data_dir)+len(checks)


def size(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def main():
    start=perf_counter()
    paid=load(REPORT/"preflight.json")
    accepted=load(REPORT/"acceptance.json")
    diagnostic=load(REPORT/"gate_diagnostics.json")
    sources={r["day"]:r for r in [*paid["s3_control_objects"],*accepted["s3_receipts"]] if r["status"]==200}
    counts=Counter()
    symbol_strings=set()
    traded_strings=set()
    for day,receipt in sources.items():
        path=path_for(day)
        if path.stat().st_size!=receipt["bytes"] or file_hash(path)!=receipt["sha256"] or load(path.with_suffix(".json"))!=receipt:
            raise ValueError("A sampled gzip failed independent receipt verification")
        rows=file_rows(day)
        if len(rows)!=receipt["rows"]:
            raise ValueError("A sampled gzip row count changed")
        counts.update(reasons(row) for row in rows.values())
        symbol_strings.update(rows)
        traded_strings.update(t for t,r in rows.items() if reasons(r)=="trade_activity")
    if dict(counts)!=diagnostic["classification"]:
        raise ValueError("The quality diagnosis did not replay")
    available={r["day"] for r in archive_listing()}
    expected,_,_=grid(date.fromisoformat(min(available)),date.fromisoformat(max(available))+timedelta(days=1))
    if {d.isoformat() for d in expected}!=available:
        raise ValueError("The signed listing changed against the NYSE calendar")
    if sha256(REGISTRY.read_bytes()).hexdigest()!=load(REPORT/"acceptance_precommit.json")["registry_sha256"]:
        raise ValueError("The precommitted acceptance protocol changed")
    if accepted["acquisition_accepted"]:
        raise ValueError("The original failed acceptance receipt was altered")
    qualification=REPORT/"requalification.json"
    later_gate=qualification.exists() and load(qualification)["acquisition_accepted"]
    bulk_present=daily_paths(development=True) or daily_paths(development=False) or (REPORT/"bulk_progress.json").exists()
    if bulk_present and not later_gate:
        raise ValueError("Bulk results exist without later requalification")
    secrets=[s.encode() for s in Client().secrets]
    for root in (RAW,REPORT,PROCESSED):
        for p in root.rglob("*"):
            if p.is_file():
                raw=gzip.decompress(p.read_bytes()) if p.suffix==".gz" else p.read_bytes()
                if any(s in raw for s in secrets):
                    raise ValueError("Credential values found in retained pilot files")
    if not {".env","/data/"}<=set(Path(".gitignore").read_text().splitlines()):
        raise ValueError("Private paths are missing their ignore rules")
    enabled=check_output(["launchctl","print-disabled",f"gui/{getuid()}"],text=True)
    if not re.search(r'"com\.alpha-engine\.shadow-research"\s*=>\s*enabled',enabled):
        raise ValueError("The prospective collector is no longer enabled")
    rest=paid["externally_observed_requests"]["rest"]+accepted["rest_requests_this_stage"]+diagnostic["rest_attempts_this_call"]
    if rest!=120:
        raise ValueError("Failed to reconcile the bounded paid request counts")
    tests=(REPORT/"offline_tests.log").read_text()
    matched_tests=re.search(r"\b\d+ passed, \d+ deselected\b",tests)
    if not matched_tests:
        raise ValueError("A successful offline suite receipt is missing")
    recent=latest_overlap(max(available))
    save_json(REPORT/"transition_overlap.json",recent)
    settings=load_settings(Path("config/settings.yaml"))
    audit=load(REPORT.parent/"phase6a"/"feature_audit.json")
    result={"files_verified":len(sources),"archive_total_retained_raw_bytes":sum(r["bytes"] for r in sources.values()),
            "raw_phase_bytes":size(RAW),"report_phase_bytes_excluding_this_receipt":size(REPORT)-(REPORT/"verification.json").stat().st_size
            if (REPORT/"verification.json").exists() else size(REPORT),"processed_phase_bytes":size(PROCESSED),
            "free_bytes":shutil.disk_usage(".").free,"data_directory_logical_bytes":size(Path("data")),
            "sample_ticker_strings":len(symbol_strings),"sample_ticker_strings_with_activity":len(traded_strings),
            "verified_frozen_digests":verify_frozen(settings),"protected_holdout_earliest_date":str(LOCK),
            "fresh_raw_holdout_qa_days":sum(d>=str(LOCK) for d in sources),"strategy_outcomes_read":0,
            "paid_rest_requests":rest,"s3_requests":paid["externally_observed_requests"]["s3"]+accepted["s3_requests_this_stage"],
            "license_cost_usd":79,"additional_spend_usd":0,"shadow_scheduler_enabled":True,
            "offline_test_results":matched_tests.group(),"credential_value_scan":"pass, values excluded",
            "prior_catalogued_features":audit["catalogue_count"],"prior_extra_recovered_fields":audit["recovered_market_fields"],
            "prior_feature_matrix_rows":audit["matrix_rows"],"new_matrix_rows":0,"new_model_runs":0,
            "latest_overlap_pairs":recent["alpaca_positive_paired"],"runtime_seconds":round(perf_counter()-start,3),
            "peak_rss_bytes":peak_rss_bytes()}
    output=REPORT/("original_acceptance_replay.json" if later_gate else "verification.json")
    save_json(output,result)
    print(result)


if __name__=="__main__":
    main()
