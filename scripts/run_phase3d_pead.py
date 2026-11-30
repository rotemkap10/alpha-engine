"""Run or verify the Phase 3D evidence and readiness stages."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json

import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.pead_actions import verify_action_evidence
from alpha_engine.features.pead_evidence import digest, fetch_archives, freeze_sample, frozen_source, read_sample
from alpha_engine.features.pead_quality import ARMS, run_corrected
from alpha_engine.features.regimes import HOLDOUT_START, holdout_clock


def verify(config, root):
    started = perf_counter()
    sample = read_sample(root)
    report = json.loads((root/"corrected_manifest.json").read_bytes())
    dataset = root/"corrected_readiness.parquet"
    if digest(dataset)!=report["corrected_dataset_sha256"] or report["return_columns_projected"]:
        raise ValueError("Unexpected corrected dataset hash or return projection")
    if digest(frozen_source(config.data_dir))!=report["frozen_phase3a_sha256"]:
        raise ValueError("Phase 3A data changed")
    linear_root = config.data_dir/"reports/phase3b_linear_v1"
    earlier_linear = json.loads((linear_root/"verification.json").read_bytes())
    model_report = json.loads((linear_root/"report.json").read_bytes())
    if digest("src/alpha_engine/features/phase3b_linear_v1.json")!=model_report["registration_sha256"]:
        raise ValueError("Frozen Phase 3B experiment registry changed")
    if digest(linear_root/"validation_predictions.parquet")!=earlier_linear["prediction_sha256"]:
        raise ValueError("Frozen Phase 3B prediction artifact changed")
    if digest("src/alpha_engine/features/phase3a_protocol_v1.json")!=report["phase3a_protocol_sha256"]:
        raise ValueError("Frozen Phase 3A evaluation protocol changed")
    momentum = json.loads((config.data_dir/"reports/phase3c_momentum/report.json").read_bytes())
    if digest("config/phase3c_momentum_v1.json")!=momentum["registration_sha256"]:
        raise ValueError("Momentum registration changed")
    arms = [f"{arm}_{name}" for arm in ARMS for name in ("decision_session","entry_session","exit_session","maturity_at")]
    columns = ["event_id","corrected_sue_inputs","corrected_feature_cutoff","corrected_decision_at",
               "strict_eligible","matched_all_arms_same_fold",*arms]
    parquet = pq.ParquetFile(dataset)
    if any("return" in name for name in parquet.schema_arrow.names):
        raise ValueError("Corrected readiness dataset unexpectedly contains returns")
    rows = parquet.read(columns=columns,use_threads=False).to_pylist()
    if len(rows)!=len(sample) or {r["event_id"] for r in rows}!={r["event_id"] for r in sample}:
        raise ValueError("Dataset and sample event identifiers differ")
    boundary = holdout_clock(HOLDOUT_START)
    for row in rows:
        if row["strict_eligible"]:
            raise ValueError("A pilot event was promoted to strict eligibility")
        cutoff, decision = row["corrected_feature_cutoff"],row["corrected_decision_at"]
        if cutoff and (not decision or not cutoff<decision<boundary):
            raise ValueError("Corrected decision crossed the eligibility boundary")
        for item in row["corrected_sue_inputs"]:
            same_release = item["version_id"].startswith("phase3d:exhibit:")
            if (same_release and item["available_at"]!=cutoff) or (
                    not same_release and item["available_at"]>=cutoff):
                raise ValueError("SUE input was not available on the registered release clock")
        for arm in ARMS:
            for k in ("decision_session","entry_session","exit_session"):
                if row[f"{arm}_{k}"] and row[f"{arm}_{k}"]>=HOLDOUT_START:
                    raise ValueError("An arm session crossed the locked holdout")
            if row[f"{arm}_maturity_at"] and row[f"{arm}_maturity_at"]>=boundary:
                raise ValueError("An arm target would mature inside the holdout")
    counts = 0
    for row in map(json.loads,(root/"archive_receipts.jsonl").read_text().splitlines()):
        for role in ("index","exhibit"):
            source = row.get(role)
            if source:
                if digest(root/source["file"])!=source["payload_sha256"]:
                    raise ValueError("SEC receipt checksum mismatch")
                counts += 1
    market_cases = verify_action_evidence(root)
    with Store(config.data_dir,config.batch_size,resources=config.storage,read_only=True) as store:
        dated, total = store.db.execute("""
            SELECT count(DISTINCT CASE WHEN valid_from<? OR valid_to<? THEN security_id END),
                   count(DISTINCT security_id)
            FROM security_identifiers
            WHERE scheme='ticker' AND security_id IN (SELECT unnest(?::VARCHAR[]))
        """,[HOLDOUT_START,HOLDOUT_START,[row["security_id"] for row in sample]]).fetchone()
    database = (config.data_dir/"processed/alpha.duckdb").stat()
    if (database.st_size,database.st_mtime_ns)!=(earlier_linear["database_bytes"],earlier_linear["database_modified_at_ns"]):
        raise ValueError("Authoritative database changed")
    return {"checks_passed":True,"holdout_start":str(HOLDOUT_START),"numeric_return_columns_checked":0,
            "verified_events":len(rows),"verified_SEC_receipts":counts,"verified_market_cases":len(market_cases),
            "historical_dated_ticker_mappings":dated,"sample_members_with_ticker_record":total,
            "all_frozen_inputs_match":True,"database_bytes":database.st_size,
            "runtime_seconds":round(perf_counter()-started,4),"peak_rss_bytes":peak_rss_bytes()}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","earnings","actions","build","verify"))
    cli.add_argument("--config",type=Path,default=Path("config/settings.yaml"))
    cli.add_argument("--root",type=Path)
    args = cli.parse_args()
    config = load_settings(args.config)
    root = args.root or config.data_dir/"reports/phase3d_pead_v1"
    started = perf_counter()
    if args.stage=="earnings":
        result = fetch_archives(root)
    elif args.stage=="actions":
        result = run_action_evidence(root)
    elif args.stage=="verify":
        result = verify(config,root)
    else:
        stage = freeze_sample if args.stage=="freeze" else run_corrected
        with Store(config.data_dir,config.batch_size,resources=config.storage,read_only=True) as store:
            result = stage(store,config.data_dir,root)
    result.setdefault("runtime_seconds",round(perf_counter()-started,4))
    result.setdefault("peak_rss_bytes",peak_rss_bytes())
    print(json.dumps(result,default=str,indent=2))


if __name__=="__main__":
    main()
