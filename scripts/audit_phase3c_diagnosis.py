"""Verify Phase 3C boundaries and quantify historical placeholder exposure."""

from argparse import ArgumentParser
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qs, urlsplit
import json
import shutil

import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.regimes import HOLDOUT_START

CLOCKS = ("event_id", "security_id", "entry_session_30", "exit_session_30", "decision_session", "validation_fold_mask_30")
PREDICTORS = {"security_id", "ticker_label_current", "cik", "decision_session", "decision_at",
              "market_observation_session", "availability_proxy_at", "start_session", "end_session",
              "raw_price_momentum", "vendor_daily_median_dollar_volume_20", "start_payload_sha256",
              "end_payload_sha256", "ticker_label_basis", "feature_version", "strict_eligibility"}


def read_json(path):
    return json.loads(path.read_bytes())


def checks(data_dir):
    started = perf_counter()
    reports = data_dir / "reports"
    registration = read_json(Path("src/alpha_engine/features/phase3b_linear_v1.json"))
    manifest = reports / registration["manifest_name"]
    old_study = reports / registration["dataset_name"]
    for path, expected in ((manifest, registration["manifest_sha256"]), (old_study, registration["dataset_sha256"])):
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen historical artifact mismatch")
    expected_protocol = read_json(manifest)["protocol_sha256"]
    if sha256(Path("src/alpha_engine/features/phase3a_protocol_v1.json").read_bytes()).hexdigest() != expected_protocol:
        raise ValueError("Frozen Phase 3A protocol mismatch")
    model_run = read_json(reports/"phase3b_linear_v1/report.json")
    if sha256(Path("src/alpha_engine/features/phase3b_linear_v1.json").read_bytes()).hexdigest() != model_run["registration_sha256"]:
        raise ValueError("Frozen Phase 3B registry mismatch")

    inputs = pq.ParquetFile(old_study).read(columns=list(CLOCKS), use_threads=False)
    if any(r["decision_session"] >= HOLDOUT_START or
           r["exit_session_30"] and r["exit_session_30"] >= HOLDOUT_START for r in inputs.to_pylist()):
        raise ValueError("Unexpected holdout date in historical event clocks")
    ids = read_json(reports/"phase1d_alpaca_cohort.json")
    with Store(data_dir, read_only=True) as store:
        zero_rows, zero_securities, zero_flat = store.db.execute("""
            SELECT count(*),count(DISTINCT security_id),count_if(open=high AND low=close AND open=close)
            FROM daily_prices WHERE session<? AND provider='alpaca' AND volume=0
              AND security_id IN (SELECT unnest(?::VARCHAR[]))
        """, [HOLDOUT_START, ids]).fetchone()
        store.db.register("phase3c_clock_projection", inputs)
        any_path, entry, exit_, endpoint = store.db.execute("""
            SELECT count(DISTINCT e.event_id),
                   count(DISTINCT CASE WHEN p.session=e.entry_session_30 THEN e.event_id END),
                   count(DISTINCT CASE WHEN p.session=e.exit_session_30 THEN e.event_id END),
                   count(DISTINCT CASE WHEN p.session IN (e.entry_session_30,e.exit_session_30) THEN e.event_id END)
            FROM phase3c_clock_projection e JOIN daily_prices p
              ON p.security_id=e.security_id AND p.session BETWEEN e.entry_session_30 AND e.exit_session_30
            WHERE p.provider='alpaca' AND p.session<? AND e.decision_session<? AND e.exit_session_30<?
              AND p.volume=0 AND e.validation_fold_mask_30<>0
        """, [HOLDOUT_START]*3).fetchone()
        eps, eps_issuers = store.db.execute("""
            SELECT count(*),count(DISTINCT cik) FROM fundamental_feature_snapshots
            WHERE mode='exploratory' AND available_at>=TIMESTAMPTZ '2020-01-01 05:00:00+00'
              AND available_at<TIMESTAMPTZ '2023-01-01 05:00:00+00'
              AND CAST(flags AS VARCHAR) LIKE '%suspect_eps_scale_discontinuity%'
        """).fetchone()
        db_path = store.path

    actions = reports/"phase3c_alpaca_pilot"
    action_run = read_json(actions/"report.json")
    by_name = {r["name"]:r for r in action_run["cases"]}
    verified_payload_paths = set()
    for case in by_name.values():
        for source in [case["action_response"], *case["bars"].values()]:
            origin = source.get("provenance")
            if not origin:
                continue
            args = parse_qs(urlsplit(origin["source_url"]).query)
            for key in ("start", "end"):
                if date.fromisoformat(args[key][0]) >= HOLDOUT_START:
                    raise ValueError("Alpaca request crossed holdout")
            file = actions/origin["file"]
            if sha256(file.read_bytes()).hexdigest() != origin["payload_sha256"]:
                raise ValueError("Alpaca receipt failed content check")
            verified_payload_paths.add(file)
    alias = by_name["facebook_ticker_change"]["bars"]
    exact = read_json(actions/alias["exact"]["provenance"]["file"])["bars"]
    anchored = read_json(actions/alias["raw"]["provenance"]["file"])["bars"]["META"]
    old = {r["t"]:r for r in exact["FB"]}
    new = {r["t"]:r for r in anchored}
    placeholders = [r for r in exact["META"] if r["t"] in old and r["v"] == 0 and r["n"] == 0
                    and r["o"] == r["h"] == r["l"] == r["c"]]
    alias_evidence = {"pre_change_fb_days":len(old), "same_ohlcv_and_provider_fields_in_anchored_META":sum(
        r == new.get(day) for day, r in old.items()), "zero_trade_exact_META_placeholders":len(placeholders),
        "placeholder_close_values":sorted({r["c"] for r in placeholders})}
    timing_path = reports/"phase3c_earnings_timing"
    timing = read_json(timing_path/"report.json")
    for row in timing["cases"]:
        for role in ("index","exhibit"):
            origin = row["exhibit_99_evidence"].get(role)
            if origin and sha256((timing_path/origin["file"]).read_bytes()).hexdigest() != origin["payload_sha256"]:
                raise ValueError("SEC archive receipt mismatch")
    if timing["outcome_columns_read"]:
        raise ValueError("A timing audit projected outcome columns")

    momentum_path = reports/"phase3c_momentum"
    forecast = pq.ParquetFile(momentum_path/"predictors_only.parquet")
    if set(forecast.schema_arrow.names) != PREDICTORS:
        raise ValueError("Unexpected column in the predictor-only export")
    for r in forecast.read(columns=["decision_session","decision_at","availability_proxy_at","strict_eligibility"],
                           use_threads=False).to_pylist():
        if r["decision_session"] >= HOLDOUT_START or r["availability_proxy_at"] >= r["decision_at"] or r["strict_eligibility"]:
            raise ValueError("Invalid predictor-only timing or mode")
    original_db = read_json(reports/"phase3b_linear_v1/verification.json")
    stat = db_path.stat()
    if stat.st_size != original_db["database_bytes"] or stat.st_mtime_ns != original_db["database_modified_at_ns"]:
        raise ValueError("Authoritative DuckDB changed since the previous verification")
    result = {"holdout":HOLDOUT_START, "phase3a_and_3b_hashes_matched":True, "database_size_and_mtime_unchanged":True,
              "forecast_outcomes_read":False, "momentum_predictor_rows_verified":forecast.metadata.num_rows,
              "existing_event_parquet_columns_projected":CLOCKS, "pre_holdout_vendor_zero_volume": {
                  "rows":zero_rows, "securities":zero_securities, "flat_ohlc_rows":zero_flat},
              "pre_holdout_validation_event_zero_volume_exposure":{
                  "path_events":any_path,"entry_events":entry,"exit_events":exit_,"either_endpoint_events":endpoint},
              "suspect_eps_scale_snapshot_flags_development":{"snapshots":eps,"issuers":eps_issuers},
              "alias_evidence":alias_evidence,"alpaca_source_payloads_verified":len(verified_payload_paths),
              "database_bytes":stat.st_size,"free_bytes":shutil.disk_usage(db_path).free,
              "runtime_seconds":round(perf_counter()-started,4),"peak_rss_bytes":peak_rss_bytes(),"cost_usd":0}
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--data-dir", default=Path("data"), type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    result = checks(args.data_dir)
    with args.output.open("x") as out:
        json.dump(result,out,default=str,indent=2)
        out.write("\n")
    print(json.dumps(result,default=str))
