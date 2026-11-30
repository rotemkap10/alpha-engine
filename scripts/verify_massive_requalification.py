"""Verify the complete isolated Massive archive and preserved experiment boundaries."""
from collections import Counter
from datetime import date
from hashlib import sha256
from os import getuid
from pathlib import Path
from subprocess import check_output
from time import perf_counter
import gzip
import re
import shutil

import pyarrow.parquet as pq
import pyarrow as pa

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.data.providers.alpaca import read_headers
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.phase6a_inputs import cited_universe
from alpha_engine.features.source import MARKET_PROVIDER, RAW_BASIS
from massive_acceptance import LOCK, load, path_for
from massive_archive import archive_listing, connect, daily_paths, file_hash, sql_paths
from massive_reference import NORMAL
from massive_requalification import REGISTRY
from run_massive_developer import Client, PROCESSED, RAW, REPORT
from verify_massive_developer import size, verify_frozen


def verify_daily():
    listing=archive_listing()
    records=load(REPORT/"daily_source_manifest.json")
    if [x["day"] for x in records]!=[x["day"] for x in listing]:
        raise ValueError("Daily receipt membership differs from the licensed listing")
    months=Counter()
    rows={}
    for listed,r in zip(listing,records,strict=True):
        path=path_for(r["day"])
        if (path.stat().st_size!=r["bytes"] or r["bytes"]!=listed["bytes"] or r["sha256"]!=file_hash(path)
                or r!=load(path.with_suffix(".json"))):
            raise ValueError("Original gzip and frozen receipt do not match")
        months[r["day"][:7]]+=r["rows"]
    for dev in (True,False):
        for path in daily_paths(development=dev):
            if (path.stem<LOCK.isoformat()[:7])!=dev:
                raise ValueError("A daily archive partition crosses the outcome boundary")
            r=load(path.with_suffix(".json"))
            parquet=pq.ParquetFile(path)
            count=parquet.metadata.num_rows
            if file_hash(path)!=r["normalized_sha256"] or count!=r["rows"] or count!=months[path.stem]:
                raise ValueError("Normalized monthly equivalence check failed")
            if r["misaligned_daily_rows"]!=sum(e[2] for e in r.get("timestamp_exceptions",[])):
                raise ValueError("A retained timing exception lacks its receipt")
            rows[path.stem]=count
    if set(rows)!=set(months) or sum(rows.values())!=sum(r["rows"] for r in records):
        raise ValueError("Daily source and normalized rows do not reconcile")
    return len(records),len(rows),sum(rows.values())


def verify_ref():
    reference=load(REPORT/"historical_reference.json")
    groups=reference["membership"]["parquet"]+reference["action_summary"]["parquet"]
    for x in groups:
        path=Path(x["file"])
        if pq.ParquetFile(path).metadata.num_rows!=x["rows"] or file_hash(path)!=x["sha256"]:
            raise ValueError("Historical membership or corporate-action outputs changed")
    return len(groups)


def safe_artifacts():
    tokens=tuple(Client().secrets)+tuple(read_headers(Path(".env")).values())
    secret_values=[s.encode() for s in tokens]
    for group in (RAW,REPORT):
        for file in group.rglob("*"):
            if not file.is_file():
                continue
            data=gzip.decompress(file.read_bytes()) if file.suffix==".gz" else file.read_bytes()
            if any(s in data for s in secret_values):
                raise ValueError("Credential value detected in a retained phase artifact")
    flags=Path(".gitignore").read_text().splitlines()
    if ".env" not in flags or "/data/" not in flags:
        raise ValueError("Private paths have no repository ignore policy")


def old_security_census(settings):
    """Measure Alpaca coverage and use vendor exit evidence only for a retrospective census."""
    universe=cited_universe(settings)
    spans=[{"security_id":sid,"cik":interval.cik,"ticker":interval.symbol,
            "first_day":interval.first.day,"last_day":interval.last.day}
           for sid,items in universe.intervals.items() for interval in items]
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        store.db.register("existing_identity_census",pa.Table.from_pylist(spans))
        evidence=store.db.execute("""SELECT DISTINCT i.security_id,i.cik,i.ticker
               FROM existing_identity_census i JOIN daily_prices p USING(security_id)
               WHERE p.provider=? AND p.adjustment=? AND p.session>=? AND p.session<?
                 AND p.session BETWEEN i.first_day AND i.last_day
                 AND p.open>0 AND p.close>0 AND p.volume>0 AND p.payload_sha256 IS NOT NULL""",
               [MARKET_PROVIDER,RAW_BASIS,date(2016,11,28),LOCK]).fetchall()
    with connect() as con:
        con.register("legacy",pa.Table.from_pylist([{"security_id":sid,"cik":cik,"ticker":ticker}
                                                   for sid,cik,ticker in evidence]))
        members=sql_paths(sorted(NORMAL.glob("membership_????.parquet")))
        links,exits=con.execute(f"""WITH m AS (SELECT * FROM read_parquet({members},union_by_name=true)
                 WHERE security_type='CS' AND share_class_figi IS NOT NULL),
            classes AS (SELECT cik,ticker,min(share_class_figi) AS figi FROM m
                        WHERE active_snapshot AND ref_session<DATE '{LOCK}' GROUP BY cik,ticker
                        HAVING count(DISTINCT share_class_figi)=1),
            historical_exits AS (SELECT DISTINCT share_class_figi AS figi FROM m WHERE NOT active_snapshot
                  AND substr(delisted_at_raw,1,10) BETWEEN '2016-11-28' AND '2026-11-25')
            SELECT count(DISTINCT l.security_id), count(DISTINCT l.security_id) FILTER(WHERE e.figi IS NOT NULL)
            FROM legacy l JOIN classes c USING(cik,ticker) LEFT JOIN historical_exits e USING(figi)
        """).fetchone()
    return {"alpaca_bookended_security_ids_with_positive_mark":len({r[0] for r in evidence}),
            "alpaca_ids_with_unambiguous_dated_massive_common_class":links,
            "alpaca_ids_with_vendor_reported_delisting_in_full_archive_window":exits,
            "used_only_for_retrospective_census":True}


def main():
    start=perf_counter()
    if load(REPORT/"acceptance.json")["acquisition_accepted"]:
        raise ValueError("The original failed gate was altered")
    if sha256(REGISTRY.read_bytes()).hexdigest()!=load(REPORT/"requalification_precommit.json")["registry_sha256"]:
        raise ValueError("The independent requalification registration changed")
    counts=verify_daily()
    references=verify_ref()
    safe_artifacts()
    settings=load_settings(Path("config/settings.yaml"))
    enabled=check_output(["launchctl","print-disabled",f"gui/{getuid()}"],text=True)
    if not re.search(r'"com\.alpha-engine\.shadow-research"\s*=>\s*enabled',enabled):
        raise ValueError("Existing collection agent is disabled")
    coverage=load(REPORT/"historical_coverage.json")
    if coverage["holdout_technical_prices_used_for_coverage"] or coverage["numeric_return_labels"]:
        raise ValueError("Unauthorized outcome evaluation or locked sample")
    windows=coverage["reference_coverage"]
    transitions=load(REPORT/"historical_ticker_transitions.json")
    if (file_hash(Path(windows["identity_parquet"]))!=windows["sha256"] or
        file_hash(Path(transitions["file"]))!=transitions["sha256"]):
        raise ValueError("An identity or historical symbol output changed")
    reports=REPORT/"requalification_offline_tests.log"
    tests=re.search(r"\b\d+ passed, \d+ deselected\b",reports.read_text())
    if not tests:
        raise ValueError("A passing offline suite receipt is required")
    prior=load(REPORT/"verification.json")
    baseline=prior["raw_phase_bytes"]+prior["report_phase_bytes_excluding_this_receipt"]+prior["processed_phase_bytes"]
    result={"sessions_verified":counts[0],"monthly_partitions_verified":counts[1],"rows_verified":counts[2],
            "reference_and_action_exports_verified":references,"original_frozen_digests":verify_frozen(settings),
            "holdout_boundary":LOCK,"strategy_outcomes_read":0,"new_models_trained":0,
            "raw_phase_bytes":size(RAW),"normalized_phase_bytes":size(PROCESSED),"reports_phase_bytes":size(REPORT),
            "previous_phase_bytes":baseline,"data_directory_bytes":size(Path("data")),
            "disk_free_bytes":shutil.disk_usage(".").free,"collector_enabled":True,
            "legacy_security_census":old_security_census(settings),
            "credential_scan":"passed","offline_tests":tests.group(),"financial_cost_increment_usd":0,
            "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}
    result["storage_growth_bytes"]=result["raw_phase_bytes"]+result["normalized_phase_bytes"]+result["reports_phase_bytes"]-baseline
    save_json(REPORT/"requalification_verification.json",result)
    print(result)


if __name__=="__main__":
    main()
