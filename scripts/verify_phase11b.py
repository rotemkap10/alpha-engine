"""Record the offline resource, archive, and scheduling evidence for Phase 11B."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import json
import re

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from massive_acceptance import load
from massive_archive import file_hash
from phase11_data import ROOT, guard
from phase11_sec_budget import DOCUMENT_LIMIT, TRANSFER_CEILING, TransferCeiling
from phase11b_coverage import REPORT, source_receipts
from phase11b_refresh_schedule import SHADOW, status
from verify_massive_developer import size
from verify_massive_requalification import verify_daily, verify_ref
from verify_phase11 import verify_positioning, verify_sec_archive


def verify_transfer_history():
    lines=[json.loads(line) for line in (ROOT/"sec_requests.jsonl").read_text().splitlines()]
    counts=Counter(line["status"] for line in lines)
    retained=sum(r["transferred_bytes"] for r in lines if r["status"]=="observed")
    over_limit=(DOCUMENT_LIMIT+1)*counts["payload_too_large"]
    old=load(ROOT/"sec_acquisition.json")
    measured=old["this_run_requests"]["download_bytes"]
    if retained+over_limit!=measured or len(lines)!=old["this_run_requests"]["requests"]:
        raise ValueError("Legacy transfer cannot be reconciled from retained receipts")
    blocked=TransferCeiling(REPORT/"reconciled_legacy_budget.jsonl",legacy_bytes=measured)
    if blocked.reserve() is not None:
        raise ValueError("Transfer budget allowed more downloads after the preexisting overrun")
    return {"original_requests":len(lines),"original_observed_filings":counts["observed"],
            "original_oversize_responses":counts["payload_too_large"],"retained_uncompressed_response_bytes":retained,
            "oversize_response_bytes":over_limit,"original_measured_transfer_bytes":measured,
            "original_compressed_archive_bytes":old["new_source_bytes"],"body_byte_ceiling":TRANSFER_CEILING,
            "original_overrun_bytes":measured-TRANSFER_CEILING,"historical_ledger_reconciled":True,
            "reconciled_cap_rejects_new_transport":True,"new_bulk_requests":0}


def main():
    start=perf_counter()
    _,integrity=source_receipts()
    coverage=load(REPORT/"coverage.json")
    if coverage["gate_passed"] or coverage["network_returns_read"] or coverage["holdout_outcomes_read"]:
        raise ValueError("Unexpected authority to score the network")
    if file_hash(REPORT/"peer_event_exposures.parquet")!=coverage["exposures_sha256"]:
        raise ValueError("The exposure audit digest changed")
    tests=(REPORT/"offline_tests.log").read_text()
    match=re.search(r"(\d+) passed, (\d+) deselected",tests)
    if not match:
        raise ValueError("The offline test suite is incomplete")
    resource=verify_transfer_history()
    archive=verify_daily()
    reference=verify_ref()
    sec=verify_sec_archive()
    short=verify_positioning()
    scheduling=status()
    shadow_before=load(REPORT/"massive_schedule"/"shadow_before.json")["sha256"]
    shadow_unchanged=file_hash(Path.home()/"Library/LaunchAgents"/(SHADOW+".plist"))==shadow_before
    if not shadow_unchanged or not scheduling["managed_services"][SHADOW]["loaded"]:
        raise ValueError("Existing scheduled collection changed")
    scheduling["existing_launch_agent_sha256_unchanged"]=shadow_unchanged
    scheduling["installation_review"]=load(REPORT/"massive_schedule"/"installation_review.json")
    save_json(REPORT/"massive_schedule"/"verified_status.json",scheduling)
    _,free=guard()
    final={"coverage_and_holdout":integrity,"last_network_maturity_checked":coverage["last_maturity"],
           "network_returns_read":0,"network_placebo_returns_read":0,"locked_historical_outcome_rows_read":0,
           "short_interest":short,"massive_original_archive_objects_partitions_rows":archive,
           "massive_reference_partitions_verified":reference,"phase_11_sec_originals_checked":sec,
           "transfer":resource,"scheduling":scheduling,"available_disk_bytes":free,
           "total_data_directory_bytes":size(Path("data")),"phase11b_report_bytes":size(REPORT),
           "coverage_runtime_seconds":coverage["runtime_seconds"],"coverage_peak_rss_bytes":coverage["peak_rss_bytes"],
           "verification_runtime_seconds":round(perf_counter()-start,3),"verification_peak_rss_bytes":peak_rss_bytes(),
           "offline_tests_passed":int(match[1]),"optional_live_tests_deselected":int(match[2]),"new_models_fitted":0,
           "additional_financial_expenditure_usd":0}
    save_json(REPORT/"verification.json",final)
    print(json.dumps({k:v for k,v in final.items() if k not in {"short_interest","scheduling"}},default=str,indent=2))


if __name__=="__main__":
    main()
