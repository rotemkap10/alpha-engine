"""Independently verify Phase 8B from frozen metadata and derived holdings."""
import gzip
import json
import shutil
from collections import defaultdict
from datetime import date, datetime
from hashlib import sha256
from math import isclose
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.ownership_archive import digest_file
from alpha_engine.features.ownership_recovery import registry_digest


def load(path):
    return json.loads(path.read_text())


def verify_pins(receipt, paths):
    expected = load(receipt)
    observed = {key: (registry_digest(path) if key == "registry" else digest_file(path))
                for key, path in paths.items()}
    if expected != observed:
        raise ValueError(f"Artifact differs from {receipt.name}")
    return len(expected)


def verify_sources(data, raw, reports):
    acquisition = load(reports / "acquisition.json")
    originals = load(reports / "originals.json")["documents"]
    archive_total = 0
    for archive in acquisition["archives"]:
        path = raw / f"{archive['quarter']}_form13f.zip"
        if path.stat().st_size != archive["bytes"] or digest_file(path) != archive["source"]["sha256"]:
            raise ValueError(f"Raw archive failed its receipt: {path.name}")
        archive_total += 1
    documents = [item["source"] for item in acquisition["lists"]]
    documents += [item["source"] for item in originals.values() if "source" in item]
    previous = data / "raw/phase8a/official_documents"
    for document in documents:
        filename = sha256(document["source_url"].encode()).hexdigest() + ".gz"
        path = raw / "official_documents" / filename
        if not path.exists():
            path = previous / filename
        with gzip.open(path, "rb") as file:
            file.readline()
            body = file.read()
        if sha256(body).hexdigest() != document["payload_sha256"]:
            raise ValueError(f"Original failed its payload receipt: {filename}")
    return archive_total, len(documents)


def verify_positions(processed, result):
    cutoffs = {date.fromisoformat(k): datetime.fromisoformat(r["acceptance_proxy_cutoff"])
               for k, r in result["snapshot_counts"].items()}
    clocks = {}
    for row in pq.read_table(processed / "filing_clocks.parquet").to_pylist():
        key = row["accession"]
        if key in clocks:
            raise ValueError("Duplicate SEC accession")
        clocks[key] = row["report_period"], row["acceptance_at"]
    managers = defaultdict(set)
    active_seen = set()
    for row in pq.read_table(processed / "active_filing_vintages.parquet").to_pylist():
        key = row["accession"]
        period, acceptance = clocks[key]
        if (key in active_seen or period != row["report_period"] or acceptance != row["acceptance_at"]
                or acceptance >= cutoffs[period]):
            raise ValueError("Active accession does not reconcile to its historical cutoff")
        managers[period].add(row["manager"])
        active_seen.add(key)

    holdings = defaultdict(set)
    for row in pq.read_table(processed / "standalone_candidate_positions.parquet").to_pylist():
        p, sid, code, manager = (row[k] for k in ("report_period", "security_id", "cusip", "manager"))
        owners = holdings[p, sid, code]
        if manager in owners or manager not in managers[p] or row["reported_shares"] <= 0:
            raise ValueError("Duplicate or ineligible manager position")
        owners.add(manager)
    features = pq.read_table(processed / "recovery_features.parquet")
    if any(k in features.schema.names for k in ("return", "label", "entry_open", "exit_open")):
        raise ValueError("A structural pilot has a numerical outcome column")
    formation = defaultdict(set)
    for row in features.to_pylist():
        p, q = row["previous_period"], row["report_period"]
        issue, code = row["security_id"], row["cusip"]
        joint = managers[p] & managers[q]
        prior = holdings[p, issue, code] & joint
        current = holdings[q, issue, code] & joint
        counts = [len(prior), len(current), len(prior & current), len(current - prior), len(prior - current), len(joint)]
        if counts != [row[k] for k in ("n_previous", "n_current", "n_persistent", "n_new_reported",
                                       "n_no_longer_reported", "continuing_managers")]:
            raise ValueError("Independent manager and position counts differ")
        if not isclose((len(current) - len(prior)) / len(joint), row["breadth_change"], abs_tol=1e-12):
            raise ValueError("Continuing-manager breadth differs")
        if row["mapping_route"].startswith("verified_") != (row["mapping_grade"] == "verified_dated"):
            raise ValueError("Advisory and verified evidence were conflated")
        if row["mapping_grade"] == "verified_dated" and row["momentum_formation_supported"] and row["structurally_compatible_path_60"]:
            if issue in formation[q]:
                raise ValueError("Duplicate eligible institutional feature")
            formation[q].add(issue)
    if {str(q): len(v) for q, v in formation.items()} != {
        q: r["verified_and_momentum_and_compatible_path"] for q, r in result["joins"].items()
    }:
        raise ValueError("Independent joined eligible sample differs")
    return len(clocks), len(active_seen), features.num_rows, sum(len(v) for v in holdings.values())


def main():
    start = perf_counter()
    data = load_settings(Path("config/settings.yaml")).data_dir
    raw, processed, reports = (data / folder / "phase8b" for folder in ("raw", "processed", "reports"))
    result = load(reports / "pilot_results.json")
    registration = verify_pins(reports / "registration.json", {
        "policy": Path("config/phase8b_13f_v1.json"), "registry": Path("docs/PHASE_8B_EXPERIMENT_REGISTRY.md"),
        "phase8a_policy": Path("config/phase8a_13f_v1.json"), "market_overlap": reports / "market_overlap.json",
    })
    mapping = verify_pins(reports / "mapping_registration.json", {
        "mapping_registry": Path("docs/PHASE_8B_MAPPING_CONTROLS.md"), "acquisition": reports / "acquisition.json",
        "sample": reports / "mapping_plan.json",
    })
    past = load(data / "reports/phase8a/replay.json")["digests"]
    frozen = {name: digest_file(data / "processed/phase8a/pilot" / name) for name in past}
    if past != frozen:
        raise ValueError("Prior Phase 8A derived evidence changed")
    archive_total, document_total = verify_sources(data, raw, reports)
    clocks, vintages, features, positions = verify_positions(processed / "pilot", result)
    storage = {key: sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
               for key, path in (("raw", raw), ("processed", processed), ("reports", reports))}
    if result["development_outcome_rows_read"] or result["holdout_outcome_rows_read"]:
        raise ValueError("Structural pilot accessed numerical outcomes")
    output = {"registration_digests": registration + mapping, "archive_digests": archive_total,
              "original_source_digests": document_total, "phase8a_digests_unchanged": len(frozen),
              "accession_clocks": clocks, "precutoff_active_accessions": vintages,
              "standalone_manager_positions": positions, "independently_recomputed_features": features,
              "data_bytes_by_phase_folder_at_verification": storage, "available_disk_bytes": shutil.disk_usage(data).free,
              "runtime_seconds": round(perf_counter() - start, 3), "peak_rss_bytes": peak_rss_bytes()}
    save_json(reports / "verification.json", output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
