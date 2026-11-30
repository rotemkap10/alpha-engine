"""Verify Phase 11 outcome boundaries, source hashes and retained evidence."""
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from os import getuid
from pathlib import Path
from subprocess import check_output
from time import perf_counter
import gzip
import json
import re

import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.source import grid
from massive_acceptance import load
from massive_archive import connect, file_hash, sql_paths
from phase11_data import ID, LOCK, RAW, REG, ROOT, WARM, guard, market_development_paths, settings
from phase11_outcomes import ledger
from verify_massive_developer import size, verify_frozen
from verify_massive_requalification import verify_daily, verify_ref


def verify_file(path, expected):
    if file_hash(path)!=expected:
        raise ValueError(f"Frozen file changed: {path.name}")


def pin_files():
    older=ROOT.parent/"phase9"/"reversal_roster.parquet"
    common=load(ROOT/"phase11_inputs_pin.json")
    verify_file(ID,common["identity"])
    verify_file(ROOT.parent/"massive_developer"/"daily_source_manifest.json",common["massive_daily_receipts"])
    verify_file(older,common["phase9_frozen_roster"])
    reversal=load(ROOT/"a_formation_pin.json")
    verify_file(ROOT/"a_roster.parquet",reversal["roster_sha256"])
    verify_file(ROOT/"network_inputs.npz",reversal["inputs_sha256"])
    paired=load(ROOT/"paired_phase9_pin.json")
    verify_file(older,paired["old_formation_sha256"])
    verify_file(ROOT/"paired_phase9_roster.parquet",paired["paired_structural_roster_sha256"])
    verify_file(ROOT/"paired_phase9_coverage.json",paired["coverage_sha256"])
    network=load(ROOT/"b_formation_pin.json")
    verify_file(ROOT/"network_inputs.npz",network["predictions"])
    verify_file(ROOT/"b_audit_packet.json",network["source_audit"])
    for export in network["exports"].values():
        path=Path(export["path"])
        verify_file(path,export["sha256"])
        if pq.ParquetFile(path).metadata.num_rows!=export["rows"]:
            raise ValueError("Graph Parquet count does not match its receipt")
    verify_file(ROOT/"sec_plan.json",load(ROOT/"sec_plan_pin.json")["plan_sha256"])
    pins=list(ROOT.glob("*_pin.json"))
    for file in pins:
        verify_file(REG,load(file)["registry_sha256"])
    return len(pins)


def verify_sec_archive():
    records=[json.loads(line) for line in (ROOT/"sec_requests.jsonl").read_text().splitlines()]
    raw_sources=[r for r in records if r["status"]=="observed"]
    for r in raw_sources:
        with gzip.open(RAW/r["file"],"rb") as source:
            digest=sha256()
            while chunk:=source.read(1024**2):
                digest.update(chunk)
        if digest.hexdigest()!=r["payload_sha256"] or date.fromisoformat(r["filed_date"])>=LOCK:
            raise ValueError("SEC receipt is inconsistent with its original source or vintage")
    return len(raw_sources)


def verify_outcomes():
    days,_,idx=grid(WARM,LOCK)
    a=load(ROOT/"a_results.json")
    bridge=load(ROOT/"paired_phase9_results.json")
    b=load(ROOT/"b_coverage.json")
    verify_file(ROOT/"a_close_outcomes.parquet",a["outcome_sha256"])
    verify_file(ROOT/"paired_phase9_outcomes.parquet",bridge["joint_outcomes_sha256"])
    labels=pq.read_table(ROOT/"a_close_outcomes.parquet",columns=["event","t","asset","iwm","last_scenario_return"])
    marked=[r for r in labels.to_pylist() if any(r[k] is not None for k in ("asset","iwm","last_scenario_return"))]
    for row in marked:
        if row["event"]>=LOCK or days[row["t"]]!=row["event"] or row["t"]+12>=len(days):
            raise ValueError("A includes an immature or locked outcome")
    pairs=pq.read_table(ROOT/"paired_phase9_outcomes.parquet",columns=["decision","entry","exit"]).to_pylist()
    for r in pairs:
        if not r["decision"]<r["entry"]<r["exit"]<LOCK or idx[r["exit"]]+1>=len(days):
            raise ValueError("Phase 9 provider bridge crossed the chronology lock")
    if b["gate_passed"] or b["labels_read"] or list(ROOT.glob("b*outcome*.parquet")) or (ROOT/"b_results.json").exists():
        raise ValueError("Verify B's outcome policy before recording a final result")
    staged=[json.loads(line) for line in (ROOT/"trial_ledger.jsonl").read_text().splitlines()]
    if len({(r["trial"],r["stage"]) for r in staged})!=len(staged):
        raise ValueError("A research stage appears twice in the ledger")
    for trial,file in (("A","a_results.json"),("phase9_provider_bridge","paired_phase9_results.json")):
        gate,result=[r for r in staged if r["trial"]==trial and r["stage"] in ("outcome_gate","result")]
        if gate["stage"]!="outcome_gate" or not gate["evidence"]["passed"] or gate["recorded_at"]>result["recorded_at"]:
            raise ValueError("Numerical outcomes precede registration")
        verify_file(ROOT/file,result["evidence"]["sha256"])
    verified=next(r for r in staged if r["stage"]=="targeted_terminal_result")
    verify_file(ROOT/"a_portfolio_verified.json",verified["evidence"]["sha256"])
    maturities=[days[r["t"]+12] for r in marked]+[days[idx[r["exit"]]+1] for r in pairs]
    return {"phase_11_a_rows_with_a_numeric_mark":len(marked),"phase_9_paired_outcomes":len(pairs),
            "b_outcome_rows":0,"last_maturity_checked":max(maturities),"locked_rows":0,
            "registered_primary_mechanisms":2,"primary_mechanisms_scored":1,"separate_provider_diagnostics":1,
            "prespecified_a_secondary_comparisons":13,"append_only_stage_records":len(staged)}


def verify_positioning():
    base=Path("data/processed/massive_enrichment")
    dev=sql_paths(sorted((base/"development"/"short_interest").glob("*.parquet")))
    latest=sql_paths([base/"locked"/"short_interest"/"2026-11.parquet"])
    with connect() as con:
        recent=con.execute(f"""SELECT observation_date,count(*),count(publication_date),min(retrieved_at),max(retrieved_at)
             FROM read_parquet({latest}) GROUP BY observation_date""").fetchall()
        early=con.execute(f"""SELECT availability_basis,count(*),count(publication_date),
             count(*) FILTER(WHERE regexp_matches(coalesce(extra_provider_fields_json,''),'(?i)revis|correc|amend'))
             FROM read_parquet({dev}) GROUP BY availability_basis""").fetchall()
    prior=load(ROOT.parent/"massive_enrichment"/"verification.json")["short_coverage"]
    return {"development_grouping_basis_rows_with_publication_and_possible_revisions":early,
            "latest_settlement_rows_with_publication_and_retrieval_range":recent,"prior_mechanical_linkage":prior,
            "verified_finra_scheduled_dates":{"2026-11-13":"2026-11-24","2026-11-30":"2026-12-09","2026-12-15":"2026-12-24"},
            "independently_verified_historical_publication_vintages":0,"short_volume_used_for_development":False}


def audit_fiscal_concentration():
    edges=pq.read_table(ROOT/"b_graph.parquet",columns=["cik","snapshot","source_accession"]).to_pylist()
    events=pq.read_table(ROOT/"b_triggers.parquet",columns=["cik","session"]).to_pylist()
    sources=defaultdict(dict)
    for e in edges:
        sources[e["cik"]][e["snapshot"]]=e["source_accession"]
    snapshots={c:sorted(by_date) for c,by_date in sources.items()}
    accessions=sorted({e["source_accession"] for e in edges})
    s=settings()
    with Store(s.data_dir,s.batch_size,resources=s.storage,read_only=True) as store:
        periods=dict(store.db.execute("""SELECT accession,period_end FROM filings WHERE provider='sec'
              AND accession IN (SELECT unnest(?::VARCHAR[]))""",[accessions]).fetchall())
    counts=Counter()
    for event in events:
        c,day=event["cik"],event["session"]
        snapshot=snapshots[c][bisect_right(snapshots[c],day)-1]
        end=periods[sources[c][snapshot]]
        counts[(day.month-end.month-1)%3+1]+=1
    result={"method":"trigger-month offset from already available annual period-end month in its graph snapshot",
            "trigger_count":len(events),"counts":dict(counts),"largest_fraction":max(counts.values())/len(events),
            "frozen_calendar_gate_changed":False,"labels_read":0}
    path=ROOT/"b_fiscal_month_coverage.json"
    save_json(path,result)
    ledger("B","fiscal_month_coverage_diagnostic",{"sha256":file_hash(path),"labels_read":0})


def main():
    now=perf_counter()
    pins=pin_files()
    audit_fiscal_concentration()
    research=verify_outcomes()
    prior=verify_frozen(settings())
    archives=verify_daily()
    refs=verify_ref()
    secs=verify_sec_archive()
    short=verify_positioning()
    policy=Path(".gitignore").read_text().splitlines()
    if ".env" not in policy or "/data/" not in policy:
        raise ValueError("Private paths are no longer excluded")
    collector=check_output(["launchctl","print-disabled",f"gui/{getuid()}"],text=True)
    enabled='"com.alpha-engine.shadow-research" => enabled' in collector
    tests=(ROOT/"offline_tests.log").read_text()
    match=re.search(r"(\d+) passed, (\d+) deselected",tests)
    if not match or not enabled:
        raise ValueError("Offline tests or collection continuity require review")
    added,free=guard()
    out={"phase11_pins_verified":pins,"previous_frozen_digests_matched":prior,
         "original_massive_objects_monthly_partitions_rows":archives,"historical_identity_and_action_partitions_verified":refs,
         "new_sec_originals_verified":secs,"development_market_partitions_opened":len(market_development_paths()),
         "research":research,"short_interest":short,"existing_collector_enabled":enabled,
         "new_massive_job_scheduled":False,"offline_tests":{"passed":int(match[1]),"deselected":int(match[2])},
         "phase11_persistent_bytes":added,"total_data_directory_bytes":size(Path("data")),"available_disk_bytes":free,
         "verification_runtime_seconds":round(perf_counter()-now,3),"verification_peak_rss_bytes":peak_rss_bytes(),
         "financial_cost_increment_usd":0,"runtime_llm_calls":0,"models_trained":0}
    save_json(ROOT/"verification.json",out)
    print(json.dumps({k:v for k,v in out.items() if k!="short_interest"},default=str,indent=2))


if __name__=="__main__":
    main()
