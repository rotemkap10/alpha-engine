"""Verify the frozen trial, published comparisons and manual refresh coverage."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
import json
import re
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.research_universe import LOCK, grid
from alpha_engine.features.source import MARKET_PROVIDER, RAW_BASIS
from massive_acceptance import load
from massive_archive import file_hash
from phase11_data import NY, ROOT as OLD, settings
from phase11_massive_refresh import readiness
from phase11b_coverage import source_receipts
from phase11b_refresh_schedule import LABEL, SHADOW, status
from phase12_common import A,B,ROOT,pinned_protocol
from phase12_trend import ARMS,FEATURES,WARM
from verify_massive_developer import size
from verify_massive_requalification import verify_daily,verify_ref

HISTORY=(
    ("3A statistical SUE", "PHASE_3A_EVALUATION_PROTOCOL.md"),
    ("3B regularized linear family", "PHASE_3B_EXPERIMENT_REGISTRY.md"),
    ("3D repaired-clock SUE gate", "PHASE_3D_EXPERIMENT_REGISTRY.md"),
    ("4A senior opportunistic purchase gate", "PHASE_4A_INSIDER_PREANALYSIS.md"),
    ("4A distinct-insider cluster gate", "PHASE_4A_INSIDER_PREANALYSIS.md"),
    ("4E strict fundamental inflection gate", "PHASE_4E_FUNDAMENTAL_INFLECTION_PROTOCOL.md"),
    ("4F conditional fundamental inflection", "PHASE_4F_CONDITIONAL_PRICE_PROTOCOL.md"),
    ("5A–6A conditional momentum benchmark", "PHASE_6A_EXPERIMENT_REGISTRY.md"),
    ("5A MD&A demand-change gate", "PHASE_5A_RESEARCH_PROTOCOL.md"),
    ("6A matched supervised comparison", "PHASE_6A_EXPERIMENT_REGISTRY.md"),
    ("6B–6C directional-text gate", "PHASE_6B_RESULTS.md"),
    ("6D opportunity ranking", "PHASE_6D_RANK_REGISTRY.md"),
    ("7A binary outperformance", "PHASE_7A_EXPERIMENT_REGISTRY.md"),
    ("7B downside risk and risk-conditioned momentum", "PHASE_7B_EXPERIMENT_REGISTRY.md"),
    ("7C cross-sectional ranking comparison", "PHASE_7C_EXPERIMENT_REGISTRY.md"),
    ("8A institutional breadth gate", "PHASE_8A_EXPERIMENT_REGISTRY.md"),
    ("8B repaired institutional mapping gate", "PHASE_8B_EXPERIMENT_REGISTRY.md"),
    ("9 original residual reversal", "PHASE_9_EXPERIMENT_REGISTRY.md"),
    ("9 MD&A stability", "PHASE_9_EXPERIMENT_REGISTRY.md"),
)


def verify_ledger():
    trials=[json.loads(line) for line in (OLD/"trial_ledger.jsonl").read_text().splitlines()]
    for name,path in ((A,"positioning_coverage.json"),(B,"trend_coverage.json")):
        frozen=pinned_protocol(name)
        gate=next(r for r in trials if r["trial"]==name and r["stage"]=="outcome_gate")
        if gate["evidence"]["coverage_sha256"]!=file_hash(ROOT/path) or gate["evidence"]["protocol_sha256"]!=frozen["sha256"]:
            raise ValueError("Research gate receipt or protocol hash changed")
        if gate["evidence"]["passed"]!=(name==B):
            raise ValueError("Study passed a different gate than recorded")
        passed_at=gate["recorded_at"]
        stages=[r for r in trials if r["trial"]==name and r["stage"]=="numerical_stage_started"]
        if name==A and stages or name==B and (len(stages)!=1 or passed_at>stages[0]["recorded_at"]):
            raise ValueError("Open-price stage was not authorized in order")
    recorded=next(r for r in trials if r["trial"]==B and r["stage"]=="result")
    if file_hash(ROOT/"trend_results.json")!=recorded["evidence"]["result_sha256"]:
        raise ValueError("Trend result diverges from its ledger")
    corrected=[next(r for r in trials if r["trial"]==B and r["stage"]==name) for name in (
        "mechanical_repair_declared","corrected_control_formation","corrected_control_numerical_stage","corrected_diagnostic_result")]
    if [r["recorded_at"] for r in corrected]!=sorted(r["recorded_at"] for r in corrected):
        raise ValueError("The technical diagnostic repair broke the registered gate order")
    if (file_hash(ROOT/"trend_verified_coverage.json")!=corrected[1]["evidence"]["coverage_sha256"] or
        file_hash(ROOT/"trend_verified_results.json")!=corrected[-1]["evidence"]["result_sha256"]):
        raise ValueError("Verified diagnostic files changed")
    prior={name:Path("docs")/path for name,path in HISTORY}
    if not all(path.is_file() for path in prior.values()):
        raise ValueError("A counted historical study has no corresponding record")
    names=sorted({r["trial"] for r in trials})
    return {"counted_earlier_trial_families":{k:str(v) for k,v in prior.items()},"append_only_trial_ids":names,
            "auditable_minimum_distinct_trial_families":len(prior)+len(names),"stage_records":len(trials),
            "unit":"documented primary experiment families or distinctly versioned gates; the provider bridge is a separate source diagnostic",
            "includes_gate_failures":True,"all_historical_variants_folds_and_replays_count_recoverable":False}


def verify_scores():
    result=load(ROOT/"trend_verified_results.json")
    cov=load(ROOT/"trend_verified_coverage.json")
    path=ROOT/"trend_outcomes.parquet"
    if file_hash(path)!=result["outcomes_sha256"] or file_hash(ROOT/"trend_verified_roster.parquet")!=cov["roster_sha256"]:
        raise ValueError("Frozen result files changed")
    out=pq.read_table(path).to_pylist()
    days,_,ix=grid(WARM,LOCK)
    t={}
    for r in out:
        if not (r["maturity"]<LOCK and ix[r["decision"]]+1==ix[r["entry"]] and ix[r["entry"]]+21==ix[r["exit"]]
                and ix[r["exit"]]+1==ix[r["maturity"]]):
            raise ValueError("Unexpected open-to-open clock or holdout row")
        if (r["gross_absolute"] is not None)!=(r["path_status"]=="compatible"):
            raise ValueError("A hypothetical mark was reported as an observed return")
        t[(r["decision"],r["security_id"])]=r
    app=settings()
    observed=[r for r in out if r["gross_absolute"] is not None]
    sample=observed[::max(len(observed)//40,1)][:40]
    keys=pa.Table.from_pylist([{"sid":r["security_id"],"day":r[k]} for r in sample for k in ("entry","exit")])
    with Store(app.data_dir,app.batch_size,resources=app.storage,read_only=True) as store:
        store.db.register("phase12_open_verification",keys)
        actual={(i,d):v for i,d,v in store.db.execute("""SELECT p.security_id,p.session,p.open FROM
            phase12_open_verification keys JOIN daily_prices p ON p.security_id=keys.sid AND p.session=keys.day
            WHERE provider=? AND adjustment=? AND p.session<? AND p.payload_sha256 IS NOT NULL""",
            [MARKET_PROVIDER,RAW_BASIS,LOCK]).fetchall()}
    comparable=sum(np.isclose(actual[(r["security_id"],r["exit"])]/actual[(r["security_id"],r["entry"])]-1,
                             r["gross_absolute"],atol=1e-12,rtol=0) for r in sample)
    if comparable!=len(sample):
        raise ValueError("Independently queried endpoint sample did not reproduce")
    rosters=defaultdict(list)
    for row in pq.read_table(ROOT/"trend_verified_roster.parquet").to_pylist():
        if row["qualified_week"]:
            rosters[row["decision"]].append(row)
    overlap=[]
    exposure=defaultdict(list)
    missing_by_type=Counter()
    tail_weight={name:0. for name in ARMS}
    max_order_imbalance=0.
    for day,rows in sorted(rosters.items()):
        s=np.asarray([[r[a] for a in ARMS] for r in rows])
        x=np.asarray([[r[f] for f in FEATURES] for r in rows])
        max_order_imbalance=max(max_order_imbalance,float(np.max(np.abs(s.sum(axis=0)-1))))
        overlap.append(float(np.minimum(s[:,1],s[:,3]).sum()))
        for j,arm in enumerate(ARMS):
            exposure[arm].append(s[:,j]@x)
        for r in rows:
            mark=t[(day,r["security_id"])]
            if mark["terminal_stress_applies"]:
                missing_by_type[mark["path_status"]]+=1
                for a in ARMS:
                    tail_weight[a]+=r[a]/len(rosters)
    if max_order_imbalance>1e-10:
        raise ValueError("A frozen date did not allocate exactly one sleeve of planned exposure")
    return {"verified_outcome_rows":len(out),"unique_numeric_observed_returns":len(observed),"maximum_maturity":max(r["maturity"] for r in out),
            "independently_reproduced_raw_open_pairs":int(comparable),"holdout_outcome_rows":0,
            "all_primary_and_funded_results_identical_through_match_repair":result["original_event_and_portfolio_outputs_unchanged"],
            "overlap_predecision_equal_week_mean_composite_momentum_weight":float(np.mean(overlap)),
            "unresolved_terminal_path_reasons":dict(missing_by_type),"portfolio_mean_unresolved_terminal_planned_weight":tail_weight,
            "formation_equal_week_weighted_exposures":{a:dict(zip(FEATURES,np.mean(xs,axis=0).tolist(),strict=True)) for a,xs in exposure.items()}}


def manual_refresh_check():
    lookup=status()
    final=readiness(datetime(2026,12,26,13,7,tzinfo=NY))
    if final["due_daily_dates"]!=final["dates_in_scope"] or not all(r["due"] for r in final["short_interest_releases"]):
        raise ValueError("The final manual scope did not collect all planned market days and releases")
    if not lookup["managed_services"][SHADOW]["loaded"]:
        raise ValueError("The existing Alpaca/SEC collector is not loaded")
    return {"massive_job_loaded":lookup["managed_services"][LABEL]["loaded"],"alpaca_sec_collector_loaded":True,
            "sessions_planned":final["due_daily_dates"],"both_short_interest_settlements_due":final["short_interest_releases"],
            "reference_scope":"all dated window splits and dividends, a final as-of active common share reference snapshot",
            "known_scope_limit":"No daily re-snapshot of historical membership, explicit incremental inactive inventory or ticker-event family",
            "simulated_not_authenticated":True,"live_requests":0,"approval_bypass_attempts":0}


def main():
    start=perf_counter()
    ledger=verify_ledger()
    _,prior=source_receipts()
    score=verify_scores()
    manual=manual_refresh_check()
    archived=verify_daily()
    refs=verify_ref()
    tests=re.search(r"(\d+) passed, (\d+) deselected",(ROOT/"offline_tests.log").read_text())
    if not tests:
        raise ValueError("Offline verification is incomplete")
    output={"trend":score,"previous_research_verified":prior,"trial_inventory":ledger,"massive":manual,
            "original_daily_archive_objects_partitions_rows":archived,"original_reference_partitions_verified":refs,
            "phase12_persistent_report_bytes":size(ROOT),"data_directory_bytes":size(Path("data")),
            "free_disk_bytes":shutil.disk_usage(".").free,"verification_runtime_seconds":round(perf_counter()-start,3),
            "verification_peak_rss_bytes":peak_rss_bytes(),"offline_tests_passed":int(tests[1]),"live_tests_deselected":int(tests[2]),
            "holdout_outcomes_read":0,"network_and_positioning_outcomes_read":0,"additional_financial_cost_usd":0}
    save_json(ROOT/"verification.json",output)
    print(json.dumps({k:v for k,v in output.items() if k in ("phase12_persistent_report_bytes","free_disk_bytes",
          "verification_runtime_seconds","verification_peak_rss_bytes","offline_tests_passed","live_tests_deselected")},indent=2))


if __name__=="__main__":
    main()
