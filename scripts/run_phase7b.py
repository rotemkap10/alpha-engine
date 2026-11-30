"""Freeze and run the local 60-session terminal price loss experiment."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import fcntl
import json
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features import (
    classification, downside_evaluation, downside_inputs, phase6a_inputs, phase6a_metrics,
    research_benchmark, research_universe, return_labels, study_stats,
)
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.downside_evaluation import MARKET, MATCHED, investment, label_loss, predict_panel
from alpha_engine.features.downside_inputs import build_panel, selection_readiness
from alpha_engine.features.pead_evidence import digest
from alpha_engine.features.phase6a_inputs import prices
from alpha_engine.features.research_universe import LOCK, load

POLICY = Path("config/phase7b_downside_v1.json")
REGISTRY = Path("docs/PHASE_7B_EXPERIMENT_REGISTRY.md")


def package_hashes():
    files = [POLICY, REGISTRY, Path(__file__)]
    files += [Path(source.__file__) for source in (
        classification, downside_evaluation, downside_inputs, phase6a_inputs, phase6a_metrics,
        research_benchmark, research_universe, return_labels, study_stats,
    )]
    return {str(path.resolve().relative_to(Path.cwd())): digest(path) for path in files}


def lower_intervals(effect, minimum=0):
    return all(r["interval_95"] and r["interval_95"][0]>minimum
               for r in (effect["primary"],effect["longer_block"]))


def gate_decision(broad, invested, policy):
    decision={"status":"insufficient_evidence","prediction":{},"selection":{},"simple_reference":{}}
    if broad["status"]!="evaluated":
        return decision
    simple=("volatility","downside_volatility","drawdown")
    models=broad["models"]
    vol=models["volatility"]
    decision["simple_reference"]={
        "ap_above_prevalence":vol["average_precision"]-vol["prevalence"]>=policy["simple_min_ap_lift"],
        "material_quintile_spread":vol["top_bottom_severe_spread"]["primary"]["effect"]>=policy["simple_min_tail_spread"],
        "positive_quintile_lower_bounds":lower_intervals(vol["top_bottom_severe_spread"]),
        "positive_quintile_spread_in_folds":sum(x>0 for x in vol["spread_by_fold"].values())>=policy["minimum_positive_folds"],
    }
    if "market_logistic" in models:
        pairs=broad["paired"]
        decision["prediction"]={
            "material_ap_increment":models["market_logistic"]["average_precision"]-max(models[k]["average_precision"] for k in simple)>=policy["material_ap_increment"],
            "positive_brier_bounds_against_all_simple_ranks":all(lower_intervals(pairs["market_logistic_minus_"+k]["brier_gain"]) for k in simple),
            "positive_brier_gain_in_folds":sum(x>0 for x in pairs["market_logistic_minus_volatility"]["brier_gain_by_fold"].values())>=policy["minimum_positive_folds"],
            "enough_disjoint_holds":broad["readiness"]["disjoint_holds"]>=policy["minimum_confirmatory_disjoint"],
        }
    if invested["status"]=="evaluated":
        pair=invested["paired"]["learned_filter_minus_volatility_filter"]
        reduction=pair["severe_reduction"]
        decision["selection"]={
            "material_severe_reduction":reduction["primary"]["effect"]>=policy["material_severe_reduction"],
            "positive_severe_reduction_bounds":lower_intervals(reduction),
            "lower_severe_frequency_in_folds":sum(x>0 for x in pair["severe_reduction_by_fold"].values())>=policy["minimum_positive_folds"],
            "net_price_noninferior_point_estimate":pair["price_lift"]["primary"]["effect"]>=-policy["return_decrement_tolerance"],
            "enough_disjoint_holds":invested["disjoint_holds"]>=policy["minimum_confirmatory_disjoint"],
        }
    decision["advance_prediction"]=bool(decision["prediction"] and all(decision["prediction"].values()))
    decision["advance_selection"]=bool(decision["selection"] and all(decision["selection"].values()))
    decision["status"]=("A_learned_prediction_incremental" if decision["advance_prediction"] else
                        "B_simple_risk_reference" if all(decision["simple_reference"].values()) else
                        "C_neither_demonstrated")
    return decision


def save_predictions(output, rows, windows, probability, scores, fold_ids, weights, asset, iwm, y):
    records=[]
    use=np.flatnonzero(np.logical_or.reduce([ids>0 for ids in fold_ids.values()]))
    for i in use:
        r,w=rows[i],windows[i]
        record={"security_id":r["security_id"],"cik":r["cik"],"decision":w.decision,"entry":w.entry,
                "exit":w.exit,"maturity":w.maturity,"absolute_price":float(asset[i]) if np.isfinite(y[i]) else None,
                "iwm_price":float(iwm[i]) if np.isfinite(y[i]) else None,"severe":int(y[i]) if np.isfinite(y[i]) else None}
        for panel,ids in fold_ids.items():
            record[panel+"_fold"]=int(ids[i]) if ids[i] else None
            for name,arr in probability[panel].items():
                for kind, series in (("prob",arr),("rank",scores[panel][name])):
                    record[f"{panel}_{name}_{kind}"]=float(series[i]) if ids[i] else None
        record.update({f"weight_{name}":float(w[i]) for name,w in weights.items()})
        records.append(record)
    if not records:
        return None
    target=output/"validation_predictions.parquet"
    temporary=target.with_suffix(".partial")
    pq.write_table(pa.Table.from_pylist(records),temporary,compression="zstd",row_group_size=4096)
    os.replace(temporary,target)
    return {"file":target.name,"rows":len(records),"bytes":target.stat().st_size,"sha256":digest(target)}


def evaluate(store, data, policy, output):
    manifest,_,rows,windows,arrays,momenta,dates,folds,calendar,panels,indices,requests=data
    if not manifest["readiness"]["broad"]["passed"]:
        return {"status":"predictor_readiness_failed","holdout_marks_read":False,"numerical_outcomes_accessed":False}
    asset,iwm=np.full(len(rows),np.nan),np.full(len(rows),np.nan)
    for i,marked in zip(indices,prices(store,[rows[i] for i in indices],requests),strict=True):
        if marked is not None and np.isfinite(marked["asset"]) and np.isfinite(marked["IWM"]):
            asset[i],iwm[i]=marked["asset"],marked["IWM"]
    observed=np.isfinite(asset)
    last=max((w.maturity for i,w in enumerate(windows) if observed[i]),default=None)
    if last is not None and last>=LOCK:
        raise ValueError("Resolved outcome escaped lock")
    y=label_loss(asset,policy["cutoff_wealth"])
    reports,probability,scores,ids={},{},{},{}
    for key,arms in (("broad",MARKET),("fundamental_matched",MATCHED)):
        reports[key],probability[key],scores[key],ids[key]=predict_panel(
            rows,windows,arrays,dates,calendar,folds,panels[key],arms,asset,iwm,y,policy)
    support=selection_readiness(rows,windows,dates,folds,policy,panels["selection"],observed)
    invested,weights={"status":"selection_readiness_failed"},{}
    if support["passed"] and "market_logistic" in probability["broad"]:
        invested,weights=investment(rows,windows,dates,calendar,arrays,momenta,panels["selection"],ids["broad"],
                                    probability["broad"]["market_logistic"],asset,iwm,y,policy)
    elif support["passed"]:
        invested["status"]="learned_filter_unavailable"
    invested["readiness"]=support
    result={"status":reports["broad"]["status"],"holdout_marks_read":False,"numerical_outcomes_accessed":True,
            "priced":int(observed.sum()),"registered_requests":len(requests),
            "registered_requests_without_marks":len(requests)-int(observed.sum()),"last_scored_maturity":last,
            "prediction":reports,"investment":invested,"decision":gate_decision(reports["broad"],invested,policy)}
    result["predictions"]=save_predictions(output,rows,windows,probability,scores,ids,weights,asset,iwm,y)
    return result


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("register","evaluate"))
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    started=perf_counter()
    settings=load_settings(Path("config/settings.yaml"))
    policy=load(POLICY)
    output=args.output or settings.data_dir/"reports/phase7b"
    output.mkdir(parents=True,exist_ok=True)
    with (output/"study.lock").open("a") as file:
        fcntl.flock(file,fcntl.LOCK_EX | fcntl.LOCK_NB)
        registration=output/"registration.json"
        approved=load(registration) if registration.is_file() else None
        frozen=package_hashes()
        if args.stage=="evaluate" and approved is None:
            raise ValueError("Register cohorts and code before accessing outcomes")
        if approved and approved["frozen_files_sha256"]!=frozen:
            raise ValueError("Frozen Phase 7B files changed")
        with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
            data=build_panel(settings,store,policy)
            candidate=json.loads(json.dumps({"frozen_files_sha256":frozen,"study":data[0]},default=str))
            if approved and candidate!={k:approved[k] for k in candidate}:
                raise ValueError("Frozen Phase 7B inputs or requests changed")
            if args.stage=="register":
                if approved is None:
                    save_json(registration,{**candidate,"frozen_at_utc":datetime.now(timezone.utc).isoformat()})
                save_json(output/"feature_audit.json",data[1])
                result={"panels":data[0]["panels"],"readiness":{k:v["passed"] for k,v in data[0]["readiness"].items()}}
            else:
                report=evaluate(store,data,policy,output)
                save_json(output/"results.json",report)
                result={key:report.get(key) for key in ("status","priced","last_scored_maturity","decision","predictions")}
        resources={"runtime_seconds":round(perf_counter()-started,3),"peak_rss_bytes":peak_rss_bytes(),
                   "cost_usd":0,"provider_requests":0,"runtime_llm_calls":0}
        save_json(output/f"{args.stage}_resources.json",resources)
        print(json.dumps({**result,**resources},default=str,indent=2))


if __name__=="__main__":
    main()
