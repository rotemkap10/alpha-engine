"""Run the isolated ML diagnostic, freeze, source audit and paired Phase 7C evaluation."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import fcntl
import json
import os

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","POLARS_MAX_THREADS"):
    os.environ[name]="1"

import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features import (classification, cross_sectional, downside_evaluation, downside_inputs, linear_metrics,
    linear_models, ml_diagnostic_synthetic, ml_pipeline_audit, phase6a_evaluation, phase6a_inputs,
    phase6a_metrics, regimes, research_benchmark, research_universe, return_labels, study_stats)
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.pead_evidence import digest
from alpha_engine.features.research_universe import load

POLICY=Path("config/phase7c_cross_section_v1.json")
REGISTRY=Path("docs/PHASE_7C_EXPERIMENT_REGISTRY.md")


def frozen_dependencies():
    files=[Path(__file__),POLICY,REGISTRY,Path("config/phase6a_v1.json"),Path("config/phase7b_downside_v1.json")]
    files.extend(Path(x.__file__) for x in (
        classification,cross_sectional,downside_evaluation,downside_inputs,linear_metrics,linear_models,
        ml_diagnostic_synthetic,ml_pipeline_audit,phase6a_evaluation,phase6a_inputs,phase6a_metrics,
        regimes,research_benchmark,research_universe,return_labels,study_stats))
    return {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}


def sources(root):
    files=[f"{name}/validation_predictions.parquet" for name in ("phase6a","phase7a","phase7b")]
    files+=["phase6a/registration.json","phase6a/model_attempts.json","phase7a/model_attempts.json",
            "phase7b/registration.json","phase7b/results.json"]
    return {file:digest(root/file) for file in files}


def resources(started,output,stage):
    info={"runtime_seconds":round(perf_counter()-started,3),"peak_rss_bytes":peak_rss_bytes(),
          "financial_cost_usd":0,"provider_requests":0,"runtime_llm_calls":0}
    save_json(output/(stage+"_resources.json"),info)
    return info


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("synthetic","register","audit","diagnose","evaluate"))
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    started=perf_counter()
    settings=load_settings(Path("config/settings.yaml"))
    root=settings.data_dir/"reports"
    output=args.output or root/"phase7c"
    output.mkdir(parents=True,exist_ok=True)
    with (output/"study.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=="synthetic":
            result=ml_diagnostic_synthetic.run()
            save_json(output/"synthetic.json",result)
            print(json.dumps({"passed":result["passed"],"checks":result["checks"],
                              **resources(started,output,args.stage)},indent=2))
            return
        policy=load(POLICY)
        reg=output/"registration.json"
        receipt=load(reg) if reg.is_file() else None
        pins={"code_sha256":frozen_dependencies(),"archive_sha256":sources(root)}
        if args.stage!="register" and not receipt:
            raise ValueError("Phase 7C must be frozen before marks or predictions are opened")
        if receipt and any(pins[k]!=receipt[k] for k in pins):
            raise ValueError("Frozen code or prior archives changed")
        if args.stage in ("audit","evaluate"):
            synthetic=load(output/"synthetic.json")
            if not synthetic["passed"]:
                raise ValueError("Synthetic integrity gate failed")
        with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
            data=cross_sectional.prepare_study(settings,store,policy)
            manifest=json.loads(json.dumps(data["manifest"],default=str))
            if receipt and receipt["study"]!=manifest:
                raise ValueError("Phase 7C formation or outcome requests changed after freezing")
            if args.stage=="register":
                if not receipt:
                    save_json(reg,{**pins,"study":manifest,"frozen_at_utc":datetime.now(timezone.utc).isoformat()})
                compact={k:manifest[k] for k in ("rank_formation","core_formation","oos_formation","candidate_coverage")}
                compact["audit_keys"]=len(manifest["audit_sample"])
            else:
                archives=ml_pipeline_audit.prior_predictions(root)
                if args.stage=="audit":
                    report=ml_pipeline_audit.source_audit(settings,store,data,archives)
                    report["registration_sha256"]=digest(reg)
                    save_json(output/"source_audit.json",report)
                    compact={k:v for k,v in report.items() if k!="cases"}
                elif args.stage=="diagnose":
                    report=ml_pipeline_audit.diagnostics(settings,store,data,archives)
                    save_json(output/"diagnostics.json",report)
                    compact={"panels":list(report["archived_performance"]),"historical_fits_run":report["historical_fits_run"]}
                else:
                    audit=load(output/"source_audit.json")
                    if not audit["passed"] or audit["sample_size"]<policy["audit_minimum"] or audit["registration_sha256"]!=digest(reg):
                        raise ValueError("Independent source audit must pass on this exact registration")
                    report,records=cross_sectional.evaluate(store,data,policy,list(archives["phase6a"].values()))
                    dest=output/"validation_predictions.parquet"
                    temp=dest.with_suffix(".partial")
                    pq.write_table(pa.Table.from_pylist(records),temp,compression="zstd",row_group_size=4096)
                    os.replace(temp,dest)
                    report["prediction_file_sha256"]=digest(dest)
                    save_json(output/"evaluation.json",report)
                    compact={k:report[k] for k in ("disposition","decision","prices_observed","reproduced_original_keys",
                                                   "max_arm_a_absolute_difference","last_scored_maturity","numerical_holdout_marks_read")}
        print(json.dumps({**compact,**resources(started,output,args.stage)},indent=2,default=str))


if __name__=="__main__":
    main()
