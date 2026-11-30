"""Phase 4F sample, evidence acquisition, preflight and bounded price analysis."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import make_sample,capture_covers,capture_actions,certify,save_json
from alpha_engine.insider.hybrid_research import dossier,write_dossiers


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("sample","covers","actions","certify","study","hybrid","preflight"))
    args=p.parse_args()
    s=load_settings(Path("config/settings.yaml"))
    out=s.data_dir/"reports/phase4f"
    out.mkdir(parents=True,exist_ok=True)
    clock=perf_counter()
    if args.stage=="sample":
        report=make_sample(s,out)
    elif args.stage=="covers":
        report=capture_covers(s,out)
    elif args.stage=="actions":
        report=capture_actions(s,out)
    elif args.stage=="certify":
        report=certify(s,out)
    elif args.stage=="study":
        from alpha_engine.features.conditional_study import run
        report=run(s,out)
    elif args.stage=="hybrid":
        rows=dossier(s,["AAPL","MSFT","MATX"])
        report={"dossiers":write_dossiers(out/"hybrid",rows,include_business_checks=True),"runtime_llm_calls":0}
    else:
        import run_phase4c as shadow
        from datetime import date
        db=s.data_dir/"event_intelligence/insider.duckdb"
        report={"monitor":shadow.monitoring(s,db,date(2026,11,27)),"integrity":shadow.verify(s,db)}
    info={**report,"command_runtime_seconds":round(perf_counter()-clock,3),"command_peak_rss_bytes":peak_rss_bytes()}
    if args.stage in {"study","hybrid","preflight"}:
        save_json(out/(args.stage+"_execution.json"),{k:v for k,v in info.items() if k not in {"contrasts","monthly_coverage"}})
    print(json.dumps(info,indent=2,default=str))


if __name__=="__main__":
    main()
