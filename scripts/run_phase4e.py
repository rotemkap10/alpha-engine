"""Run local Phase 4E accounting, text quality checks, and evidence dossiers."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.insider.operations import publish


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("inflection","validate-text","hybrid"))
    args=parser.parse_args()
    settings=load_settings(Path("config/settings.yaml"))
    output=settings.data_dir/"reports/phase4e"
    started=perf_counter()
    if args.stage=="inflection":
        from alpha_engine.features.inflection import study
        result=study(settings,predictors_path=output/"inflection_predictors.parquet")
        name="inflection_readiness.json"
    elif args.stage=="validate-text":
        from alpha_engine.insider.filing_validation import audit
        result=audit(settings,output)
        name="text_validation.json"
    else:
        from alpha_engine.insider.hybrid_research import dossier,write_dossiers
        records=dossier(settings,["AAPL","MSFT","MATX"])
        result={"markdown":write_dossiers(output/"hybrid",records),"documents":len(records),
                "cost_usd":0,"llm_calls":0,"runtime_seconds":round(perf_counter()-started,4),
                "peak_rss_bytes":peak_rss_bytes()}
        name="hybrid_run.json"
    serialized=json.dumps(result,indent=2,default=str)+"\n"
    publish(output/name,serialized)
    print(serialized,end="")


if __name__=="__main__":
    main()
