"""Freeze and run the Phase 6A local development experiments."""
from argparse import ArgumentParser
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import perf_counter
import fcntl
import json
import os

for counter in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","POLARS_MAX_THREADS"):
    os.environ[counter]="1"

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.phase6a_inputs import policy_for, prepare
from alpha_engine.features.research_universe import load


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","evaluate"))
    args=cli.parse_args()
    settings=load_settings(Path("config/settings.yaml"))
    root=settings.data_dir/"reports/phase6a"
    root.mkdir(parents=True,exist_ok=True)
    started=perf_counter()
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen=root/"registration.json"
        if args.stage=="evaluate" and not frozen.is_file():
            raise ValueError("Run the outcome-blind registration first")
        policy=policy_for(settings)
        with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
            payload=prepare(settings,store,policy)
            manifest=json.loads(json.dumps(payload["manifest"],default=str))
            if frozen.is_file() and load(frozen)!=manifest:
                raise ValueError("Outcome-blind registration inputs changed")
            if args.stage=="freeze":
                if not frozen.is_file():
                    save_json(frozen,manifest)
                save_json(root/"feature_audit.json",payload["audit"])
                result=manifest
            else:
                from alpha_engine.features.phase6a_evaluation import run
                result=run(store,payload,policy,root)
        usage={"runtime_seconds":round(perf_counter()-started,3),"peak_rss_bytes":peak_rss_bytes(),
               "user_cpu_seconds":round(getrusage(RUSAGE_SELF).ru_utime,3),"cost_usd":0}
        save_json(root/(args.stage+"_metrics.json"),usage)
        print(json.dumps({**result,**usage},indent=2,default=str))


if __name__=="__main__":
    main()
