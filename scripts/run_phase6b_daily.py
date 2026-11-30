"""Collect prior-session research inputs or freeze a live monthly decision."""
from argparse import ArgumentParser
from datetime import UTC, date, datetime
from pathlib import Path
import fcntl
import json
import os

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","POLARS_MAX_THREADS"):
    os.environ[key]="1"

from alpha_engine.config import load_settings
from alpha_engine.data.storage import Store
from alpha_engine.features.prospective_momentum import capture_day, freeze_decision, mature_outcomes, missing_sessions


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("daily","decision","recover","gaps"))
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--since",type=date.fromisoformat)
    parser.add_argument("--through",type=date.fromisoformat)
    parser.add_argument("--limit",type=int,choices=range(1,6),default=2)
    request=parser.parse_args()
    settings=load_settings(Path("config/settings.yaml"))
    root=settings.data_dir/"event_intelligence/prospective_momentum"
    root.mkdir(exist_ok=True,parents=True)
    with (root/"workflow.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if request.stage=="daily":
            with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
                result=capture_day(settings,store,root,verify=request.verify)
            result["matured_decisions"]=mature_outcomes(root)
        elif request.stage=="decision":
            result=freeze_decision(root)
        else:
            gaps = missing_sessions(root,datetime.now(UTC),since=request.since,through=request.through)
            result={"status":"gap_inventory","missing_sessions":gaps,"processed":[],"decisions_written":0}
            if request.stage=="recover" and gaps:
                with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
                    for day in gaps[-request.limit:]:
                        item=capture_day(settings,store,root,recover_day=day)
                        result["processed"].append({k:v for k,v in item.items() if k!="missing_security_ids"})
                        if not item["bar_collection_complete"]:
                            break
                result["status"]="recovery_pass_finished"
    print(json.dumps({k:v for k,v in result.items() if k!="missing_security_ids"},default=str,indent=2))


if __name__=="__main__":
    main()
