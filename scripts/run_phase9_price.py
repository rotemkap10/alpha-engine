"""Run the outcome-blind formation audit or the registered price evaluation."""
from argparse import ArgumentParser
from pathlib import Path
import fcntl
import json

from alpha_engine.config import load_settings
from alpha_engine.features import phase9_price


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("formation","evaluate"))
    stage = parser.parse_args().stage
    settings = load_settings(Path("config/settings.yaml"))
    reports = settings.data_dir/"reports/phase9"
    reports.mkdir(parents=True,exist_ok=True)
    with (reports/"reversal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(json.dumps(getattr(phase9_price,stage)(settings,reports),default=str,indent=2))


if __name__=="__main__":
    main()
