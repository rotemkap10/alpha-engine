"""Local Phase 4D readiness, bounded data acquisition and SEC section comparisons."""
from argparse import ArgumentParser
from pathlib import Path
import json

from alpha_engine.config import load_settings
from alpha_engine.insider.operations import publish


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("historical","yahoo","text-source","text-compare","recover-sec"))
    parser.add_argument("--confirmed-yahoo-scripted-and-local",action="store_true")
    parser.add_argument("--durable-yahoo-raw-retention-confirmed",action="store_true")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    settings = load_settings(Path("config/settings.yaml"))
    root = settings.data_dir/"reports/phase4d"
    if args.stage=="historical":
        from alpha_engine.features.historical_eligibility import assess
        report = assess(settings)
        name = "historical_readiness.json"
    elif args.stage=="yahoo":
        from alpha_engine.features.yahoo_pilot import run
        if args.durable_yahoo_raw_retention_confirmed and not args.confirmed_yahoo_scripted_and_local:
            parser.error("Confirm authorization for both scripted access and private local storage")
        report = run(settings,confirmed=args.confirmed_yahoo_scripted_and_local,
                     durable_local=args.durable_yahoo_raw_retention_confirmed)
        name = "yahoo_pilot.json"
    elif args.stage=="recover-sec":
        from alpha_engine.insider.backpressure import recover_originals
        report = recover_originals(settings,settings.data_dir/"event_intelligence/insider.duckdb")
        name = "sec_recovery.json"
    elif args.stage=="text-source":
        from alpha_engine.insider.text_pilot import snapshot
        report = snapshot(settings,root)
        name = "text_sources.json"
    else:
        from alpha_engine.insider.text_pilot import run_comparisons
        report = run_comparisons(settings,root)
        name = "text_comparisons.json"
    serialized = json.dumps(report,default=str,indent=2)+"\n"
    publish(args.output or root/name,serialized)
    print(serialized,end="")


if __name__=="__main__":
    main()
