"""Local Phase 4B coverage, bounded SEC source review, and shadow operations."""
from argparse import ArgumentParser
from datetime import date, datetime
from pathlib import Path
import json

from alpha_engine.config import load_settings
from alpha_engine.insider import coverage, operations, shadow
from alpha_engine.insider.rules import NY


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("audit","source-review","daily","monitor","replay"))
    parser.add_argument("--max-documents",type=int,default=20)
    parser.add_argument("--start",type=date.fromisoformat)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    settings = load_settings(Path("config/settings.yaml"))
    ledger = settings.data_dir/"event_intelligence/insider.duckdb"
    output = settings.data_dir/"reports/phase4b"
    if args.stage=="audit":
        result = coverage.audit(settings,ledger,output)
        name = "waterfall.json"
    elif args.stage=="source-review":
        from alpha_engine.insider.coverage_source import review
        result = review(settings,output)
        name = "source_review.json"
    elif args.stage=="daily":
        result = shadow.live(settings,ledger,args.max_documents)
        operations.write_run(output/"daily",result)
        print(json.dumps(result,default=str,indent=2))
        return
    elif args.stage=="replay":
        if not args.run_id:
            parser.error("Supply an observed live run with --run-id")
        result = operations.replay(settings,ledger,args.run_id)
        name = "replay.json"
    else:
        if args.start is None:
            parser.error("Supply the first monitored session with --start YYYY-MM-DD")
        result = operations.monitoring(settings,ledger,args.start,now=datetime.now(NY))
        name = "reliability.json"
    content = json.dumps(result,default=str,indent=2)+"\n"
    operations.publish(output/name,content)
    print(content,end="")


if __name__=="__main__":
    main()
