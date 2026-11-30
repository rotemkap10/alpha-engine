"""Publish and pull immutable operation batches using local or already-staged paths."""
from argparse import ArgumentParser
from datetime import date
from pathlib import Path
import json

from alpha_engine.insider.operation_sync import publication_root, pull


def main():
    parser=ArgumentParser(description=__doc__)
    stages=parser.add_subparsers(dest="stage",required=True)
    publish=stages.add_parser("publish")
    publish.add_argument("--source",type=Path,required=True)
    publish.add_argument("--outbox",type=Path,required=True)
    publish.add_argument("--session",type=date.fromisoformat,required=True)
    publish.add_argument("files",nargs="+")
    receive=stages.add_parser("pull")
    receive.add_argument("--source",type=Path,required=True)
    receive.add_argument("--outbox",type=Path,required=True)
    receive.add_argument("--destination",type=Path,required=True)
    receive.add_argument("--original",action="append",default=[])
    receive.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    result=publication_root(args.source,args.outbox,args.session,args.files) if args.stage=="publish" else pull(
        args.source,args.outbox,args.destination,originals=args.original,dry_run=args.dry_run)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
