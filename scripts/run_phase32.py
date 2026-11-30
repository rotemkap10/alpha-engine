"""Run or inspect the approved continuous SEC discovery lane."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path
import fcntl
import json

from alpha_engine.config import load_settings
from alpha_engine.disclosures import continuous_discovery as discovery
from alpha_engine.disclosures import daily_operations as ops
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.insider.operations import publish
from shadow_launchd import installed

SETTINGS=Path('config/settings.yaml')
EVIDENCE=Path('config/phase18_company_evidence.json')


def run(app, activation, now):
    if not activation or now<activation or not discovery.window(now):
        return {'status':'waiting_for_authorized_edgar_window'}
    root=app.data_dir/'reports/phase32'
    integrated=app.data_dir/'reports/phase18'
    if reason:=ops.retained_shadow_stop(app.data_dir,now):
        row={'status':'retained_shadow_provider_stop','finished_at':discovery.iso(now),'errors':{reason:1}}
        publish(root/'latest.txt',discovery.render(row,[],[],market_status=discovery.market_clock(now)))
        save_json(root/'latest.json',row)
        return row
    if not ops.ensure_disk(app.data_dir):
        row={'status':'disk_reserve','finished_at':discovery.iso(now)}
        publish(root/'latest.txt',discovery.render(row,[],[],market_status=discovery.market_clock(now)))
        save_json(root/'latest.json',row)
        return row
    with (integrated/'integrated.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return {'status':'integrated_workflow_busy'}
        return discovery.scan(app,activation,now,company_config=ops.load(EVIDENCE))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('scan','status'))
    args=parser.parse_args()
    app=load_settings(SETTINGS)
    if args.mode=='status':
        report=app.data_dir/'reports/phase32/latest.json'
        result=ops.load(report) if report.exists() else {'status':'no_discovery_scan_yet'}
    else:
        _,_,_,activation=installed()
        result=run(app,activation,datetime.now(UTC))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
