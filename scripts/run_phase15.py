"""Run or audit the local SEC multi-catalyst discovery workflow."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

from alpha_engine.config import load_settings
from alpha_engine.disclosures.journal import Journal
from alpha_engine.disclosures.multi_audit import import_audit, prepare_audit
from alpha_engine.disclosures.multi_capture import acquire
from alpha_engine.disclosures.multi_workflow import run
from alpha_engine.disclosures.semantic import import_response, prepare
from alpha_engine.disclosures.workflow import followup, record_decision, settle


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--settings',type=Path,default=Path('config/settings.yaml'))
    subs=parser.add_subparsers(dest='command',required=True)
    daily=subs.add_parser('daily',help='use local originals first and run all four detectors')
    daily.add_argument('--days',type=int,default=1)
    daily.add_argument('--limit',type=int,default=44)
    daily.add_argument('--offline',action='store_true')
    daily.add_argument('--demonstration',action='store_true')
    daily.add_argument('--no-packets',action='store_true')
    replay=subs.add_parser('replay',help='run all four detectors without fetching data')
    replay.add_argument('capture_receipt',type=Path)
    replay.add_argument('--no-packets',action='store_true')
    audit=subs.add_parser('audit',help='prepare 24 blinded review cases')
    audit.add_argument('discovery_receipt',type=Path)
    audited=subs.add_parser('audit-import',help='reconcile manually adjudicated independent cases')
    audited.add_argument('review_file',type=Path)
    packet=subs.add_parser('pack',help='return the cached manual packet or reserve a new one within the existing budget')
    packet.add_argument('event_id')
    import_cmd=subs.add_parser('import',help='validate a manually supplied structured analysis')
    import_cmd.add_argument('packet_key')
    import_cmd.add_argument('response_file',type=Path)
    decide=subs.add_parser('decide',help='explicitly record a paper research approval or abstention')
    decide.add_argument('event_id')
    decide.add_argument('status',choices=('selected','rejected','abstained','unevaluable'))
    decide.add_argument('--reason',required=True)
    update=subs.add_parser('followup',help='append a source-linked issuer update')
    update.add_argument('event_id')
    update.add_argument('accession')
    update.add_argument('--note',required=True)
    subs.add_parser('settle',help='check mature explicitly approved paper observations only')
    subs.add_parser('verify',help='verify the shared journal chain')
    a=parser.parse_args(); settings=load_settings(a.settings)
    root=settings.data_dir/'event_intelligence/phase15'
    shared=root.parent/'phase14'
    if a.command in ('daily','replay'):
        if a.command=='daily':
            mode='demonstration' if a.demonstration or a.offline else 'prospective'
            if mode=='prospective' and a.days!=1:
                parser.error('Use a one-day window for prospective discovery or choose --demonstration')
            receipt=acquire(settings,root,days=a.days,limit=a.limit,mode=mode,network=not a.offline)
        else:
            receipt=a.capture_receipt
        path=run(settings,root,receipt,packets=not a.no_packets)
        result=json.loads(path.read_text())
        result={k:result[k] for k in ('mode','latest_sec_day','event_status_counts','by_family','packet_failures','daily_report')}
        result.update(discovery_receipt=path,capture_receipt=receipt)
    elif a.command=='audit':
        result=prepare_audit(root,a.discovery_receipt)
    elif a.command=='audit-import':
        result={'review':import_audit(root,a.review_file)}
    elif a.command=='pack':
        result=prepare(shared,a.event_id)
    elif a.command=='import':
        output=import_response(shared,a.packet_key,a.response_file)
        result={key:output[key] for key in ('event_id','response_sha256','usage','review_status')}
    elif a.command=='decide':
        result=record_decision(shared,a.event_id,a.status,a.reason)
    elif a.command=='followup':
        result=followup(settings,shared,a.event_id,a.note,a.accession)
    elif a.command=='settle':
        result=settle(settings,shared)
    else:
        with Journal(shared) as journal:
            result={'entries':len(journal.rows),'actions':Counter(r['action'] for r in journal.rows),
                    'digest':journal.rows[-1]['digest'] if journal.rows else None}
    print(json.dumps(result,default=str,indent=2))


if __name__=='__main__':
    main()
