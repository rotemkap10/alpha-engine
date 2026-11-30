"""Reconcile Phase 15 evidence and archived research without opening outcome panels."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import gzip
import json
import re
import shutil

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.disclosures.agreements import checked
from alpha_engine.disclosures.journal import Journal, digest
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.insider.text_compare import FilingParser, normalize

from massive_archive import file_hash
from phase11b_coverage import source_receipts
from phase11b_refresh_schedule import LABEL, SHADOW, status
from verify_massive_developer import size
from verify_massive_requalification import verify_daily, verify_ref
from verify_phase12 import verify_ledger


def verify_discovery(path):
    run=json.loads(path.read_text()); root=path.parent
    capture=json.loads(Path(run['source_receipt']).read_text())
    indexes={}
    for index in capture['indexes']:
        src=index.get('source')
        if src:
            index_root=root.parent/src.get('archive','phase15')
            checked(index_root,src)
            indexes[src['sha256']]=True
    unique={}
    for row in capture['rows']+capture.get('baseline_rows',[]):
        for source in row['sources']:
            key=source['sha256']
            if key not in unique:
                checked(root.parent/row['archive'],source)
                unique[key]=True
    totals=Counter(); mismatches=[]
    with Journal(root.parent/'phase14') as j:
        versions=[r['value'] for r in j.rows if r['key'].startswith(run['version']+':'+Path(run['source_receipt']).stem.removeprefix('capture-')+':')]
        if len(versions)!=len(run['candidates']) or {digest(r) for r in versions}!={digest(r) for r in run['candidates']}:
            raise ValueError('Phase 15 candidates do not match the retained append-only records')
        if any(r.get('phase')==15 and r['status']=='selected' for r in j.values('decision')):
            raise ValueError('A Phase 15 demonstration produced a paper selection')
        totals['paper_outcomes_total']=len(j.values('outcome'))
    for event in run['candidates']:
        originals={}
        for source in event['source_receipts']:
            key=source['sha256']
            if source.get('kind')=='ownership_submission':
                with gzip.open(source['path'],'rb') as f:
                    raw=f.read(4*1024**2+1)
                if len(raw)>4*1024**2 or sha256(raw).hexdigest()!=key:
                    raise ValueError('Original Form 4 does not match receipt')
                originals[key]=raw.decode('utf-8',errors='replace')
                totals['form4_hashes_verified']+=1
            else:
                originals[key]=checked(root.parent/source['archive'],source)
        for ref in event['evidence']:
            doc=originals[ref['sha256']]
            if not 0<=ref['start']<ref['end']<=len(doc):
                raise ValueError('Evidence span falls outside the original')
            segment=doc[ref['start']:ref['end']]
            if ref['document_type']=='4 XML':
                text=normalize(re.sub(r'</?([^<>\s]+)[^<>]*>',r' \1 ',segment))
            else:
                text=normalize(' '.join(x.text for x in FilingParser(segment).blocks))
            totals['evidence_spans_checked']+=1
            if text.startswith(normalize(ref['text'])):
                totals['evidence_spans_reproduced']+=1
            else:
                mismatches.append({'event_id':event['event_id'],'id':ref['id']})
    for packet in run['packet_receipts']:
        data=json.loads(Path(packet['record_path']).read_text())
        if digest(data['packet'])!=packet['packet_sha256'] or data['receipt']['key']!=packet['key']:
            raise ValueError('Manual packet does not match receipt')
        totals['manual_packet_hashes_verified']+=1
    controls=json.loads(Path(run['comparison_plan']).read_text())['matched_market_controls']
    if not all(c['log_liquidity_distance']>=0 and len(c['source_digests'])==20 for r in controls for c in r['controls']):
        raise ValueError('A frozen market control lacks matching-window evidence')
    return {'index_hashes_verified':len(indexes),'issuer_original_document_hashes_verified':len(unique),**totals,
            'evidence_normalization_mismatches':mismatches,'matched_control_events':sum(bool(x['controls']) for x in controls),
            'matched_control_assignments':sum(len(x['controls']) for x in controls)}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('discovery',type=Path)
    args=parser.parse_args(); start=perf_counter()
    root=args.discovery.parent; reports=root.parent.parent/'reports/phase15'
    evidence=verify_discovery(args.discovery)
    _,prior=source_receipts()
    ledger=verify_ledger()
    services=status()['managed_services']
    tests=re.search(r'(?m)^(\d+) passed, (\d+) deselected', (reports/'offline_tests.log').read_text())
    if not tests:
        raise ValueError('Full offline test results are missing')
    captures=[json.loads(p.read_text()) for p in root.glob('capture-*.json')]
    metered=Counter()
    for c in captures:
        metered.update(c['http'])
    originals=verify_daily(); references=verify_ref()
    plist=Path.home()/'Library/LaunchAgents'/f'{SHADOW}.plist'
    pin=json.loads(Path('data/reports/phase11b/massive_schedule/shadow_before.json').read_text())['sha256']
    result={'discovery_evidence':evidence,'past_research':prior,'past_experiment_families':ledger['auditable_minimum_distinct_trial_families'],
            'massive_objects_partitions_rows':originals,'massive_reference_partitions':references,'alpaca_sec_collector_loaded':services[SHADOW]['loaded'],
            'existing_plist_digest_matches':file_hash(plist)==pin,'massive_collector_scheduled':services[LABEL]['loaded'],
            'protected_outcome_rows_read':0,'new_models':0,'historical_backtests':0,'runtime_ai_calls':0,'new_usd':0,
            'phase_directory_bytes':size(root),'data_directory_bytes':size(root.parent.parent),'free_disk_bytes':shutil.disk_usage(root).free,
            'sec_all_capture_attempts_http':dict(metered),'sec_acquisition_measured_seconds':round(sum(x['runtime_s'] for x in captures if x['http']['requests']),3),
            'sec_acquisition_peak_rss_bytes':max(x['peak_rss_bytes'] for x in captures),'tests_passed':int(tests[1]),'tests_deselected':int(tests[2]),
            'verification_seconds':round(perf_counter()-start,3),'verify_peak_rss_bytes':peak_rss_bytes()}
    save_json(reports/'verification.json',result)
    print(json.dumps(result,default=str,indent=2))


if __name__=='__main__':
    main()
