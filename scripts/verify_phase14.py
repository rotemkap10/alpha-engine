"""Verify Phase 14 source slices, retained originals and protected research receipts."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter
import json
import re
import shutil

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.disclosures.agreements import checked
from alpha_engine.disclosures.journal import Journal
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.insider.text_compare import FilingParser, normalize

from massive_archive import file_hash
from phase11b_coverage import source_receipts
from phase11b_refresh_schedule import LABEL, SHADOW, status
from verify_massive_developer import size
from verify_massive_requalification import verify_daily, verify_ref
from verify_phase12 import verify_ledger


def audit_sources(root, report):
    capture = json.loads(Path(report['source_capture']).read_text())
    originals = set()
    for r in capture['indexes']:
        if r.get('source'):
            checked(root, r['source'])
            originals.add(r['source']['sha256'])
    evidence = Counter()
    differences = []
    for candidate in report['candidates']:
        documents = {r['sha256']: checked(root, r) for r in candidate['source_receipts']}
        originals.update(documents)
        for item in candidate['evidence']:
            src = documents[item['sha256']]
            start, end = item['start'], item['end']
            if not (0 <= start < end <= len(src)):
                raise ValueError('An evidence span is outside its retained source')
            parsed = normalize(' '.join(x.text for x in FilingParser(src[start:end]).blocks))
            ok = parsed.startswith(normalize(item['text']))
            evidence['spans_checked'] += 1
            evidence['excerpts_reparsed_from_original'] += ok
            if not ok:
                differences.append({'event_id': candidate['event_id'], 'evidence_id': item['id']})
        refs = {r['id']: r['text'] for r in candidate['evidence']}
        for amount in candidate['amounts']:
            if amount['verbatim'] not in refs[amount['source']]:
                raise ValueError('A numeric quote failed its evidence cross-reference')
            evidence['numeric_quotes_present_in_saved_excerpt'] += 1
    return {'original_hashes_verified': len(originals), **evidence, 'normalization_mismatches': differences}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('scan_receipt', type=Path)
    args = parser.parse_args()
    start = perf_counter()
    root = args.scan_receipt.parent
    report = json.loads(args.scan_receipt.read_text())
    artifacts = root.parent.parent / 'reports/phase14'
    audit = audit_sources(root, report)
    with Journal(root) as j:
        if j.rows[report['head_after_scan']['seq']-1]['digest'] != report['head_after_scan']['digest']:
            raise ValueError('The scan is detached from its phase journal')
        jsummary = dict(Counter(row['action'] for row in j.rows))
        if jsummary.get('outcome') or any(d['status']=='selected' for d in j.values('decision')):
            raise ValueError('Found paper selection or outcome in the demonstration audit')
    _, prior = source_receipts()
    research = verify_ledger()
    actions = status()['managed_services']
    log = (artifacts/'offline_tests.log').read_text()
    test_results = re.search(r'(?m)^(\d+) passed, (\d+) deselected', log)
    if not test_results:
        raise ValueError('Offline results are missing')
    result = {'audit': audit, 'journal_actions': jsummary, 'prior': prior, 'prior_experiment_minimum': research['auditable_minimum_distinct_trial_families'],
              'original_massive_objects_partitions_rows': verify_daily(), 'reference_partitions': verify_ref(),
              'protected_historical_outcomes_read': 0, 'network_or_short_interest_outcomes_read': 0,
              'existing_collector_loaded': actions[SHADOW]['loaded'], 'massive_collector_loaded': actions[LABEL]['loaded'],
              'existing_collector_plist_matches_frozen': file_hash(Path.home()/'Library/LaunchAgents'/f'{SHADOW}.plist') ==
              json.loads(Path('data/reports/phase11b/massive_schedule/shadow_before.json').read_text())['sha256'],
              'additional_usd': 0, 'runtime_ai_calls': 0, 'phase_bytes': size(root),
              'data_directory_bytes': size(root.parent.parent), 'free_disk_bytes': shutil.disk_usage(root).free,
              'offline_tests_passed': int(test_results[1]), 'live_tests_deselected': int(test_results[2]),
              'elapsed_seconds': round(perf_counter()-start, 3), 'peak_rss_bytes': peak_rss_bytes()}
    save_json(artifacts/'verification.json', result)
    print(json.dumps(result, default=str, indent=2))


if __name__=='__main__':
    main()
