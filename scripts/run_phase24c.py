"""Register, form and evaluate one isolated filing-reaction rank trial."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import fcntl
import json
import os
import shutil

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'POLARS_MAX_THREADS'):
    os.environ[name] = '1'

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.disclosures.daily_operations import enforce_collected_only
from alpha_engine.features.analogue_library import connect, guard, sha
from alpha_engine.features.conditional_paths import save_json
from phase24_formation import LOCK, load

POLICY = Path('config/phase24c_event_reaction_v1.json')


def register(data, root):
    policy = load(POLICY)
    a = data / 'reports/phase24'
    b = data / 'reports/phase24b'
    prior = load(a / 'feasibility.json')
    exploratory = load(b / 'results.json')
    if (policy['exclusive_outcome_boundary'] != str(LOCK) or prior['decision'] != 'blocked'
            or prior['numerical_targets_read'] or prior['failed_checks'] != ['effective_coverage']
            or exploratory['independent_validation'] or exploratory['shadow_promotion']
            or exploratory['holdout_labels_read'] or sha(b / 'out-of-sample.parquet') != exploratory['output_sha256']):
        raise ValueError('Phase 24 or 24B predecessor decision or outcome firewall changed')
    originals = load(a / 'registration.json')['frozen']['input_sha256']
    for name, digest in originals.items():
        if sha(data / name) != digest:
            raise ValueError(f'Prior source pin changed: {name}')
    paths = [
        a / 'registration.json', a / 'feasibility.json', a / 'eligible-episodes.parquet',
        b / 'registration.json', b / 'results.json', b / 'verification.json', b / 'out-of-sample.parquet',
        b / 'supplemental-close-audit.json', data / 'reports/phase19/reconstructed-events.json',
        data / 'reports/phase19b/rpo-events.json',
        data / 'reports/phase23/phase23-source-corrections-v1/corrections-and-recount.json',
        data / 'reports/phase23/price-feasibility.json',
    ]
    definition = {
        'protocol_sha256': sha(POLICY), 'definition': policy,
        'frozen_prior_evidence_sha256': {str(p.relative_to(data)): sha(p) for p in paths},
        'novelty_review_sha256': {name: sha(name) for name in policy['prior_novelty_review']},
        'original_input_pins_verified': len(originals),
        'numerical_subsequent_targets_read_at_registration': 0, 'locked_outcome_rows_read': 0,
    }
    path = root / 'registration.json'
    if path.exists():
        if load(path)['frozen'] != definition:
            raise ValueError('Registered Phase 24C protocol or prior evidence changed')
    else:
        save_json(path, {'registered_at': datetime.now(UTC), 'frozen': definition})
    return policy


def feasibility(app, root, policy):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from phase24c_formation import form

    started = perf_counter()
    with TemporaryDirectory(dir=root, prefix='formation-') as work:
        scratch = Path(work)
        with connect(app, scratch) as db:
            rows, evidence = form(app, db, policy)
            scratch_bytes = sum(p.stat().st_blocks * 512 for p in scratch.rglob('*') if p.is_file())
        artifact = root / 'formation.parquet'
        staged = scratch / artifact.name
        pq.write_table(pa.Table.from_pylist(rows), staged, compression='zstd')
        content = sha(staged)
        if artifact.exists() and sha(artifact) != content:
            raise ValueError('The frozen Phase 24C formation roster changed')
        if not artifact.exists():
            staged.replace(artifact)
    evidence.update({
        'checked_before_label_queries_at': datetime.now(UTC), 'trial': policy['version'],
        'registration_sha256': sha(root / 'registration.json'), 'formation_sha256': content,
        'runtime_seconds': perf_counter() - started, 'peak_rss_bytes': peak_rss_bytes(),
        'scratch_at_query_end_bytes': scratch_bytes, 'formation_file_bytes': artifact.stat().st_size,
        'free_disk_bytes': shutil.disk_usage(root).free,
    })
    dest = root / 'feasibility.json'
    if not dest.exists():
        save_json(dest, evidence)
    else:
        stable = {k: v for k, v in evidence.items() if k not in {
            'checked_before_label_queries_at', 'runtime_seconds', 'peak_rss_bytes',
            'scratch_at_query_end_bytes', 'free_disk_bytes'}}
        previous = load(dest)
        if any(previous[k] != v for k, v in json.loads(json.dumps(stable, default=str)).items()):
            raise ValueError('The frozen Phase 24C feasibility evidence changed')
    return {'status': 'feasible' if evidence['readiness']['passed_exploratory_metadata_gate'] else 'blocked',
            'rows': evidence['readiness']['validation_events_on_common_rank_dates'], 'report': str(dest)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('register', 'feasibility'))
    args = parser.parse_args()
    enforce_collected_only()
    app = load_settings(Path('config/settings.yaml'))
    root = app.data_dir / 'reports/phase24c'
    guard(root)
    with (root / 'workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.operation != 'register' and not (root / 'registration.json').is_file():
            raise ValueError('Complete standalone registration first')
        result = register(app.data_dir, root)
        message = ({'trial': result['version'], 'registration': str(root / 'registration.json')}
                   if args.operation == 'register' else feasibility(app, root, result))
    print(json.dumps(message))


if __name__ == '__main__':
    main()
