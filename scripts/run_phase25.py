"""Register and audit the local Phase 25 fundamental surprise research path."""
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
from alpha_engine.disclosures.journal import Journal
from alpha_engine.disclosures.prospective_hybrid import load_policy
from alpha_engine.features.analogue_library import connect, guard, sha
from alpha_engine.features.conditional_paths import save_json

POLICY = Path('config/phase25_fundamental_surprise_v1.json')
PINS = (
    'phase18/registration.json', 'phase18/results.json', 'phase18/verification.json',
    'phase3d_pead_v1/timing_evidence.jsonl', 'phase3d_pead_v1/sample_manifest.json',
    'phase3c_earnings_timing/report.json', 'phase19/capture.json', 'phase19/reconstruction.json',
    'phase23/phase23-source-corrections-v1/corrections-and-recount.json',
    'phase24b/results.json', 'phase24c/feasibility.json', 'phase24d/results.json', 'phase24d/verification.json',
)


def load(path):
    return json.loads(path.read_bytes())


def register(root, reports):
    policy = load(POLICY)
    past = load(reports / 'phase24d/results.json')
    if (policy['historical_outcome_boundary_exclusive'] != '2023-01-01' or past['phase24c_gate_passed']
            or past['production_or_shadow_enabled'] or past['holdout_labels_read']
            or not load(reports / 'phase24d/verification.json')['branch_closed_after_one_scored_evaluation']):
        raise ValueError('Prior gate, branch closure or historical outcome boundary changed')
    seals = {
        'configuration_sha256': sha(POLICY), 'definition': policy, 'earlier_artifact_sha256': {p: sha(reports / p) for p in PINS},
        'historical_return_targets_read_before_registration': 0, 'held_out_rows_read_before_registration': 0,
    }
    path = root / 'registration.json'
    if path.exists() and load(path)['frozen'] != seals:
        raise ValueError('Phase 25 protocol or pinned original reports changed')
    if not path.exists():
        save_json(path, {'registered_at': datetime.now(UTC), 'frozen': seals})
    return policy


def audit(app, root, p):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from phase11b_coverage import source_receipts
    from phase25_accounting import evaluate_accounting
    from phase25_market import market_feasibility
    from phase25_releases import match_candidates, metadata_census
    started = perf_counter()
    _, earlier = source_receipts()
    phase20 = load_policy(app.data_dir)
    with Journal(app.data_dir / 'event_intelligence/phase14') as journal:
        tip = {'entries': len(journal.rows), 'sha256': journal.rows[-1]['digest']}
    analytic, sources, filings, accounting = evaluate_accounting(app, p)
    counted = perf_counter()
    evidence, released, release = match_candidates(app, sources, filings, analytic, p)
    verified = perf_counter()
    with TemporaryDirectory(dir=root, prefix='scratch-') as work:
        scratch = Path(work)
        with connect(app, scratch) as db:
            paths, pricing = market_feasibility(db, app, released, p)
        stage = scratch / 'accounting-surprises.parquet'
        pq.write_table(pa.Table.from_pylist(analytic), stage, compression='zstd')
        result_path = root / stage.name
        if result_path.exists() and sha(result_path) != sha(stage):
            raise ValueError('Existing Phase 25 accounting evidence changed; preserve its vintage')
        if not result_path.exists():
            stage.replace(result_path)
    save_json(root / 'release-evidence.json', {'original_file_matches': evidence, 'scheduled_market_paths': paths})
    report = {
        'study': p['version'], 'registered_contract_sha256': sha(root / 'registration.json'),
        'accounting': accounting, 'sec_metadata_scope': metadata_census(filings, analytic),
        'original_release': release, 'prediction_feasibility': pricing,
        'outcome_rows_read': 0, 'historical_holdout_rows_read': 0, 'prediction_models_fit': 0,
        'phase20_pins_verified': len(phase20['prior_pins']),
        'prior_research_digests_verified': earlier['prior_research_digests_verified'],
        'journal_head_at_audit': tip, 'resources': {
            'runtime_seconds': perf_counter() - started, 'accounting_stage_seconds': counted - started,
            'archive_releases_stage_seconds': verified - counted, 'peak_rss_bytes': peak_rss_bytes(),
            'available_disk_bytes': shutil.disk_usage(root).free, 'accounting_artifact_bytes': result_path.stat().st_size,
            'provider_requests': 0, 'runtime_llm_calls': 0, 'financial_cost_usd': 0,
        },
        'artifact_sha256': {name: sha(root / name) for name in ('accounting-surprises.parquet', 'release-evidence.json')},
    }
    save_json(root / 'audit.json', report)
    return {'analytical_examples': len(analytic), 'matched_original_release_examples': len(released),
            'market_comparison': pricing['directional_comparison_status'], 'report': str(root / 'audit.json')}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'audit'))
    args = parser.parse_args()
    enforce_collected_only()
    app = load_settings(Path('config/settings.yaml'))
    reports = app.data_dir / 'reports'
    root = reports / 'phase25'
    guard(root)
    with (root / 'workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage != 'register' and not (root / 'registration.json').exists():
            raise ValueError('Complete standalone registration first')
        p = register(root, reports)
        message = ({'study': p['version'], 'report': str(root / 'registration.json')} if args.stage == 'register'
                   else audit(app, root, p))
    print(json.dumps(message))


if __name__ == '__main__':
    main()
