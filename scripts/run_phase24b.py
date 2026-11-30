"""Register or evaluate the isolated, pre-2023 filing-magnitude trial."""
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
from phase24_formation import LOCK, load, quarter

POLICY = Path('config/phase24b_exploratory_v1.json')
PREDECESSOR_POLICY = Path('config/phase24_filing_reaction_v1.json')
PREDECESSOR_FILES = ('registration.json', 'feasibility.json', 'eligible-episodes.parquet', 'verification.json')


def register(data, root):
    policy = load(POLICY)
    predecessor = data / 'reports/phase24'
    prior = load(predecessor / 'feasibility.json')
    frozen = load(predecessor / 'registration.json')['frozen']
    if (policy['exclusive_outcome_boundary'] != str(LOCK) or prior['decision'] != 'blocked'
            or prior['failed_checks'] != ['effective_coverage'] or prior['numerical_targets_read'] != 0
            or prior['models_fit'] != 0 or sha(PREDECESSOR_POLICY) != frozen['protocol_sha256']):
        raise ValueError('The frozen Phase 24 decision or historical boundary changed')
    for name, digest in frozen['input_sha256'].items():
        if sha(data / name) != digest:
            raise ValueError(f'Original pinned source changed: {name}')
    definition = {
        'policy_sha256': sha(POLICY),
        'definition': policy,
        'original_input_pins_verified': len(frozen['input_sha256']),
        'predecessor_sha256': {name: sha(predecessor / name) for name in PREDECESSOR_FILES},
        'phase24_failed_checks': prior['failed_checks'],
        'phase24_usable_event_count': policy['original_roster_events'],
        'forward_targets_read_at_registration': 0,
        'holdout_rows_read_at_registration': 0,
    }
    path = root / 'registration.json'
    if path.exists():
        if load(path)['frozen'] != definition:
            raise ValueError('The registered Phase 24B protocol or predecessor evidence changed')
    else:
        save_json(path, {'registered_at': datetime.now(UTC), 'frozen': definition})
    return policy


def evaluate(app, root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import scipy
    import xgboost

    from alpha_engine.features.filing_reaction_diagnostics import summarize
    from alpha_engine.features.filing_reaction_learning import MODEL_NAMES, chronological_folds, evaluate_models
    from phase11b_coverage import source_receipts
    from phase24b_data import development_targets, verify_and_prepare

    began = perf_counter()
    if not (root / 'registration.json').is_file():
        raise ValueError('Run register separately before accessing numerical targets')
    policy = register(app.data_dir, root)
    if xgboost.__version__ != policy['fit']['xgboost_version']:
        raise ValueError('The existing isolated XGBoost version differs from the frozen specification')
    _, predecessors = source_receipts()
    phase20 = load_policy(app.data_dir)
    with Journal(app.data_dir / 'event_intelligence/phase14') as journal:
        journal_tip = [len(journal.rows), journal.rows[-1]['digest'] if journal.rows else None]
    integrity_path = root / 'integrity-before-targets.json'
    close_audit_path = root / 'supplemental-close-audit.json'
    free_before = shutil.disk_usage(root).free
    with TemporaryDirectory(dir=root, prefix='scratch-') as temp, connect(app, Path(temp)) as db:
        rows, integrity = verify_and_prepare(app, db, policy, PREDECESSOR_POLICY)
        quarters = [quarter(r['decision_session']) for r in rows]
        folds = list(chronological_folds(rows, quarters, policy))
        integrity.update({
            'integrity_checked_at': datetime.now(UTC),
            'registration_sha256': sha(root / 'registration.json'),
            'validation_metadata_count': sum(len(fold[3]) for fold in folds),
            'phase20_pins_verified': len(phase20['prior_pins']),
            'prior_research_digests_verified': predecessors['prior_research_digests_verified'],
            'journal_entry_count': journal_tip[0], 'verified_journal_head_sha256': journal_tip[1],
            'numerical_targets_read_before_this_check': 0,
        })
        if not integrity_path.exists():
            save_json(integrity_path, integrity)
        elif load(integrity_path)['registration_sha256'] != integrity['registration_sha256']:
            raise ValueError('Earlier integrity receipt references a different registration')
        current_close_audit = json.loads(json.dumps(integrity['grouped_close_audit'], default=str))
        if close_audit_path.exists():
            if load(close_audit_path)['evidence'] != current_close_audit:
                raise ValueError('The retained close-discrepancy evidence changed since the verified replay')
        else:
            save_json(close_audit_path, {'checked_before_replay_queries_at': datetime.now(UTC), 'evidence': current_close_audit})
        target = development_targets(app, db, rows)
        temp_bytes = sum(p.stat().st_blocks * 512 for p in Path(temp).rglob('*') if p.is_file())
        db.close()
    formed = perf_counter()
    result = evaluate_models(rows, target, quarters, policy)
    fit_finished = perf_counter()
    diagnostics = summarize(rows, target, result, policy)
    scored = result['test']
    keys = ('event_id', 'cik', 'accession', 'figi', 'ticker', 'source_url', 'payload_sha256', 'acceptance_at',
            'decision_session', 'maturity_at', 'form', 'time_bucket')
    output_rows = [{
        **{k: rows[i][k] for k in keys}, 'quarter': quarters[i], 'magnitude_log': float(target[i]),
        'market_regime': result['regimes'][i], 'trailing_volatility_tercile': int(result['bins'][i]),
        'issuer_prior_count': int(result['history_counts'][i]), 'frozen_tail': bool(result['tail'][i]),
        **{name: dict(zip(('q10', 'q50', 'q90'), result['predictions'][i, j].tolist(), strict=True))
           for j, name in enumerate(MODEL_NAMES)},
    } for i in scored]
    output = root / 'out-of-sample.parquet'
    with TemporaryDirectory(dir=root, prefix='write-') as temp:
        staged = Path(temp) / output.name
        pq.write_table(pa.Table.from_pylist(output_rows), staged, compression='zstd')
        if not output.exists() or sha(output) != sha(staged):
            staged.replace(output)
    if shutil.disk_usage(root).free < policy['resource_budget']['minimum_free_gib'] * 2**30:
        raise RuntimeError('Free disk fell below the reserved minimum during evaluation')
    receipt = {
        'policy': policy['version'], 'registration_sha256': sha(root / 'registration.json'),
        'preregistered_before_first_target_query': True, 'source_integrity_sha256': sha(integrity_path),
        'supplemental_close_audit_sha256': sha(close_audit_path),
        'phase24_confirmatory_gate_passed': False, 'independent_validation': False, 'shadow_promotion': False,
        'usable_labels': len(target), 'missing_numerical_target_rows': 0, 'issuers': len({r['cik'] for r in rows}),
        'validation_rows': len(scored), 'validation_issuers': len({rows[i]['cik'] for i in scored}),
        'latest_target_maturity': integrity['last_label_maturity'], 'holdout_labels_read': 0,
        'verified_journal_at_replay': {'entries': journal_tip[0], 'head_sha256': journal_tip[1]},
        'issuer_history_minimum_maturity_lead_seconds': result['minimum_used_history_age_seconds'],
        'model_fits': {'ridge_main': len(folds), 'fixed_xgboost': len(folds), 'ridge_ablations': len(folds) * len(policy['ablations'])},
        'folds': result['folds'], 'diagnostics': diagnostics, 'output_sha256': sha(output),
        'libraries': {'scipy': scipy.__version__, 'xgboost': xgboost.__version__},
        'resources': {'runtime_seconds': perf_counter() - began, 'formation_and_targets_seconds': formed - began,
                      'model_fit_and_permutation_seconds': fit_finished - formed, 'peak_rss_bytes': peak_rss_bytes(),
                      'allocated_duckdb_scratch_bytes_at_end_of_query': temp_bytes,
                      'out_of_sample_parquet_bytes': output.stat().st_size,
                      'free_disk_bytes_before': free_before, 'free_disk_bytes_after': shutil.disk_usage(root).free,
                      'provider_requests': 0, 'runtime_llm_calls': 0, 'additional_cost_usd': 0},
    }
    save_json(root / 'results.json', receipt)
    return {'validation_rows': len(scored), 'result': str(root / 'results.json')}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('register', 'evaluate'))
    args = parser.parse_args()
    enforce_collected_only()
    app = load_settings(Path('config/settings.yaml'))
    root = app.data_dir / 'reports/phase24b'
    guard(root)
    with (root / 'workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.operation == 'register':
            result = register(app.data_dir, root)
            message = {'trial': result['version'], 'registration': str(root / 'registration.json')}
        else:
            message = evaluate(app, root)
    print(json.dumps(message))


if __name__ == '__main__':
    main()
