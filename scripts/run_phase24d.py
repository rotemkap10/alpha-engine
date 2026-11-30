"""Register and execute the bounded Phase 24D exploratory trial."""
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
from phase24_formation import LOCK, load

POLICY = Path('config/phase24d_exploratory_directional_v1.json')
PHASE24C_POLICY = Path('config/phase24c_event_reaction_v1.json')


def register(app, root):
    policy = load(POLICY)
    prior = app.data_dir / 'reports/phase24c'
    receipt = load(prior / 'feasibility.json')
    predecessor = load(prior / 'registration.json')['frozen']
    failures = [name for name, passed in receipt['readiness']['checks'].items() if not passed]
    if (policy['exclusive_outcome_boundary'] != str(LOCK)
            or failures != ['effective_calendar_units']
            or receipt['readiness']['passed_exploratory_metadata_gate']
            or receipt['numerical_subsequent_outcomes_accessed'] or receipt['locked_outcome_rows_accessed']
            or sha(prior / 'formation.parquet') != receipt['formation_sha256']
            or sha(PHASE24C_POLICY) != predecessor['protocol_sha256']):
        raise ValueError('Phase 24C frozen gate or priceability evidence changed')
    for name, digest in predecessor['frozen_prior_evidence_sha256'].items():
        if sha(app.data_dir / name) != digest:
            raise ValueError(f'Pinned predecessor artifact changed: {name}')
    original = load(app.data_dir / 'reports/phase24/registration.json')['frozen']
    for name, digest in original['input_sha256'].items():
        if sha(app.data_dir / name) != digest:
            raise ValueError(f'Original source pin changed: {name}')
    definition = {
        'protocol_sha256': sha(POLICY), 'definition': policy, 'prior_gate_failed_checks': failures,
        'prior_effective_calendar_units': receipt['readiness']['effective_information_for_planning'],
        'numerical_subsequent_outcomes_read_at_registration': 0, 'holdout_rows_read_at_registration': 0,
        'phase24c_artifact_sha256': {p: sha(prior / p) for p in
                                    ('registration.json', 'formation.parquet', 'feasibility.json', 'verification.json')},
        'original_source_pins_verified': len(original['input_sha256']),
        'historical_predecessor_artifacts_verified': len(predecessor['frozen_prior_evidence_sha256']),
    }
    path = root / 'registration.json'
    if path.exists():
        if load(path)['frozen'] != definition:
            raise ValueError('Phase 24D registration or sealed predecessor changed')
    else:
        save_json(path, {'registered_at': datetime.now(UTC), 'frozen': definition})
    return policy


def evaluate(app, root, policy):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import xgboost

    from alpha_engine.features.filing_directional_diagnostics import summarize_directional
    from alpha_engine.features.filing_directional_learning import ARMS, allocations, fit_directional, predictor_matrix
    from phase11b_coverage import source_receipts
    from phase24d_market import signed_initial_reactions, subsequent_outcomes, verify_formation

    began = perf_counter()
    if xgboost.__version__ != policy['models']['xgboost_version']:
        raise ValueError('The registered local XGBoost version is required before numerical outcome access')
    if (root / 'results.json').exists():
        raise ValueError('The registered evaluation is complete. Use its sealed outputs')
    _, earlier = source_receipts()
    phase20 = load_policy(app.data_dir)
    with Journal(app.data_dir / 'event_intelligence/phase14') as journal:
        journal_tip = {'entries': len(journal.rows), 'head_sha256': journal.rows[-1]['digest']}

    with TemporaryDirectory(dir=root, prefix='scratch-') as temp, connect(app, Path(temp)) as db:
        rows, raw, folds, integrity = verify_formation(app, db, policy, PHASE24C_POLICY)
        reaction, reaction_keys = signed_initial_reactions(app, db, rows)
        matrix, names, ratios, capped, floored = predictor_matrix(raw, rows, reaction, policy)
        integrity.update({
            'registration_sha256': sha(root / 'registration.json'), 'checked_at': datetime.now(UTC),
            'initial_marks_reconciled_to_phase24b_absolute': len(reaction), 'initial_close_keys': reaction_keys,
            'numerical_subsequent_outcomes_before_this_receipt': 0, 'historical_holdout_rows_read': 0,
            'phase20_pins_verified': len(phase20['prior_pins']),
            'prior_research_digests_verified': earlier['prior_research_digests_verified'],
            'journal_head': journal_tip,
        })
        save_json(root / 'integrity-before-targets.json', integrity)
        outcome, provenance, keys = subsequent_outcomes(app, db, rows, integrity)
        scratch_bytes = sum(p.stat().st_blocks * 512 for p in Path(temp).rglob('*') if p.is_file())
        db.close()
    formed = perf_counter()
    modeled = fit_directional(rows, folds, outcome[:, 0] - outcome[:, 1], matrix, names, policy)
    minimum = load(PHASE24C_POLICY)['minimum_events_per_entry_date']
    weights, planned = allocations(rows, modeled, minimum, policy['economic']['fraction'])
    fitted = perf_counter()
    report, common, complete = summarize_directional(rows, outcome, modeled, (ratios, capped, floored),
                                                      weights, planned, minimum, policy)
    if (len(common) != integrity['frozen_primary_validation_count']
            or report['primary_rank']['entry_dates'] != integrity['frozen_rank_date_count']):
        raise ValueError('Actual scoring support does not match the frozen metadata-only roster')
    scored = set(common)
    columns = ('event_id', 'cik', 'accession', 'figi', 'ticker', 'payload_sha256', 'source_url', 'acceptance_at',
               'decision_session', 'information_at', 'entry_at', 'exit_at', 'hold_maturity_at', 'entry_quarter',
               'path_status', 'ordinary_ex_date', 'expected_magnitude_log')
    output = [{
        **{k: rows[i][k] for k in columns}, 'signed_log_reaction': float(reaction[i]),
        'normalized_reaction': float(ratios[i]), 'ratio_capped': bool(capped[i]), 'denominator_floored': bool(floored[i]),
        'issuer_open_to_open': float(outcome[i, 0]) if np.isfinite(outcome[i, 0]) else None,
        'iwm_open_to_open': float(outcome[i, 1]) if np.isfinite(outcome[i, 1]) else None,
        'open_source_entry_sha256': provenance[i][0], 'open_source_exit_sha256': provenance[i][1],
        'primary_rank_row': i in scored, 'complete_economic_panel': rows[i]['entry_index'] in complete,
        'planned_weights': dict(zip(('A', *ARMS), weights[i].tolist(), strict=True)),
        'validation_scores': {k: float(values[i]) for k, values in modeled['scores'].items()},
    } for i in modeled['validation']]
    outcome_path = root / 'out-of-sample.parquet'
    with TemporaryDirectory(dir=root, prefix='output-') as temp:
        staged = Path(temp) / outcome_path.name
        pq.write_table(pa.Table.from_pylist(output), staged, compression='zstd')
        staged.replace(outcome_path)
    free = shutil.disk_usage(root).free
    if free < policy['bounded_computation']['min_free_gib'] * 2**30:
        raise RuntimeError('The reserved disk-space minimum would be violated')
    result = {
        'trial': policy['version'], 'registered_contract_sha256': sha(root / 'registration.json'),
        'outcome_blind_integrity_sha256': sha(root / 'integrity-before-targets.json'),
        'phase24c_gate_passed': False, 'independent_validation': False, 'production_or_shadow_enabled': False,
        'holdout_labels_read': 0, 'last_mature_label': integrity['last_hold_maturity'],
        'usable_formation_labels': int(np.isfinite(outcome).all(axis=1).sum()), 'validation_slots': len(output),
        'numerical_endpoint_open_keys': keys, 'numerical_subsequent_label_rows': integrity['ready_paths'],
        'compatible_validation_labels': sum(x['issuer_open_to_open'] is not None for x in output),
        'folds': modeled['folds'], 'model_fits': {'B_ridge': len(folds), 'C_ridge': len(folds), 'D_xgboost': len(folds),
                                                 'ridge_ablations': len(policy['ablations']) * len(folds)},
        'evaluation': report, 'immutable_predictions_sha256': sha(outcome_path),
        'resources': {'runtime_seconds': perf_counter() - began, 'source_reproduction_and_target_seconds': formed - began,
                      'fit_and_permutation_prediction_seconds': fitted - formed,
                      'peak_process_rss_bytes': peak_rss_bytes(), 'scratch_at_end_bytes': scratch_bytes,
                      'prediction_file_bytes': outcome_path.stat().st_size, 'free_disk_bytes': free,
                      'provider_requests': 0, 'runtime_llm_calls': 0, 'additional_cost_usd': 0},
    }
    save_json(root / 'results.json', result)
    return {'label_rows': result['usable_formation_labels'], 'primary_rows': len(common),
            'report': str(root / 'results.json')}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('register', 'evaluate'))
    args = parser.parse_args()
    enforce_collected_only()
    app = load_settings(Path('config/settings.yaml'))
    root = app.data_dir / 'reports/phase24d'
    guard(root)
    with (root / 'workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.operation == 'evaluate' and not (root / 'registration.json').is_file():
            raise ValueError('Register the separate trial before any evaluation')
        result = register(app, root)
        message = ({'trial': result['version'], 'registration': str(root / 'registration.json')}
                   if args.operation == 'register' else evaluate(app, root, result))
    print(json.dumps(message))


if __name__ == '__main__':
    main()
