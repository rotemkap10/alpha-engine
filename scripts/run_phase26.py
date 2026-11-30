"""Run the sealed, local-only Phase 26 path-risk study."""
from argparse import ArgumentParser
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import fcntl
import json
import os
import shutil

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'POLARS_MAX_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.disclosures.daily_operations import enforce_collected_only
from alpha_engine.disclosures.prospective_hybrid import load_policy as verify_prospective_pins
from alpha_engine.features.analogue_library import connect, guard, sha
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.probabilistic_risk import ARMS, FULL_FEATURES, design, evaluate, predict
from alpha_engine.features.research_universe import LOCK
from phase26_data import (add_trailing_features, feasibility, fold_masks, formation, membership_files,
                          path_metadata, read_breaches, sources)

POLICY = Path('config/phase26_probabilistic_risk_v1.json')
CALENDAR_AMENDMENT = Path('config/phase26_probabilistic_risk_calendar_v2.json')
CODE = ('scripts/run_phase26.py', 'scripts/phase26_data.py', 'src/alpha_engine/features/probabilistic_risk.py')
PREDECESSORS = (
    'phase7b/registration.json', 'phase7b/verification.json', 'phase7c/verification.json',
    'phase11/trial_ledger.jsonl', 'phase11b/coverage.json', 'phase16a/formation.json', 'phase16b/scores-seal.json',
    'phase19/gate.json', 'phase23/phase23-source-corrections-v1/corrections-and-recount.json',
    'phase24b/verification.json', 'phase24c/verification.json', 'phase24d/verification.json',
    'phase25-hierarchical/verification.json',
    'massive_developer/acceptance.json', 'massive_developer/requalification.json',
    'phase5d/recovered_bookends.json', 'phase4f/action_receipts.json', 'phase5a/benchmark_actions.json',
    'phase5d/scale_actions.json',
)
ROSTER_FIELDS = ('id', 't', 'state', 'segment', 'ticker', 'cik', 'figi', 'entry', 'last_low', 'exit', 'maturity',
                 'status', 'path_marks', 'endpoint_compatible')


def load(path):
    return json.loads(path.read_bytes())


def register(app, root, archive_sources):
    policy = load(POLICY)
    amendment = load(CALENDAR_AMENDMENT)
    original = root.parent
    old_gate = load(original/'feasibility.json')
    if (sha(original/'registration.json') != amendment['original_registration_sha256']
            or sha(original/'feasibility.json') != amendment['original_feasibility_sha256']
            or old_gate['structural_gate_passed'] or old_gate['primary_outcome_values_read'] != 0
            or (original/'results.json').exists()):
        raise ValueError('The original schedule must still be a failed metadata-only trial')
    policy.update(version=amendment['version'], fold_starts=amendment['fold_starts'])
    if (policy['holdout_exclusive'] != LOCK.isoformat() or policy['horizon_sessions'] != 20
            or policy['breach_fraction'] != .10 or policy['exit_session_low_included']):
        raise ValueError('The fixed risk label or holdout changed')
    verify_prospective_pins(app.data_dir)
    reports = app.data_dir / 'reports'
    phase16 = load(reports/'phase16a/formation.json')
    identity, reference, raw, grouped = archive_sources
    predictor_file = reports/'phase16a/formation.parquet'
    if phase16['outcome_columns_read'] or sha(predictor_file) != phase16['feature_library_sha256']:
        raise ValueError('The reused formation-only library changed')
    first_year = date.fromisoformat(policy['first_formation_session']).year
    archive_files = [identity, reference/'splits.parquet', reference/'dividends.parquet',
                     *membership_files(reference, first_year),
                     *[p for p in raw+grouped if p.stem >= f'{first_year-1}-12']]
    frozen = {'definition': policy, 'policy_sha256': sha(POLICY), 'calendar_amendment_sha256': sha(CALENDAR_AMENDMENT),
              'program_sha256': {p: sha(p) for p in CODE},
              'formation_sha256': phase16['feature_library_sha256'],
              'archive_sha256': {str(p.relative_to(app.data_dir)): sha(p) for p in archive_files},
              'prior_evidence_sha256': {p: sha(reports/p) for p in PREDECESSORS}}
    dest = root/'registration.json'
    if dest.exists():
        if load(dest)['frozen'] != frozen:
            raise ValueError('Registration, local inputs or predecessor evidence changed')
    else:
        save_json(dest, {'registered_at': datetime.now(UTC).isoformat(), 'frozen': frozen,
                         'new_numeric_outcomes_read_before_registration': 0})
    return policy


def roster_table(rows):
    return pa.Table.from_pylist([{key: r[key] for key in ROSTER_FIELDS} for r in rows])


def write_parquet(table, path):
    partial = path.with_suffix('.pending')
    pq.write_table(table, partial, compression='zstd')
    partial.replace(path)


def score_study(rows, days, marks, policy):
    labels = np.array([marks[r['id']] for r in rows])
    matrix = design(rows)
    folds = list(fold_masks(rows, days, policy))
    fold_classes = [{'start': days[start], 'train_events': int(labels[train].sum()), 'train_rows': len(train),
                     'test_events': int(labels[test].sum()), 'test_rows': len(test)} for start, train, test in folds]
    out = {'label_class_counts': fold_classes, 'fit_parameters': [], 'complete_path_rows': len(rows),
           'total_breaches': int(labels.sum()), 'feature_finite_counts': dict(zip(FULL_FEATURES, np.isfinite(matrix).sum(axis=0).tolist(), strict=True))}
    minimum = policy['min_fold_per_class']
    if any(min(f['train_events'], f['train_rows'] - f['train_events'], f['test_events'],
               f['test_rows'] - f['test_events']) < minimum for f in fold_classes):
        return {**out, 'class_gate_passed': False}, None
    oos, outcome, predictions = [], [], []
    for fold, (start, train, test) in enumerate(folds, 1):
        forecast, parameters = predict(matrix[train], labels[train], matrix[test], policy)
        oos.extend({**rows[i], 'fold': fold} for i in test)
        outcome.extend(labels[test])
        predictions.append(forecast)
        out['fit_parameters'].append({'fold': fold, 'start': days[start], **parameters})
    pred = np.concatenate(predictions)
    y = np.array(outcome)
    if len({r['id'] for r in oos}) != len(oos):
        raise ValueError('Duplicate out-of-sample prediction')
    out.update(evaluate(y, pred, oos, policy))
    table = pa.table({**{k: [r[k] for r in oos] for k in (*ROSTER_FIELDS[:11], 'fold')},
                      'breach': y.astype(np.int8), **{k: p for k, p in zip(ARMS, pred.T, strict=True)}})
    return {**out, 'class_gate_passed': True, 'oos_breaches': int(y.sum()), 'oos_rows': len(y)}, table


def prospective_head(app):
    # Check the retained head receipt only. Prospective outcome records are out of scope.
    return load(app.data_dir/'event_intelligence/phase14/journal-head.json')


def execute(app, root, mode):
    started = perf_counter()
    inputs = sources(app)
    identity, reference, raw, grouped = inputs
    policy = register(app, root, inputs)
    before = prospective_head(app)
    if mode == 'register':
        return {'registered': True, 'data_outcomes_read': 0}
    with TemporaryDirectory(dir=root, prefix='phase26-scratch-') as temp, connect(app, Path(temp)/'spill') as db:
        rows, days = formation(db, app, policy, identity, reference)
        path_metadata(db, rows, days, raw, grouped, policy['horizon_sessions'])
        preflight = feasibility(rows, days, policy)
        manifest = roster_table(rows)
        roster_path = root/'roster.parquet'
        feasibility_path = root/'feasibility.json'
        if mode == 'feasibility':
            if feasibility_path.exists() or roster_path.exists():
                raise ValueError('The metadata result is already retained')
            write_parquet(manifest, roster_path)
            if sha(roster_path) != load(root.parent/'feasibility.json')['roster_sha256']:
                raise ValueError('The calendar amendment changed the formation roster')
            result = {**preflight, 'roster_sha256': sha(roster_path), 'sealed_at': datetime.now(UTC).isoformat(),
                      'registration_sha256': sha(root/'registration.json')}
            save_json(feasibility_path, {**result, 'elapsed_s': perf_counter()-started, 'peak_rss_bytes': peak_rss_bytes()})
            return result
        seal = load(feasibility_path)
        if (seal['registration_sha256'] != sha(root/'registration.json') or seal['roster_sha256'] != sha(roster_path)
                or not manifest.equals(pq.read_table(roster_path, use_threads=False)) or not seal['structural_gate_passed']):
            raise ValueError('Feasibility is unsealed, failed, or no longer matches its roster. Outcomes remain closed')
        if any(seal[k] != preflight[k] for k in ('structural_gate_passed', 'censor_reasons', 'oos_disjoint_windows')):
            raise ValueError('Structural feasibility changed. Outcomes remain closed')
        dest = root/'results.json'
        if mode == 'evaluate' and dest.exists():
            raise ValueError('The one scored experiment already exists. Use verify to reproduce it')
        complete = [r for r in rows if r['status'] == 'complete_path']
        add_trailing_features(db, complete, raw, grouped)
        marks = read_breaches(db, complete, raw, policy['horizon_sessions'], policy['breach_fraction'])
        scores, predictions = score_study(complete, days, marks, policy)
        after = prospective_head(app)
        result = {'scores': scores, 'features': FULL_FEATURES, 'readout': {
            'label_rows': len(marks), 'last_outcome_mark': max(r['last_low'] for r in complete),
            'last_maturity': max(r['maturity'] for r in complete), 'last_feature_close': max(r['state'] for r in complete),
            'outcome_window_daily_marks_counting_overlap': policy['horizon_sessions']*len(marks),
            'opened_primary_outcome_columns': ['unadjusted open at entry', 'unadjusted daily low during hold'],
            'other_study_outcome_tables_read': 0, 'holdout_rows_read': 0, 'network_requests': 0, 'dollars_spent': 0,
            'journal_head_before': before, 'journal_head_after': after}, 'feasibility_sha256': sha(feasibility_path)}
        pred_path = root/'out-of-sample.parquet'
        if mode == 'verify':
            existing = load(dest)
            if (json.loads(json.dumps(scores, default=str)) != existing['scores']
                    or existing['feasibility_sha256'] != sha(feasibility_path)
                    or (predictions is not None and (sha(pred_path) != existing['prediction_sha256']
                                      or not predictions.equals(pq.read_table(pred_path, use_threads=False))))):
                raise ValueError('Replay did not reproduce the retained scores and predictions')
            verification = {'reproduced': True, 'scores_sha256': sha(dest), 'prediction_sha256': existing['prediction_sha256'],
                            'same_prospective_head': before == after, 'checked_at': datetime.now(UTC).isoformat()}
            save_json(root/'verification.json', {**verification, **resources(root, temp, started)})
            return verification
        if predictions is not None:
            write_parquet(predictions, pred_path)
        result['prediction_sha256'] = sha(pred_path) if predictions is not None else None
        save_json(dest, {**result, **resources(root, temp, started)})
        return {'scored': scores['class_gate_passed'], 'oos_rows': scores.get('oos_rows', 0),
                'progression_threshold_met': scores.get('progression_threshold_met', False)}


def resources(root, scratch, started):
    return {'elapsed_s': perf_counter()-started, 'peak_rss_bytes': peak_rss_bytes(),
            'scratch_bytes_at_completion': sum(p.stat().st_size for p in Path(scratch).rglob('*') if p.is_file()),
            'retained_bytes_before_this_receipt': sum(p.stat().st_size for p in root.glob('*') if p.is_file()),
            'free_bytes': shutil.disk_usage(root).free}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'feasibility', 'evaluate', 'verify'))
    args = parser.parse_args()
    app = load_settings(Path('config/settings.yaml'))
    enforce_collected_only()
    root = app.data_dir/'reports/phase26/calendar-amendment-v2'
    guard(root)
    with (root/'workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(execute(app, root, args.mode), default=str))


if __name__ == '__main__':
    main()
