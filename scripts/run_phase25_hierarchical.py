"""Register and audit one date-level insider Bayesian feasibility hypothesis."""
from argparse import ArgumentParser
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import fcntl
import json
import os

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'POLARS_MAX_THREADS'):
    os.environ[name] = '1'

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.disclosures.daily_operations import enforce_collected_only
from alpha_engine.features.analogue_library import connect, guard, sha
from alpha_engine.insider.rules import NY
from alpha_engine.features.conditional_paths import save_json

POLICY = Path('config/phase25_hierarchical_event_v1.json')
PINS = (
    'phase4b/waterfall.json', 'phase18/audit.json', 'phase18/admitted.json', 'phase18/results.json',
    'phase18/verification.json', 'phase19/gate.json', 'phase19/reconstructed-events.json', 'phase19/capture.json',
    'phase23/insider-inventory.json', 'phase23/phase23-source-corrections-v1/corrections-and-recount.json',
    'phase24d/results.json', 'phase24d/verification.json', 'phase25/audit.json', 'phase25/verification.json',
    'phase11/b_formation_pin.json', 'phase11b/coverage.json', 'phase11/trial_ledger.jsonl',
)


def load(path):
    return json.loads(path.read_bytes())


def register(root, reports):
    policy = load(POLICY)
    correction = load(reports / 'phase23/phase23-source-corrections-v1/corrections-and-recount.json')
    p24d = load(reports / 'phase24d/results.json')
    if (policy['development_public_dates'][1] != '2023-01-01' or correction['human_audit_passed']
            or correction['independent_attestation'] or correction['insider_verified_original_after'] != 43
            or any(correction[k]['numeric_gate_passed'] for k in (
                'first_order_business_gate', 'first_order_price_gate', 'rpo_hybrid_gate'))
            or p24d['phase24c_gate_passed'] or p24d['production_or_shadow_enabled']
            or not load(reports/'phase24d/verification.json')['branch_closed_after_one_scored_evaluation']
            or load(reports/'phase11b/coverage.json')['gate_passed']):
        raise ValueError('Prior failed gate, correction, attestation or final holdout differs')
    frozen = {'protocol_sha256': sha(POLICY), 'definition': policy,
              'predecessor_sha256': {p: sha(reports / p) for p in PINS},
              'new_forward_outcomes_read_at_registration': 0}
    dest = root / 'registration.json'
    if dest.exists():
        if load(dest)['frozen'] != frozen:
            raise ValueError('Revised Phase 25 protocol or predecessor evidence changed')
    else:
        save_json(dest, {'registered_at': datetime.now(UTC), 'frozen': frozen})
    return policy


def audit_event_design(app, root, policy):
    from phase25h_graph import measure_graph
    from phase25h_insiders import audit_ownership
    from phase25h_market import compress, control_metadata, design_shape, make_calendar, market_metadata, resolution

    started=perf_counter()
    flow, history, purchases, candidates, source = audit_ownership(app)
    prior = load(app.data_dir/'reports/phase23/insider-inventory.json')
    if source['phase23_eligible_purchase_proxy_lines_reproduced'] != prior['eligible_archive_proxy_lines']:
        raise ValueError('Phase 23 purchase inventory did not reconcile')
    if flow[-1]['remaining'] != source['phase23_purchase_rows_before_seen_or_amendment_screen']:
        raise ValueError('New transaction waterfall does not reconcile to the Phase 23 precursor')
    old_details=prior['proxy_episode_details']
    proxy=[{'event_id':r['episode_id'],'cik':r['cik'],
            'administrative_date':datetime.fromisoformat(r['proxy_at']).astimezone(NY).date()-timedelta(days=1)}
           for r in old_details if r['matched_identity_and_trailing_liquidity']]
    cal=make_calendar()
    upper,_=compress(proxy,cal,'administrative_date',policy)
    actual,removed=compress(candidates,cal,'publication_date',policy)
    admins,removed_admin=compress(candidates,cal,'administrative_date',policy)
    if actual:
        raise ValueError('New independently published records require full vintage-qualified owner history before any model')
    quality_started=perf_counter()
    with TemporaryDirectory(dir=root,prefix='scratch-') as work, connect(app,Path(work)) as db:
        usable=market_metadata(db,app,admins,history,cal,policy)
        controls=control_metadata(db,usable)
    verified_structure=design_shape([])
    ready_structure=design_shape(usable)
    upper_structure=design_shape(upper)
    graph=measure_graph(app)
    source.update({
        'phase23_five_session_proxy_episodes_preserved':len(old_details),
        'phase23_proxy_episode_issuers_preserved':len({r['cik'] for r in old_details}),
        'phase23_proxy_episode_years_preserved':prior['episodes_by_year'],
        'phase23_reported_behavior_at_first_clock':prior['behavior_at_first_clock'],
        'phase23_dated_identity_episodes':sum(r['dated_identity'] for r in old_details),
        'phase23_trailing_liquidity_episodes':len(proxy),
        'phase23_identity_but_failed_trailing_liquidity':sum(
            r['dated_identity'] and not r['matched_identity_and_trailing_liquidity'] for r in old_details),
    })
    spec=policy['design_resolution']
    report = {
        'study':policy['version'],'registration_sha256':sha(root/'registration.json'),
        'exclusive_archive_waterfall':flow,'archive_and_original_source_receipts':source,
        'verified_public_date_exclusions':removed,'administrative_schedule_exclusions':removed_admin,
        'verified_date_structure':verified_structure,'administrative_date_market_diagnostics':ready_structure,
        'administrative_candidates_after_episode_filters':len(admins),
        'administrative_feature_censors':dict(Counter(r['status'] for r in admins)),
        'administrative_structured_history_labels':dict(Counter(r['structured_history_diagnostic'] for r in admins)),
        'administrative_tradable_structured_history_labels':dict(Counter(r['structured_history_diagnostic'] for r in usable)),
        'administrative_original_roles_overlapping':{k:sum(r[k] for r in admins) for k in
                     ('senior_executive','officer','director','ten_percent_owner')},
        'administrative_feature_coverage':{
              'unsigned_numeric_purchase_value':len(admins),
              'verified_usd_amount':sum(r['verified_USD_purchase_value'] is not None for r in admins),
              'relative_holding_basis_on_any_line':sum(r['prior_reported_direct_holding_supported_on_any_line'] for r in admins),
              'unknown_plan_field_without_positive_original_text':sum(r['plan_status']=='unknown_checkbox_no_positive_text' for r in admins),
              'fully_available_trailing_market_covariates_after_compatibility':len(usable),
        },
        'unverified_phase23_candidate_ceiling_after_new_calendar_and_dedup':upper_structure,
        'matched_control_metadata':controls,
        'likelihood_and_skeptical_prior_design_scenarios':{
              k:resolution(v['effective_information_for_design'],spec) for k,v in (
                  ('verified',verified_structure),('administrative_compatible_only',ready_structure),
                  ('optimistic_unverified_archive_proxy_ceiling',upper_structure))},
        'graph':graph, 'historical_20_session_outcomes_read':0,'models_fit':0,'holdout_rows_read':0,
        'phase25_decision':'blocked_before_outcomes_no_verified_public_date_sample',
        'runtime_seconds':perf_counter()-started,'market_and_graph_seconds':perf_counter()-quality_started,
        'peak_rss_bytes':peak_rss_bytes(),'requests':0,'paid_calls':0,'cost_usd':0,
    }
    save_json(root/'insider-evidence.json',{'originals':candidates,'administrative_date_diagnostics':admins})
    report['insider_evidence_sha256']=sha(root/'insider-evidence.json')
    save_json(root/'feasibility.json',report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'financial', 'feasibility'))
    args = parser.parse_args()
    enforce_collected_only()
    app = load_settings(Path('config/settings.yaml'))
    reports = app.data_dir/'reports'
    root = reports/'phase25-hierarchical'
    guard(root)
    with (root/'workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage != 'register' and not (root/'registration.json').exists():
            raise ValueError('Register the audit before running it')
        result = register(root, reports)
        if args.stage == 'financial':
            from phase25_fundamental_quality import audit_financial
            started = perf_counter()
            report = audit_financial(app, result['financial_audit'])
            report.update(runtime_seconds=perf_counter()-started, peak_rss_bytes=peak_rss_bytes())
            save_json(root/'financial-audit.json', report)
        elif args.stage == 'feasibility':
            if not (root/'financial-audit.json').exists():
                raise ValueError('Complete the requested Phase 18 source audit first')
            audit_event_design(app,root,result)
    print(json.dumps({'study': result['version'], 'registration': str(root/'registration.json')}))


if __name__ == '__main__':
    main()
