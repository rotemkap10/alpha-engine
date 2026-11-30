"""Audit the sealed Phase 18 forecast inputs without fitting or rescoring a model."""
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
import gzip
import json
import math
import re

import numpy as np
import pyarrow as pa

from alpha_engine.data.storage import Store
from alpha_engine.features.analogue_event_coverage import periodic_receipts
from alpha_engine.features.analogue_library import sha
from alpha_engine.features.business_forecast import contiguous, first_reports, originals, origin_features, same_quarter
from alpha_engine.features.business_evaluation import check_clock
from phase25_releases import StatementDocument, normalize, reconcile_release, statement_candidates
from verify_phase18 import filed_values

LOCK = datetime(2023, 1, 1, tzinfo=UTC)


def load(path):
    return json.loads(Path(path).read_bytes())


def percentile(values):
    return dict(zip(('min', 'p01', 'median', 'p99', 'max'), np.quantile(values, [0, .01, .5, .99, 1]).tolist(), strict=True))


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-12)


def raw_original_checks(data, admitted, versions, report, limit):
    """Preserve both inline and displayed-evidence results, including disagreements."""
    receipts = periodic_receipts(data)
    earlier = report['source_originals']['sample']
    unresolved = [row['accession'] for row in earlier if row['status'] != 'exact_original_inline_match']
    jobs = {}
    targets = {r['target_input_id']: r for r in admitted['revenue']}
    source_rows = {name: {x['observation_id']: x for x in versions if x['metric'] == name}
                   for name in ('revenue', 'operating_income')}
    for accession in [*unresolved, *(x['accession'] for x in earlier)]:
        for r in admitted['revenue']:
            if r['target_accession'] == accession:
                f = source_rows['revenue'].get(r['target_input_id'])
                if f:
                    jobs[f['version_id']] = (f, 'original_phase18_receipt_sample')
                    break
    for f in sorted((source_rows['revenue'][i] for i in targets if i in source_rows['revenue']),
                    key=lambda x: abs(targets[x['observation_id']]['value']), reverse=True):
        if (f['cik'], f['accession']) in receipts:
            jobs.setdefault(f['version_id'], (f, 'extreme_growth_targets_with_retained_original'))
        if len(jobs) >= limit * 2 // 3:
            break
    extreme = sorted(admitted['margin'], key=lambda r: abs(r['value']), reverse=True)
    for r in extreme:
        f = source_rows['operating_income'].get(r['target_operating_input_id'])
        if f and (f['cik'], f['accession']) in receipts:
            jobs.setdefault(f['version_id'], (f, 'extreme_margin_targets_with_retained_original'))
        if len(jobs) >= limit:
            break
    matched = []
    last_key = None
    body = None
    for f, reason in jobs.values():
        key = f['cik'], f['accession']
        proof = receipts.get(key)
        if not proof:
            continue
        if key != last_key:
            with gzip.open(proof['path'], 'rb') if proof['path'].suffix == '.gz' else proof['path'].open('rb') as stream:
                raw = stream.read(12 * 1024**2 + 1)
            body = None if len(raw) > 12 * 1024**2 else raw.decode('utf8', errors='replace')
            if body is not None and sha256(raw).hexdigest() != proof['sha256']:
                raise ValueError('Retained financial source digest disagrees')
            last_key = key
        if body is None:
            continue
        values = filed_values(body, f['concept'], str(f['period_start']), str(f['period_end']))
        visible = statement_candidates(StatementDocument(body), f['period_end']).get(f['metric'])
        printed, issue = reconcile_release(visible, f)
        inline = ('exact' if values == {f['value']} else 'includes_value_but_conflicts' if f['value'] in values
                  else 'different_value' if values else 'no_matching_inline_context')
        matched.append({
            'cik': f['cik'], 'accession': f['accession'], 'sample_basis': reason, 'metric': f['metric'],
            'concept': f['concept'], 'unit': f['unit'], 'raw_observation_id': f['observation_id'],
            'raw_usd': f['value'], 'exact_matching_inline_context': inline, 'inline_usd': sorted(values),
            'displayed_line': printed or (visible or [])[:3],
            'displayed_result': 'reconciled' if printed else issue,
            'period_start': f['period_start'], 'period_end': f['period_end'],
            'url': proof['source_url'], 'source_sha256': proof['sha256'],
        })
    return matched


def resolve_display_scope(data):
    """Check the previously unresolved rows and the apparent NRG scale disagreement."""
    refs = periodic_receipts(data)
    cases = (
        (1335258, '0001335258-20-000150', 'revenue $ 74,084', 'consolidated statements of operations',
         '74084000', 'Primary consolidated quarterly line in USD thousands; $74.1M is rounded discussion.'),
        (1036044, '0001564590-20-053882', 'net revenue $ 24,859', 'statements of comprehensive income',
         '24859000', 'Primary consolidated quarterly line in USD thousands; retained HTML is not inline XBRL.'),
        (1013871, '0001013871-21-000022', 'total revenue from contracts with customers $ 2,597',
         'disaggregated revenues', '6490000000',
         'Matching concept is the total $6,490M. The $3,599M line is Direct Energy contribution only.'),
    )
    rows=[]
    for cik, accession, needle, heading, total, finding in cases:
        proof=refs[cik,accession]
        with gzip.open(proof['path'],'rb') as stream:
            source=stream.read(12*1024**2+1)
        if sha256(source).hexdigest()!=proof['sha256']:
            raise ValueError('Primary financial display changed')
        page=StatementDocument(source.decode('utf8', errors='replace'))
        matched=[(head, normalize(line)) for table,head in zip(page.tables,page.table_context,strict=True)
                 for line in table if needle in normalize(line).lower() and
                 heading in re.sub(r'\bs\s+tatements\b','statements',head.lower())]
        if len(matched)!=1 or accession=='0001013871-21-000022' and not matched[0][1].endswith('$ 6,490'):
            raise ValueError(f'Consolidated display locator did not reproduce: {accession}')
        header,row=matched[0]
        rows.append({'accession':accession,'issuer_cik':cik,'expected_consolidated_concept_usd':total,
                     'row_locator':row,'heading_context':header[-350:],'finding':finding,
                     'source_sha256':proof['sha256'],'source_url':proof['source_url']})
    return rows


def audit_financial(app, policy):
    data = app.data_dir
    folder = data / 'reports/phase18'
    inventory = load(folder / 'audit.json')
    prior = load(folder / 'results.json')
    validation = load(folder / 'verification.json')
    if sha(folder / 'admitted.json') != inventory['dataset_sha256'] or sha(folder/'audit.json') != prior['audit_sha256']:
        raise ValueError('Sealed Phase 18 sample changed')
    admitted = load(folder/'admitted.json')
    old_settings = load('config/phase18_fundamental_v1.json')
    with Store(data, app.batch_size, resources=app.storage, read_only=True) as db:
        versions = originals(db, LOCK)
        all_keys = {k for sample in admitted.values() for row in sample for k in row['inputs']}
        db.db.register('p25h_previous', pa.table({'version_id': sorted(all_keys)}))
        revisions = db.query("""SELECT n.metric,count(DISTINCT n.version_id) AS originals,
                count(DISTINCT v.version_id) AS later_versions,
                count(DISTINCT v.version_id) FILTER (WHERE v.vintage='amendment') AS amendments
            FROM p25h_previous p JOIN sec_normalized_v1 n USING(version_id)
            JOIN sec_normalized_v1 v
              ON v.cik=n.cik AND v.metric=n.metric AND v.period_start=n.period_start AND v.period_end=n.period_end
              AND v.unit=n.unit AND v.input_concepts=n.input_concepts
            WHERE v.acceptance_proxy_at>n.acceptance_proxy_at AND v.acceptance_proxy_at<? AND v.value<>n.value
              AND v.vintage IN ('later_comparative','amendment')
            GROUP BY n.metric ORDER BY n.metric
        """, [LOCK])
        bad_calendar = db.query("""SELECT DISTINCT n.version_id
            FROM p25h_previous p JOIN sec_normalized_v1 n USING(version_id)
            CROSS JOIN UNNEST(n.calendar_dependency_accessions) AS refs(accession)
            LEFT JOIN filings f ON f.cik=n.cik AND f.provider='sec' AND f.accession=refs.accession
            WHERE f.acceptance_at IS NULL OR f.acceptance_at>n.acceptance_proxy_at OR f.acceptance_at>=?
        """, [LOCK])
    by_cik = defaultdict(list)
    for v in versions:
        by_cik[v['cik']].append(v)
    by_cik = {cik: first_reports(rows) for cik, rows in by_cik.items()}
    by_id = {v['version_id']: v for v in versions}
    revenue_targets = {v['observation_id']: v for v in versions if v['metric']=='revenue'}
    diffs = Counter()
    usage = Counter()
    for metric, samples in admitted.items():
        for row in samples:
            check_clock(row, LOCK)
            source_time = datetime.fromisoformat(row['issued_at'])
            t = row['origin_slot']
            facts = by_cik[row['cik']]
            formation, _ = origin_features(facts, t, source_time, old_settings)
            target = facts.get(('revenue', t+1))
            if not formation or not target:
                diffs[f'{metric}_unreconstructed'] += 1
                continue
            old = formation['prior']
            needed = set(row['inputs'])
            latest = max(by_id[name]['available_at'] for name in needed)
            if (not all(by_id[name]['unit']=='USD' and by_id[name]['available_at']<source_time for name in needed)
                    or set(a['version_id'] for a in formation['used'])!=needed
                    or latest!=datetime.fromisoformat(row['latest_predictor_proxy'])):
                diffs[f'{metric}_prior_lineage'] += 1
            if not np.allclose(np.asarray(formation['features'], dtype=float), np.asarray(row['features'], dtype=float),
                               rtol=1e-12, atol=1e-12, equal_nan=True):
                diffs[f'{metric}_transformed_features'] += 1
            if (target['observation_id']!=row['target_input_id'] or target['accession']!=row['target_accession']
                    or str(target['period_end'])!=row['target_period_end'] or not same_quarter(target, old)
                    or not contiguous(target, formation['origin']) or not close(float(old['value']), row['denominator'])
                    or (metric=='revenue' and not close(float(target['value']), row['actual_usd']))):
                diffs[f'{metric}_period_or_sales_value'] += 1
            operating = facts.get(('operating_income', t+1))
            if metric == 'margin' and (not operating or operating['observation_id']!=row['target_operating_input_id']
                    or any(operating[k]!=target[k] for k in ('accession','period_start','period_end','unit'))):
                diffs['margin_operating_target_source'] += 1
                continue
            numeric = float(operating['value']/target['value']) if metric=='margin' else float(target['value']/old['value'])-1
            if not close(numeric,row['value']):
                diffs[f'{metric}_target_arithmetic'] += 1
            if row['cik'] in (889348, 1750, 1361538):
                usage[f"{row['cik']}:{metric}"] += 1
    source = raw_original_checks(data, admitted, versions, validation, policy['max_original_line_checks'])
    rev = admitted['revenue']
    ops = admitted['margin']
    floors = policy['near_denominator_usd_thresholds']
    return {
        'record_units': {'phase1d_all_dated_issuer_metric_quarter_cells': 770570,
                         'phase18_preboundary_distinct_issuer_quarters': inventory['panel']['issuer_quarters'],
                         'phase18_original_revenue_lines': inventory['matched_original_rows']['revenue'],
                         'phase18_original_operating_income_lines': inventory['matched_original_rows']['operating_income'],
                         'runnable_revenue_forecast_examples': len(rev), 'runnable_margin_forecast_examples': len(ops),
                         'paired_validation_revenue': len(load(folder/'paired_revenue.json')),
                         'paired_validation_margin': len(load(folder/'paired_margin.json'))},
        'original_exclusive_origin_reasons': {k:v for k,v in inventory['exclusions'].items() if k!='negative_or_zero_margin_targets_included'},
        'uses_exact_original_forecasts_and_targets': not diffs,
        'sample_schema_or_arithmetic_mismatches': dict(diffs), 'input_original_versions_rechecked': len(all_keys),
        'bad_calendar_dependency_versions': len(bad_calendar),
        'frozen_denom_stats_usd': percentile([r['denominator'] for r in rev]),
        'near_floor_revenue_denominators': {str(x):sum(r['denominator']<=x for r in rev) for x in floors},
        'near_floor_operating_margin_denominators': {str(x):sum(revenue_targets[r['target_input_id']]['value']<=x for r in ops) for x in floors},
        'revenue_yoy': percentile([r['value'] for r in rev]),
        'margin': percentile([r['value'] for r in ops]),
        'revenue_growth_abs_ge_100pct': sum(abs(r['value'])>=1 for r in rev),
        'sales_at_least_10x_or_at_most_tenth': sum(r['value']>=9 or r['value']<=-.9 for r in rev),
        'operating_margin_abs_ge_100pct': sum(abs(r['value'])>=1 for r in ops),
        'largest_absolute_frozen_revenue_growth_examples': [
            {k:r[k] for k in ('cik','target_period_end','target_accession','denominator','actual_usd','value')}
            for r in sorted(rev,key=lambda r:abs(r['value']),reverse=True)[:10]],
        'later_changes_to_used_originals_same_period_concept_and_unit': revisions,
        'known_rpo_correction_issuer_representation': dict(usage),
        'known_rpo_correction_fact_is_used': any(v['concept']=='RevenueRemainingPerformanceObligation' for v in versions),
        'bounded_original_source_checks': source, 'inline_display_counts': dict(Counter(
            f"{x['exact_matching_inline_context']}:{x['displayed_result']}" for x in source)),
        'targeted_primary_display_scope_reconciliation':resolve_display_scope(data),
        'new_models_fit': 0, 'new_stock_targets_read': 0,
    }
