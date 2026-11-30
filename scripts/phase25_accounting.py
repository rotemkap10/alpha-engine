"""Read accession-linked SEC originals and measure analytical metric coverage."""
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from statistics import median

import numpy as np
import pyarrow as pa

from alpha_engine.data.storage import Store
from alpha_engine.features.business_forecast import first_reports, originals
from alpha_engine.features.fundamental_surprise import RATIOS, calculate_issuer, growth_pair
from alpha_engine.features.regimes import ranks
from alpha_engine.insider.rules import NY
from phase11_data import dated_industry

START = date(2020, 1, 1)
LOCK = date(2023, 1, 1)
BOUNDARY = datetime(2023, 1, 1, tzinfo=UTC)


def input_facts(app, policy):
    with Store(app.data_dir, app.batch_size, resources=app.storage, read_only=True) as db:
        inventory = db.query("""SELECT metric,vintage,method,count(*) AS versions,
                  count(DISTINCT (cik,fiscal_year,fiscal_quarter)) AS issuer_quarters
            FROM sec_normalized_v1
            WHERE period_kind='quarter' AND acceptance_proxy_at<? AND period_end<?
              AND (verified_available_at IS NULL OR verified_available_at<?)
              AND metric IN ('revenue','operating_income','operating_cash_flow')
            GROUP BY ALL ORDER BY metric,vintage,method
        """, [BOUNDARY, LOCK, BOUNDARY])
        original = originals(db, BOUNDARY)
        anchor = [r for r in original if r['metric'] == 'revenue']
        keys = ['cik', 'accession', 'fiscal_year', 'fiscal_quarter', 'period_start', 'period_end',
                'available_at', 'document_url', 'filing_receipt_sha256', 'value']
        db.db.register('p25_revenue', pa.Table.from_pylist([{k: r[k] for k in keys} for r in anchor]))
        extras = db.query("""WITH lines AS (
          SELECT a.* EXCLUDE(value),f.concept,f.unit,f.payload_sha256 AS raw_payload_sha256,
                 f.observation_id AS version_id,f.observation_id,try_cast(f.value_raw AS DECIMAL(38,9)) AS value,
                 CASE WHEN f.concept='GrossProfit' THEN 'gross_profit' ELSE 'operating_cash_flow' END AS metric
          FROM p25_revenue a JOIN fundamental_facts f USING(cik,accession,period_start,period_end)
          WHERE f.provider='sec' AND f.taxonomy='us-gaap' AND f.unit='USD' AND f.payload_sha256 IS NOT NULL
            AND f.concept IN ('GrossProfit','NetCashProvidedByUsedInOperatingActivities')
            AND f.filed_date<? AND try_cast(f.value_raw AS DECIMAL(38,9)) IS NOT NULL
        )
        SELECT * FROM lines WHERE (cik,accession,concept,period_start,period_end) IN (
              SELECT (cik,accession,concept,period_start,period_end) FROM lines GROUP BY ALL
              HAVING count(DISTINCT value)=1)
        QUALIFY row_number() OVER (PARTITION BY cik,accession,concept,period_start,period_end ORDER BY version_id)=1
        ORDER BY cik,accession,metric""", [LOCK])
        db.db.register('p25_normalized', pa.table({'version_id': [r['version_id'] for r in original]}))
        unsafe = db.query("""SELECT DISTINCT n.version_id
            FROM p25_normalized p JOIN sec_normalized_v1 n USING(version_id)
            CROSS JOIN UNNEST(n.calendar_dependency_accessions) AS refs(accession)
            LEFT JOIN filings f ON f.cik=n.cik AND f.provider='sec' AND f.accession=refs.accession
            WHERE f.acceptance_at IS NULL OR f.acceptance_at>n.acceptance_proxy_at OR f.acceptance_at>=?
        """, [BOUNDARY])
        scope = db.query("""SELECT a.cik,a.accession,
             bool_or(f.concept IN ('PaymentsToAcquireBusinessesNetOfCashAcquired',
                 'BusinessAcquisitionCostOfAcquiredEntityPurchasePrice') AND
                 abs(try_cast(f.value_raw AS DOUBLE))>=0.10*a.value) AS material_acquisition_tag,
             bool_or(f.concept IN ('IncomeLossFromDiscontinuedOperationsNetOfTax',
                 'IncomeLossFromDiscontinuedOperationsNetOfTaxAttributableToReportingEntity')
                 AND try_cast(f.value_raw AS DOUBLE)<>0) AS discontinued_operations_tag
          FROM p25_revenue a JOIN fundamental_facts f USING(cik,accession,period_end)
          WHERE f.provider='sec' AND f.taxonomy='us-gaap' AND f.unit='USD' AND f.filed_date<?
            AND f.concept IN ('PaymentsToAcquireBusinessesNetOfCashAcquired',
                'BusinessAcquisitionCostOfAcquiredEntityPurchasePrice','IncomeLossFromDiscontinuedOperationsNetOfTax',
                'IncomeLossFromDiscontinuedOperationsNetOfTaxAttributableToReportingEntity')
          GROUP BY a.cik,a.accession ORDER BY a.cik,a.accession
        """, [LOCK])
        filings = db.query("""SELECT cik,accession,form,filed_date,period_end,acceptance_at,acceptance_raw,items,
                  payload_sha256,document_url,source_url
            FROM filings WHERE provider='sec' AND filed_date>=? AND filed_date<?
            AND (form IN ('10-K','10-Q','10-K/A','10-Q/A')
                OR (form IN ('8-K','8-K/A') AND regexp_matches(items,'(^|[^0-9])2[.]02([^0-9]|$)')))
            ORDER BY cik,filed_date,acceptance_at NULLS LAST,accession
        """, [START - timedelta(days=120), LOCK])
    if len(original) + len(extras) > policy['resources']['max_periodic_facts']:
        raise ValueError('Quarter-archive fact budget exceeded')
    reject = {r['version_id'] for r in unsafe}
    unsafe_anchors = {(r['cik'], r['accession']) for r in anchor if r['version_id'] in reject}
    all_facts = [r for r in original + extras if r['version_id'] not in reject and
                 (r['cik'], r['accession']) not in unsafe_anchors]
    all_facts.sort(key=lambda r: (r['cik'], r['fiscal_year'], r['fiscal_quarter'], r['metric'], r['available_at'], r['version_id']))
    scopes = {(r['cik'], r['accession']): (bool(r['material_acquisition_tag']), bool(r['discontinued_operations_tag'])) for r in scope}
    # The confirmed historical PLH consolidation is documented in the sealed Phase 23 correction; keep its revenue/quarter basis separate.
    return all_facts, scopes, filings, {
        'asof_normalized_inventory': inventory, 'calendar_dependencies_unavailable_at_original': len(reject),
        'admitted_original_facts_by_metric': dict(Counter(r['metric'] for r in all_facts)),
        'metric_units': 'Original accession, raw USD only',
        'operating_cash_flow_rule': 'Standalone same-period observation only. Annual and cumulative-only are not differenced.',
    }


def group_facts(rows):
    by = defaultdict(list)
    for r in rows:
        by[r['cik']].append(r)
    return {cik: first_reports(group) for cik, group in by.items()}


def add_sector_baseline(rows, history, p):
    first_classification_day = START - timedelta(days=1)
    days = [first_classification_day + timedelta(days=i) for i in range((LOCK - first_classification_day).days)]
    industries, seals = dated_industry(set(history), days)
    timeline = []
    for cik, observations in history.items():
        for metric, position in observations:
            if metric != 'revenue':
                continue
            pair = growth_pair(observations, position, p['revenue_floor_usd'])
            if pair:
                rate, originals_ = pair
                availability = max(r['available_at'] for r in originals_)
                if availability.date() >= START - timedelta(days=p['maximum_peer_age_days']):
                    timeline.append((availability, cik, position, rate))
    timeline.sort()
    latest = {}
    cursor = 0
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['cutoff']].append(row)
    for cutoff, targets in sorted(grouped.items()):
        while cursor < len(timeline) and timeline[cursor][0] < cutoff:
            end, cik, position, rate = timeline[cursor]
            if cik not in latest or position >= latest[cik][1]:
                latest[cik] = (end, position, rate)
            cursor += 1
        # SEC class dates are in New York time. Prior UTC midnight can still be that same local date.
        i = (cutoff.astimezone(NY).date() - first_classification_day).days
        peers = defaultdict(list)
        for cik, (clock, _, value) in latest.items():
            if cik in industries and industries[cik][i] and 0 <= (cutoff - clock).days < p['maximum_peer_age_days']:
                peers[int(industries[cik][i])].append((cik, value, clock))
        for target in targets:
            cik = target['cik']
            code = int(industries[cik][i]) if cik in industries else 0
            target['dated_sic2'] = code or None
            members = [(other, val, stamp) for other, val, stamp in peers[code] if other != cik]
            target['sector_peer_count'] = len(members)
            if len(members) >= p['minimum_sector_peers']:
                rate = median(r[1] for r in members)
                revenue = target['metrics']['revenue']
                revenue['baseline_surprise']['peer'] = revenue['observed_yoy_log'] - rate
                revenue['sector_peer_expected_growth_log'] = rate
                target['latest_sector_input_at'] = max(m[2] for m in members)
    return seals


def accounting_summary(rows):
    out = {}
    for name in ('revenue', *RATIOS):
        usable = [r for r in rows if name in r['metrics']]
        if not usable:
            out[name] = {'rows': 0}
            continue
        errors = [r['metrics'][name] for r in usable]
        measures = {}
        for variant in sorted({k for x in errors for k in x['baseline_surprise']}):
            subset = [x for x in errors if variant in x['baseline_surprise']]
            vals = np.array([x['baseline_surprise'][variant] for x in subset])
            issuer = np.array([x['baseline_surprise']['robust'] for x in subset])
            measures[variant] = {'rows': len(subset), 'median_error_pp_or_log_points': median(vals) * 100,
                                 'median_absolute_error_pp_or_log_points': median(abs(vals)) * 100,
                                 'issuer_robust_median_abs_error_same_rows': median(abs(issuer)) * 100}
        values = np.array([v['surprise'] for v in errors])
        out[name] = {'rows': len(usable), 'issuers': len({r['cik'] for r in usable}),
                     'forecast_year': dict(Counter(r['cutoff'].year for r in usable)),
                     'periodic_report_year_quarter': dict(Counter(
                         f"{r['periodic_available_at'].year}Q{(r['periodic_available_at'].month-1)//3+1}" for r in usable)),
                     'fiscal_quarter': dict(Counter(r['fiscal_slot'] % 4 + 1 for r in usable)),
                     'metrics': measures, 'rows_with_robust_issuer_z': sum(e['robust_issuer_z'] is not None for e in errors),
                     'extreme_to_seasonal_revenue_ratio_ge_10_or_le_point1': (
                         int(sum(abs(e['observed_yoy_log']) >= np.log(10.) for e in errors)) if name == 'revenue' else None),
                     'by_forecast_year_baseline_median_abs_error_times100': {
                         year: {key: median(abs(r['metrics'][name]['baseline_surprise'][key])
                                  for r in usable if r['cutoff'].year == year and
                                  key in r['metrics'][name]['baseline_surprise']) * 100
                                for key in ('seasonal', 'persistence', 'robust')}
                         for year in sorted({r['cutoff'].year for r in usable})
                     },
                     'historical_surprise_q05_median_q95_times100': (np.quantile(values, [.05, .50, .95]) * 100).tolist()}
        if name == 'revenue' and len(usable) > 1:
            out[name]['surprise_vs_reported_yoy_growth_spearman'] = float(np.corrcoef(
                ranks(values), ranks(np.array([e['observed_yoy_log'] for e in errors])))[0, 1])
    comparable = [r for r in rows if 'operating_income' in r['metrics']]
    if comparable:
        operating = [r['metrics']['operating_income'] for r in comparable]
        out['operating_leverage_surprise_pearson'] = float(np.corrcoef(
            [v['surprise'] for v in operating], [v['volume_adjusted_leverage'] for v in operating])[0, 1])
    return out


def evaluate_accounting(app, policy):
    facts, scope_tags, filings, inventory = input_facts(app, policy)
    history = group_facts(facts)
    rows, exclusions = calculate_issuer(history, policy['models_of_expectation'])
    report_rows = [r for r in rows if START <= r['quarter_end'] < LOCK and r['periodic_available_at'] < BOUNDARY]
    for r in report_rows:
        key = r['cik'], r['periodic_accession']
        materials = scope_tags.get(key, (False, False))
        r['material_acquisition_tag'], r['discontinued_operations_tag'] = materials
        r['known_scope_event'] = r['cik'] == 1361538 and r['quarter_end'] == date(2022, 9, 30)
    sector_sources = add_sector_baseline(report_rows, history, policy['models_of_expectation'])
    matched_stats = accounting_summary(report_rows)
    return report_rows, history, filings, {
        **inventory, 'all_fiscal_history_expectation_exclusions_including_warmup': exclusions,
        'holdout_boundary_exclusive': str(LOCK), 'analytical_issuer_quarters': len(report_rows),
        'analytical_issuers': len({r['cik'] for r in report_rows}),
        'history_first_report_quarter_volume': dict(Counter(metric for facts in history.values() for metric, _ in facts)),
        'metric_coverage': matched_stats, 'match_status_for_optional_margin_or_cash': {
            k: dict(Counter(r['missing'][k] for r in report_rows if k in r['missing'])) for k in RATIOS
        },
        'issuer_quarters_dated_sic2': sum(r['dated_sic2'] is not None for r in report_rows),
        'dated_sic2_counts': dict(Counter(str(r['dated_sic2']) for r in report_rows)),
        'sector_input_receipts': sector_sources,
        'material_acquisition_tag_quarters': sum(r['material_acquisition_tag'] for r in report_rows),
        'discontinued_operations_tag_quarters': sum(r['discontinued_operations_tag'] for r in report_rows),
        'known_primoris_consolidation_flagged': sum(r['known_scope_event'] for r in report_rows),
    }
