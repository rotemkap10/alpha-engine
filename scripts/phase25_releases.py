"""Confirm locally archived issuer earnings releases and reconcile printed amounts."""
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from decimal import Decimal
from math import log
import json
import re

from alpha_engine.features.fundamental_surprise import RATIOS, matching_line, standardized_surprise
from alpha_engine.features.pead_evidence import ReleaseDocument, checked_payload, date_context, normalize, period_date
from alpha_engine.insider.rules import NY
from phase19_events import at, earnings_documents, hydrate_earnings
from phase24_formation import exact_seconds, load, quarter
from phase25_accounting import LOCK, START

LABELS = {
    'revenue': r'(?:total )?(?:net )?(?:revenues?(?:,? net)?|sales(?:,? net)?|net turnover)',
    'gross_profit': r'(?:total )?gross profit(?: \(loss\))?',
    'operating_income': r'(?:total )?(?:operating (?:income|profit|loss)(?: \((?:income|loss)\))?|'
                        r'(?:income|loss|profit)(?: \((?:income|loss)\))? from operations)',
    'operating_cash_flow': r'net cash [a-z() /-]{0,70}operating activities',
}
QUARTER = re.compile(r'\b(?:three months|quarters?)\s+ended\b', re.I)
CUMULATIVE = re.compile(r'\b(?:six|nine|twelve) months ended\b|\byears? ended\b', re.I)
SCALES = {'thousand': 10**3, 'million': 10**6, 'billion': 10**9}


class StatementDocument(ReleaseDocument):
    """Capture nearby statement titles and units that appear outside the table."""
    def __init__(self, source):
        self.table_context = []
        super().__init__(source)

    def handle_starttag(self, tag, attrs):
        if tag == 'table' and self.depth == 0:
            self.table_context.append(normalize(self.text[-55:])[-580:])
        super().handle_starttag(tag, attrs)


def current_quarter_header(header, period):
    heading = QUARTER.search(header)
    long = CUMULATIVE.search(header)
    if not heading or long and long.start() < heading.start():
        return False
    tail = header[heading.end():]
    day = re.search(r'\b[A-Za-z]+\.?\s+\d{1,2}\b', tail)
    first_year = re.search(r'\b(?:19|20)\d{2}\b', tail)
    return (day and first_year and re.fullmatch(period_date(period, with_year=False), day[0], re.I)
            and int(first_year[0]) == period.year and not re.search(r'\b(?:non.?gaap|adjusted|pro forma)\b', header, re.I))


def printed_number(cells):
    text = normalize(cells).lstrip(' $')
    match = re.match(r'(?P<open>\()?\s*(?P<sign>[-−])?\s*(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<end>\))?', text)
    if not match or bool(match['open']) != bool(match['end']) or text[match.end():].startswith('%'):
        return None
    amount = Decimal(match['num'].replace(',', ''))
    quantum = Decimal(1).scaleb(amount.as_tuple().exponent)
    return (-amount if match['sign'] or match['open'] else amount), quantum


def unit_scale(header, outside, dollars):
    scale = r'\b(?:in|amounts in)\s+(thousand|million|billion)s?\b|\(\s*\$\s*(thousand|million|billion)s?\s*\)'
    inside = {a.lower() or b.lower() for a, b in re.findall(scale, header, re.I)}
    nearby = re.findall(scale, outside, re.I)
    if not inside and nearby:
        inside = {nearby[-1][0].lower() or nearby[-1][1].lower()}
    if len(inside) != 1:
        return None
    context = header + ' ' + outside[-220:]
    if re.search(r'\b(?:CAD|AUD|JPY|EUR|GBP|Canadian dollars)\b|C\$|A\$', context, re.I):
        return None
    if not (dollars or re.search(r'\b(?:USD|U\.S\. dollars)\b|\$', context, re.I)):
        return None
    return SCALES[next(iter(inside))]


def statement_candidates(page, period):
    result = defaultdict(list)
    for table, nearby in zip(page.tables, page.table_context, strict=True):
        if not table:
            continue
        header_parts = []
        for i, row in enumerate(table):
            label_index = next((j for j, s in enumerate(row) if re.search(r'[A-Za-z]', s)), None)
            label = row[label_index].strip(' :.').lower() if label_index is not None else ''
            which = next((k for k, pattern in LABELS.items() if re.fullmatch(pattern, label)), None)
            header = normalize(header_parts)
            if which and current_quarter_header(header, period):
                raw = printed_number(row[label_index + 1:])
                scale = unit_scale(header, nearby, any('$' in c for cells in table[:i+1] for c in cells))
                if raw and scale:
                    amount, precision = raw
                    result[which].append({
                        'amount': amount * scale, 'rounding_half_width': precision * scale / 2,
                        'quoted_label': row[label_index], 'row_evidence': normalize(row)[:240], 'unit_multiplier': scale,
                    })
            # Preserve the column headings and reject a later non-GAAP block in the same table.
            header_parts.extend(row)
    return result


def reconcile_release(candidates, actual):
    if not candidates or actual is None:
        return None, 'missing_comparable_original_line'
    lower = max(r['amount'] - r['rounding_half_width'] for r in candidates)
    upper = min(r['amount'] + r['rounding_half_width'] for r in candidates)
    if lower > upper:
        return None, 'conflicting_credible_printed_lines'
    if not lower <= actual['value'] <= upper:
        return None, 'usd_scale_period_or_accounting_value_disagrees'
    return min(candidates, key=lambda r: r['rounding_half_width']), None


def release_documents(app):
    reports = app.data_dir / 'reports'
    local, _ = earnings_documents(app)
    captures = load(reports / 'phase19/capture.json')
    merged, _ = hydrate_earnings(reports / 'phase19', local, captures)
    public = defaultdict(dict)
    with (reports / 'phase3d_pead_v1/timing_evidence.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            item = r['archive_receipts'].get('candidate_accession')
            if item and r['corrected_basis'] == 'source_corroborated_minute_end':
                public[item] = {'clock': at(r['corrected_feature_cutoff']), 'basis': 'source_corroborated_public_minute_end',
                                'evidence': r['public_evidence']}
    c = reports / 'phase3c_earnings_timing'
    for r in load(c / 'report.json')['cases']:
        exhibit = r['exhibit_99_evidence']
        meta = r['item_2_02_filing']
        if not exhibit.get('matched') or not meta:
            continue
        a = meta['accession']
        payload = exhibit['exhibit']
        body = checked_payload(c, payload)
        if a not in merged:
            merged[a] = {'cik': r['cik'], 'accession': a, 'accepted': meta['acceptance_at'],
                         'primary_clock_source': exhibit['index']['source_url'], 'docs': [
                             {'document': payload['file'], 'document_type': 'EX-99', 'url': payload['source_url'],
                              'sha256': payload['payload_sha256'], 'text': body}]}
        if r['public_release_at_utc'] and a not in public:
            public[a] = {'clock': at(r['public_release_at_utc']) + timedelta(minutes=1),
                         'basis': 'retained_documented_public_minute_end',
                         'evidence': r['public_release_evidence']}
    return merged, public, {'phase3d_exhibits': len(local), 'phase19_combined_exhibits': len(merged),
                            'retained_public_minute_accessions': len(public)}


def has_original_clock(row):
    return exact_seconds(row) and bool(re.fullmatch('[a-f0-9]{64}', row['payload_sha256'] or ''))


def observed_features(analysis, matched, policy):
    revenue = matched['revenue']
    r = analysis['metrics']['revenue']
    actual_revenue = float(revenue['amount'])
    if actual_revenue < policy['revenue_floor_usd']:
        return {}
    growth_surprise = log(actual_revenue / r['economic_expectation'])
    base = r['baseline_expected']['seasonal']
    reported_growth = log(actual_revenue / base)
    prior_growth = r['observed_yoy_log'] - r['acceleration_log']
    result = {'revenue': {'actual': actual_revenue, 'expectation': r['economic_expectation'],
                          'dollar_surprise': actual_revenue - r['economic_expectation'], 'surprise': growth_surprise,
                          'observed_yoy_log': reported_growth, 'acceleration_log': reported_growth - prior_growth,
                          'expected_acceleration_log': r['expected_acceleration_log']}}
    for name in RATIOS:
        if name in matched and name in analysis['metrics']:
            actual = float(matched[name]['amount'])
            feature = analysis['metrics'][name]
            result[name] = {'actual': actual, 'expectation': feature['economic_expectation'],
                            'dollar_surprise': actual - feature['economic_expectation'],
                            'surprise': actual / actual_revenue - feature['expected_ratio']}
            if name == 'operating_income':
                prior_margin = feature['actual_ratio'] - feature['baseline_surprise']['seasonal']
                result[name]['volume_adjusted_leverage'] = (actual - prior_margin * actual_revenue) / r['economic_expectation']
    for name, x in result.items():
        u = analysis['metrics'][name]
        x['robust_issuer_z'] = (standardized_surprise(x['surprise'], u['robust_center'], u['robust_scale'],
                              policy['robust_errors']['absolute_cap']) if u['robust_scale'] is not None else None)
    return result


def match_candidates(app, history, filings, analytic, policy):
    documents, public, broad = release_documents(app)
    if len(documents) > policy['resources']['max_original_release_accessions']:
        raise ValueError('Local release-evidence budget exceeded')
    meta = {(r['cik'], r['accession']): r for r in filings}
    releases_by_cik = defaultdict(list)
    for r in filings:
        if r['form'] == '8-K' and has_original_clock(r):
            releases_by_cik[r['cik']].append(r)
    analysis = {(r['cik'], r['fiscal_slot']): r for r in analytic}
    audit = Counter()
    evidence = []
    for accession, document in sorted(documents.items()):
        cik, received = document['cik'], at(document['accepted'])
        row = meta.get((cik, accession))
        if not START <= received.date() < LOCK:
            audit['outside_calendar_development_evidence'] += 1
            continue
        if (not row or row['form'] != '8-K' or not has_original_clock(row) or row['acceptance_at'] != received
                or '2.02' not in (row['items'] or '').replace(' ', '').split(',')):
            audit['invalid_original_item202_receipt'] += 1
            continue
        org = history.get(cik, {})
        periodicals = [(slot, record) for (k, slot), record in org.items() if k == 'revenue'
                       and 0 < (received.astimezone(NY).date() - record['period_end']).days <= 110]
        dates_bound = [(a, StatementDocument(a['text'])) for a in document['docs']]
        candidates = []
        for slot, periodic in periodicals:
            target = periodic['period_end']
            for original, page in dates_bound:
                choices = (row['period_end'], row['filed_date'], received.astimezone(NY).date())
                release_day = next((day for day in choices if day and date_context(page, target, day) == (day, True)), None)
                if not release_day:
                    continue
                values = statement_candidates(page, target)
                if not values:
                    continue
                matching = {}
                disagreements = {}
                for name in ('revenue', *RATIOS):
                    actual = org.get((name, slot))
                    if not matching_line(actual, periodic):
                        actual = None
                    printed, issue = reconcile_release(values.get(name), actual)
                    if printed:
                        matching[name] = {**printed, 'later_raw_periodic_value': actual['value'],
                                          'periodic_fact_version_id': actual['version_id']}
                    elif values.get(name):
                        disagreements[name] = issue
                if 'revenue' in matching:
                    candidates.append((slot, periodic, original, release_day, matching, disagreements))
                elif 'revenue' in values:
                    audit['revenue_line_present_but_not_reconciled'] += 1
        if not candidates:
            audit['no_unambiguous_original_revenue_release_match'] += 1
            continue
        spans = {(r[0], r[3]) for r in candidates}
        if len(spans) != 1:
            audit['ambiguous_fiscal_quarter_or_release_date'] += 1
            continue
        slot, periodic, original, release_day, amounts, disagreements = max(candidates, key=lambda r: (len(r[4]), r[2]['url']))
        timing = public.get(accession)
        if timing and timing['clock'].astimezone(NY).date() == release_day:
            clock, clock_basis = timing['clock'], timing['basis']
        else:
            boundary = datetime.combine(max(release_day, row['filed_date']) + timedelta(days=1), datetime.min.time(), NY)
            clock, clock_basis = max(boundary, received), 'conservative_sec_availability_proxy'
            timing = None
        if periodic['available_at'] < (timing['clock'] if timing else received):
            novelty = 'periodic_original_already_accepted'
        elif any(periodic['period_end'] < r['acceptance_at'].date() and r['acceptance_at'] < received
                 for r in releases_by_cik[cik] if r['accession'] != accession):
            novelty = 'earlier_item202_plausible_period_unresolved'
        else:
            novelty = 'first_supported_original'
        phase = analysis.get((cik, slot))
        feature = observed_features(phase, amounts, policy['models_of_expectation']) if phase and phase['cutoff'] < clock else {}
        evidence.append({'event_id': f'{cik}:{accession}', 'cik': cik, 'accession': accession, 'quarter_end': periodic['period_end'],
                         'fiscal_slot': slot, 'release_date': release_day, 'acceptance_at': received,
                         'conservative_available_at': clock, 'clock_basis': clock_basis,
                         'public_evidence': timing['evidence'] if timing else None, 'novelty': novelty,
                         'statement_source': {'url': original['url'], 'sha256': original['sha256'],
                                              'primary_clock_source': document['primary_clock_source']},
                         'periodic_confirmation': {'accession': periodic['accession'], 'available_at': periodic['available_at'],
                                                   'evidence_is_not_used_to_backdate_current_numbers': True},
                         'matched_lines': amounts, 'printed_line_disagreements': disagreements, 'release_surprises': feature,
                         'expectation_cutoff': phase['cutoff'] if phase else None, 'dated_sic2': phase['dated_sic2'] if phase else None,
                         'latest_expectation_input_at': phase['latest_predictor_available_at'] if phase else None,
                         'expectation_fact_version_ids': phase['predictor_version_ids'] if phase else [],
                         'scope_risk': bool(phase and (phase['known_scope_event'] or phase['material_acquisition_tag']
                                                       or phase['discontinued_operations_tag']))})
    groups = defaultdict(list)
    for r in evidence:
        groups[r['cik'], r['quarter_end']].append(r)
    for group in groups.values():
        order = sorted(group, key=lambda r: (r['conservative_available_at'], r['acceptance_at'], r['event_id']))
        for r in order[1:]:
            r['novelty'] = 'duplicate_supported_release_for_fiscal_period'
    actual = [r for r in evidence if r['novelty'] == 'first_supported_original' and r['conservative_available_at'].date() < LOCK]
    return evidence, actual, {
        **broad, 'combined_local_accessions_reviewed': len(documents), 'unresolved_source_counts': dict(audit),
        'matched_original_printed_revenue_releases': len(evidence),
        'novelty_counts': dict(Counter(r['novelty'] for r in evidence)),
        'identified_release_events': len(actual), 'release_issuers': len({r['cik'] for r in actual}),
        'availability_basis': dict(Counter(r['clock_basis'] for r in actual)),
        'by_release_quarter': dict(Counter(quarter(r['release_date']) for r in actual)),
        'by_dated_sic2': dict(Counter(str(r['dated_sic2']) for r in actual)),
        'verified_new_release_values_by_metric': dict(Counter(k for r in actual for k in r['matched_lines'])),
        'own_expectation_comparable_by_metric': dict(Counter(k for r in actual for k in r['release_surprises'])),
        'joint_revenue_operating_surprises_after_scope_screen': sum(
            {'revenue', 'operating_income'} <= r['release_surprises'].keys() and not r['scope_risk'] for r in actual),
        'calendar_release_date_issuers': len({(r['release_date'], r['cik']) for r in actual}),
    }


def metadata_census(filings, analysis):
    observed = [r for r in filings if START <= r['filed_date']]
    orig = defaultdict(list)
    for r in filings:
        if r['form'] == '8-K' and r['acceptance_at'] is not None:
            orig[r['cik']].append(r['acceptance_at'])
    repeats = sum(any(r['quarter_end'] < t.astimezone(NY).date() and t < r['periodic_available_at']
                      for t in orig[r['cik']]) for r in analysis)
    return {'filings_by_form_before_holdout': dict(Counter(r['form'] for r in observed)),
            'original_item202_with_exact_acceptance_receipt': sum(r['form'] == '8-K' and has_original_clock(r) for r in observed),
            'analytical_quarters_with_earlier_item202_metadata_candidate': repeats,
            'earlier_item_metadata_is_not_a_verified_period_or_publication_match': True}
