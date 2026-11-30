"""Prior-clock business expectations and standalone-quarter surprise arithmetic."""
from collections import defaultdict
from datetime import UTC, datetime, time
from math import exp, isfinite, log
from statistics import median

from .business_forecast import same_quarter, slot

RATIOS = ('gross_profit', 'operating_income', 'operating_cash_flow')


def usable_same_quarter(current, prior):
    return current is not None and prior is not None and same_quarter(current, prior)


def matching_line(metric, sales):
    return metric and sales and all(metric[k] == sales[k] for k in ('accession', 'period_start', 'period_end', 'unit'))


def growth_pair(history, pos, floor, cutoff=None):
    a, b = (history.get(('revenue', k)) for k in (pos, pos - 4))
    if not usable_same_quarter(a, b) or min(a['value'], b['value']) < floor:
        return None
    if cutoff is not None and any(x['available_at'] >= cutoff for x in (a, b)):
        return None
    return log(float(a['value'] / b['value'])), (a, b)


def ratio_at(history, metric, pos, strength, cutoff=None):
    revenue, profit = (history.get((k, pos)) for k in ('revenue', metric))
    if not matching_line(profit, revenue) or revenue['value'] < strength:
        return None
    if cutoff is not None and any(x['available_at'] >= cutoff for x in (revenue, profit)):
        return None
    return float(profit['value'] / revenue['value']), (profit, revenue)


def robust_center_scale(errors, minimum, floor):
    if len(errors) < minimum:
        return None
    center = median(errors)
    scale = max(1.4826 * median(abs(e - center) for e in errors), floor)
    return center, scale


def standardized_surprise(value, center, scale, limit):
    return max(-limit, min(limit, (value - center) / scale))


def history_expectation(history, current, p):
    """Select earlier original quarters before period end; preserve exact input lineage."""
    t = slot(current)
    cutoff = datetime.combine(current['period_end'], time.min, UTC)
    if not cutoff < current['available_at']:
        return None, 'fiscal_cutoff_not_strictly_before_periodic_disclosure'
    floor = p['revenue_floor_usd']
    prior = history.get(('revenue', t - 4))
    if not usable_same_quarter(current, prior):
        return None, 'prior_same_quarter_missing_or_incompatible'
    if prior['available_at'] >= cutoff or min(current['value'], prior['value']) < floor:
        return None, 'prior_cutoff_or_revenue_floor'
    window = range(t - 1, t - p['history_slots'] - 1, -1)
    growth = []
    for i in window:
        pair = growth_pair(history, i, floor, cutoff)
        if pair and all(x['concept'] == current['concept'] for x in pair[1]):
            growth.append((i, *pair))
    if len(growth) < p['minimum_issuer_growth_pairs']:
        return None, 'insufficient_comparable_visible_growth_history'
    robust_growth = median(val for _, val, _ in growth)
    observed = log(float(current['value'] / prior['value']))
    old, now = float(prior['value']), float(current['value'])
    baseline = {'seasonal': old, 'persistence': old * exp(growth[0][1]), 'robust': old * exp(robust_growth)}
    expected = baseline['robust']
    dependencies = {prior['version_id']: prior}
    dependencies.update({r['version_id']: r for _, _, facts in growth for r in facts})
    revenue = {
        'value': now, 'economic_expectation': expected, 'dollar_surprise': now - expected,
        'observed_yoy_log': observed, 'expected_yoy_log': robust_growth,
        'surprise': observed - robust_growth, 'changes_since_prior_periods': t - growth[0][0],
        'acceleration_log': observed - growth[0][1], 'expected_acceleration_log': robust_growth - growth[0][1],
        'baseline_surprise': {k: log(now / v) for k, v in baseline.items()},
        'baseline_expected': baseline, 'actual_version_id': current['version_id'], 'actual_known_at': current['available_at'],
    }
    metrics = {'revenue': revenue}
    missing = {}
    for name in RATIOS:
        current_ratio = ratio_at(history, name, t, floor)
        seasonal = ratio_at(history, name, t - 4, floor, cutoff)
        if not current_ratio or not seasonal:
            missing[name] = 'missing_same_original_quarter_metric_or_seasonal_anchor'
            continue
        actual_ratio, (actual_fact, _) = current_ratio
        year_margin, (seasonal_fact, seasonal_revenue) = seasonal
        if not usable_same_quarter(actual_fact, seasonal_fact):
            missing[name] = 'incompatible_profit_or_cash_concept_or_period'
            continue
        margin_changes = []
        persistence = None
        for i in window:
            early = ratio_at(history, name, i, floor, cutoff)
            if early is None or early[1][0]['concept'] != actual_fact['concept']:
                continue
            if persistence is None:
                persistence = early
            late = ratio_at(history, name, i - 4, floor, cutoff)
            if late and usable_same_quarter(early[1][0], late[1][0]) and usable_same_quarter(early[1][1], late[1][1]):
                margin_changes.append((early[0] - late[0], early[1] + late[1]))
        if len(margin_changes) < p['minimum_margin_history']:
            missing[name] = 'insufficient_comparable_visible_ratio_history'
            continue
        margin = year_margin + median(v for v, _ in margin_changes)
        deps = (seasonal_fact, seasonal_revenue, *persistence[1], *(f for _, facts in margin_changes for f in facts))
        dependencies.update({r['version_id']: r for r in deps})
        metrics[name] = {
            'value': float(actual_fact['value']), 'actual_ratio': actual_ratio, 'economic_expectation': expected * margin,
            'dollar_surprise': float(actual_fact['value']) - expected * margin,
            'expected_ratio': margin, 'surprise': actual_ratio - margin,
            'baseline_surprise': {'seasonal': actual_ratio - year_margin, 'persistence': actual_ratio - persistence[0],
                                  'robust': actual_ratio - margin}, 'actual_version_id': actual_fact['version_id'],
            'actual_known_at': max(actual_fact['available_at'], current['available_at']),
        }
        if name == 'operating_income':
            metrics[name]['volume_adjusted_leverage'] = (float(actual_fact['value']) - year_margin * now) / expected
    if any(not isfinite(b['surprise']) for b in metrics.values()) or max(r['available_at'] for r in dependencies.values()) >= cutoff:
        raise ValueError('Nonfinite or future-dependent expectation')
    return {
        'cik': current['cik'], 'fiscal_slot': t, 'quarter_end': current['period_end'], 'period_start': current['period_start'],
        'periodic_accession': current['accession'], 'periodic_available_at': current['available_at'],
        'cutoff': cutoff, 'predictor_version_ids': sorted(dependencies),
        'latest_predictor_available_at': max(r['available_at'] for r in dependencies.values()),
        'metrics': metrics, 'missing': missing,
    }, None


def calculate_issuer(rows_by_cik, math_policy):
    audit = defaultdict(int)
    output = []
    opts = math_policy['robust_errors']
    for cik, history in rows_by_cik.items():
        earlier = defaultdict(list)
        positions = sorted(pos for metric, pos in history if metric == 'revenue')
        for pos in positions:
            actual = history['revenue', pos]
            row, reason = history_expectation(history, actual, math_policy)
            if reason:
                audit[reason] += 1
                continue
            for name, result in row['metrics'].items():
                mature = [(t, y, v) for t, y, v in earlier[name]
                          if t < row['cutoff'] and pos - opts['maximum_history'] <= y < pos]
                floor = opts['growth_floor'] if name == 'revenue' else opts['margin_floor']
                parameters = robust_center_scale([v for _, _, v in mature], opts['minimum_history'], floor)
                result['robust_issuer_z'] = (standardized_surprise(result['surprise'], *parameters, opts['absolute_cap'])
                                             if parameters else None)
                result['robust_center'], result['robust_scale'] = parameters or (None, None)
                result['known_error_count'] = len(mature)
                earlier[name].append((result['actual_known_at'], pos, result['surprise']))
            output.append(row)
    return output, dict(audit)
