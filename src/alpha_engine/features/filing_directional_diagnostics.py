"""Date-balanced IC, crossed-block inference and fixed-notional economic summaries."""
from math import sqrt

import numpy as np

from .filing_directional_learning import ARMS, by_date
from .filing_reaction_diagnostics import dependence, intervals
from .regimes import ranks

BP = 10000.
ECONOMIC_ARMS = ('A', 'B', 'C', 'D')


def cluster_weights(issuers, dates, options, block_length):
    unique_issuers = int(issuers.max()) + 1
    _, index = np.unique(np.asarray(dates) // block_length, return_inverse=True)
    rng = np.random.default_rng(options['bootstrap_seed'])
    draws = options['bootstrap_draws']
    return rng.exponential(size=(draws, unique_issuers)), rng.exponential(size=(draws, index.max() + 1))[:, index]


def weighted_rank_correlations(rank_matrix, y_rank, issuer_weights):
    """Compute within-date correlations of fixed ranks under the same weights."""
    w = issuer_weights / issuer_weights.sum(axis=1, keepdims=True)
    x_mean = w @ rank_matrix
    y_mean = w @ y_rank
    numerator = w @ (rank_matrix * y_rank[:, None]) - x_mean * y_mean[:, None]
    x_var = np.maximum(w @ (rank_matrix * rank_matrix) - x_mean * x_mean, 0.)
    y_var = np.maximum(w @ (y_rank * y_rank) - y_mean * y_mean, 0.)
    scale = np.sqrt(x_var * y_var[:, None])
    return np.divide(numerator, scale, out=np.zeros_like(numerator), where=scale > 1e-14)


def rank_panel(panel, y, score_table, issuers, options, block_length):
    dates = list(panel)
    rng_issuer, time = cluster_weights(issuers, dates, options, block_length)
    samples = np.zeros((len(rng_issuer), score_table.shape[1]))
    daily = []
    for j, idx in enumerate(panel.values()):
        rx = np.column_stack([ranks(column) for column in score_table[idx].T])
        ry = ranks(y[idx])
        daily.append(weighted_rank_correlations(rx, ry, np.ones((1, len(idx))))[0])
        samples += time[:, j, None] * weighted_rank_correlations(rx, ry, rng_issuer[:, issuers[idx]])
    return np.asarray(daily), samples / time.sum(axis=1, keepdims=True)


def mean_panel(panel, table, base_weights, issuers, options, block_length):
    dates = list(panel)
    rng_issuer, time = cluster_weights(issuers, dates, options, block_length)
    samples = np.zeros((len(rng_issuer), table.shape[1]))
    points = []
    for j, idx in enumerate(panel.values()):
        exposure = base_weights[idx]
        copied = rng_issuer[:, issuers[idx]]
        points.append((exposure * table[idx]).sum(axis=0) / exposure.sum(axis=0))
        means = (copied @ (exposure * table[idx])) / (copied @ exposure)
        samples += time[:, j, None] * means
    return np.mean(points, axis=0), samples / time.sum(axis=1, keepdims=True)


def ci(values):
    return np.quantile(values, [.025, .975]).tolist()


def comparison(estimate, distribution):
    return {'estimate': float(estimate), 'ci95': ci(distribution)}


def design_panel(rows, validation, mask, minimum):
    dates = np.array([r['entry_index'] for r in rows])
    return {day: idx for day, idx in by_date(dates, validation[mask[validation]]).items() if len(idx) >= minimum}


def rank_summary(panel, y, model_table, issuers, options, block_length):
    if not panel:
        return {'entry_dates': 0, 'events': 0}
    daily, samples = rank_panel(panel, y, model_table, issuers, options, block_length)
    mean = daily.mean(axis=0)
    ix = np.concatenate(list(panel.values()))
    return {
        'entry_dates': len(panel), 'events': len(ix), 'issuers': len(set(issuers[ix])),
        'blocks': len({d // block_length for d in panel}),
        'arms': {arm: comparison(mean[j], samples[:, j]) for j, arm in enumerate(ARMS)},
        'C_minus_B': comparison(mean[1] - mean[0], samples[:, 1] - samples[:, 0]),
        'D_minus_B': comparison(mean[2] - mean[0], samples[:, 2] - samples[:, 0]),
        'D_minus_C': comparison(mean[2] - mean[1], samples[:, 2] - samples[:, 1]),
    }


def scoring_errors(choices, scores, y, idx, issuers, dates, options, block_len):
    positive = y[idx] > 0
    estimate = {}
    tests = {name: pred == positive for name, pred in choices.items()}
    bands = intervals(list(tests.values()), issuers[idx], dates[idx] // block_len,
                      options['bootstrap_draws'], options['bootstrap_seed'])
    for j, (arm, hit) in enumerate(tests.items()):
        pred = choices[arm]
        estimate[arm] = {'accuracy': float(hit.mean()), 'ci95': bands[j], 'predicted_positive': float(pred.mean()),
                         'balanced_accuracy': float((hit[positive].mean() + hit[~positive].mean()) / 2)}
        if arm == 'A':
            continue
        error = y[idx] - scores[arm][idx]
        local = np.unique(issuers[idx], return_inverse=True)[1]
        estimate[arm].update({
            'mae_bp': float(abs(error).mean() * BP), 'rmse_bp': float(sqrt(np.mean(error * error)) * BP),
            'mean_error_bp': float(error.mean() * BP),
            'absolute_error_q50_q90_q95_q99_bp': (np.quantile(abs(error), [.50, .90, .95, .99]) * BP).tolist(),
            'signed_error_q05_q50_q95_bp': (np.quantile(error, [.05, .50, .95]) * BP).tolist(),
            'dependence': dependence(error, dates[idx], local),
        })
    paired = [tests['C'].astype(float) - tests['B'], tests['D'].astype(float) - tests['B']]
    paired_bands = intervals(paired, issuers[idx], dates[idx] // block_len, options['bootstrap_draws'], options['bootstrap_seed'])
    return {'events': len(idx), 'actual_positive_fraction': float(positive.mean()), 'arms': estimate,
            'C_minus_B_accuracy': {'estimate': float(paired[0].mean()), 'ci95': paired_bands[0]},
            'D_minus_B_accuracy': {'estimate': float(paired[1].mean()), 'ci95': paired_bands[1]}}


def economics(planned, weights, outcome, issuers, policy):
    finite = np.isfinite(outcome).all(axis=1)
    complete = {d: idx for d, idx in planned.items() if finite[idx].all()}
    if not complete:
        return {'planned_dates': len(planned), 'complete_dates': 0}, complete
    stock = np.tile(outcome[:, 0, None], (1, 4))
    spread = stock - outcome[:, 1, None]
    p = policy['uncertainty']
    block = p['calendar_block_sessions']
    mean, draws = mean_panel(complete, np.column_stack([stock, spread]), np.tile(weights, (1, 2)),
                             issuers, p, block)
    weights_idx = np.concatenate(list(complete.values()))
    raw_idx = np.concatenate(list(planned.values()))
    costs = policy['economic']['cost_bp']
    summary = {'planned_dates': len(planned), 'complete_dates': len(complete),
               'planned_slot_counts': dict(zip(ECONOMIC_ARMS, (weights[raw_idx] > 0).sum(axis=0).tolist(), strict=True)),
               'all_marks_observed_slot_counts': dict(zip(ECONOMIC_ARMS, (weights[weights_idx] > 0).sum(axis=0).tolist(), strict=True)),
               'equal_committed_gross_sleeve_fraction': 1. / policy['inherited_contract']['horizon_sessions'],
               'arms': {}, 'paired_spread_contrasts_bp': {}}
    for j, arm in enumerate(ECONOMIC_ARMS):
        gross = mean[j] * BP
        excess = mean[j+4] * BP
        summary['arms'][arm] = {
            'gross_stock_bp': float(gross), 'gross_spread_bp': float(excess),
            'gross_spread_ci95_bp': ci(draws[:, j+4] * BP),
            'net_stock_bp': {str(cost): float(gross - cost) for cost in costs},
            'net_spread_bp': {str(cost): float(excess - cost) for cost in costs},
            'net_spread_ci95_bp': {str(cost): ci(draws[:, j+4] * BP - cost) for cost in costs},
        }
    for j, i in ((1, 0), (2, 0), (3, 0), (2, 1), (3, 1)):
        a, b = ECONOMIC_ARMS[i], ECONOMIC_ARMS[j]
        summary['paired_spread_contrasts_bp'][f'{b}_minus_{a}'] = comparison(
            (mean[j+4] - mean[i+4]) * BP, (draws[:, j+4] - draws[:, i+4]) * BP)
    return summary, complete


def relationship(rows, idx, y, without_ratio, ratio, issuers, policy):
    edges = policy['relationship']['normalized_boundaries']
    bins = np.searchsorted(edges, ratio, side='right')
    dates = np.array([r['entry_index'] for r in rows])
    opts = policy['uncertainty']
    values = np.column_stack([y, y - without_ratio]) * BP
    out = []
    for j in range(len(edges) + 1):
        group = idx[bins[idx] == j]
        panel = by_date(dates, group)
        row = {'lower_inclusive': edges[j-1] if j else None, 'upper_exclusive': edges[j] if j < len(edges) else None,
               'events': len(group), 'entry_dates': len(panel), 'issuers': len(set(issuers[group]))}
        if panel:
            p, draws = mean_panel(panel, values, np.ones_like(values), issuers, opts, opts['calendar_block_sessions'])
            row.update({'subsequent_spread_bp': comparison(p[0], draws[:, 0]),
                        'no_ratio_residual_bp': comparison(p[1], draws[:, 1])})
        out.append(row)
    return out


def summarize_directional(rows, outcome, model, predictor_info, weights, planned, minimum, policy):
    ratio, capped, floor = predictor_info
    dates = np.array([r['entry_index'] for r in rows])
    issuers = np.unique([r['cik'] for r in rows], return_inverse=True)[1]
    quarters = np.array([r['entry_quarter'] for r in rows])
    options = policy['uncertainty']
    block_len = options['calendar_block_sessions']
    y = outcome[:, 0] - outcome[:, 1]
    compatible = np.isfinite(y)
    valid = model['validation']
    scores = model['scores']
    groups = policy['importance']['groups']
    primary = design_panel(rows, valid, compatible, minimum)
    tested = np.concatenate(list(primary.values()))
    names = list(scores)
    matrix = np.column_stack([scores[m] for m in names])
    daily, draws = rank_panel(primary, y, matrix, issuers, options, block_len)
    avg = daily.mean(axis=0)
    observed = rank_summary(primary, y, matrix[:, :3], issuers, options, block_len)
    ablation = {}
    for j, key in enumerate(names[3:], 3):
        ablation[key] = {'ablated_ic': comparison(avg[j], draws[:, j]),
                         'full_minus_ablation': comparison(avg[1] - avg[j], draws[:, 1] - draws[:, j])}

    importance = {}
    for j, arm in enumerate(('C', 'D'), 1):
        perturbed = np.column_stack([model['permutations'][arm, g] for g in groups])
        p_daily, p_draws = rank_panel(primary, y, perturbed, issuers, options, block_len)
        n = len(groups)
        conditional_mean = p_daily.mean(axis=0).reshape(n, -1).mean(axis=1)
        conditional_draws = p_draws.reshape(len(p_draws), n, -1).mean(axis=2)
        importance[arm] = {label: comparison(avg[j] - conditional_mean[k], draws[:, j] - conditional_draws[:, k])
                           for k, label in enumerate(groups)}

    choices = {'A': model['reference_direction'][tested] > 0, **{a: scores[a][tested] > 0 for a in ARMS}}
    perf, complete = economics(planned, weights, outcome, issuers, policy)
    dividend_free = ~np.array([r['ordinary_ex_date'] for r in rows])
    out = {
        'primary_rank': observed, 'rank_ics_ablation': ablation, 'oos_within_date_permutation': importance,
        'by_quarter': {q: rank_summary(design_panel(rows, valid, compatible & (quarters == q), minimum),
                                       y, matrix[:, :3], issuers, options, block_len)
                       for q in sorted(set(quarters[valid]))},
        'sensitivity': {
            'blocks63': rank_summary(primary, y, matrix[:, :3], issuers, options, options['sensitivity_block_sessions']),
            'uncapped_only': rank_summary(design_panel(rows, valid, compatible & ~capped, minimum),
                                          y, matrix[:, :3], issuers, options, block_len),
            'ordinary_ex_date_free': rank_summary(design_panel(rows, valid, compatible & dividend_free, minimum),
                                                   y, matrix[:, :3], issuers, options, block_len),
        },
        'classifier_and_errors': scoring_errors(choices, scores, y, tested, issuers, dates, options, block_len),
        'fixed_notional_economics': perf,
        'normalized_reaction_relationship': relationship(rows, tested, y, scores['without_ratio'], ratio, issuers, policy),
        'normalized_counts': {'capped_validation_on_primary': int(np.sum(capped[tested])),
                              'denominator_floored_validation_on_primary': int(np.sum(floor[tested]))},
        'realized_spread_q01_q05_q50_q95_q99_bp': (np.quantile(y[tested], [.01, .05, .50, .95, .99]) * BP).tolist(),
    }
    return out, tested, complete
