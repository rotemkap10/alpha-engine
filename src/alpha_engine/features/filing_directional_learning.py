"""Local fixed forecasting models and chronology-safe date allocations."""
from collections import defaultdict

import numpy as np

from .business_evaluation import infer, train
from .filing_reaction_learning import permuted_group

ARMS = ('B', 'C', 'D')
CONTINUOUS_CLIP = ('signed_reaction', 'momentum', 'log_expected_magnitude', 'log_excess_volatility')


def normalized_reactions(reaction, expected, contract):
    denominator = np.maximum(expected, contract['denominator_floor_log'])
    uncapped = reaction / denominator
    cap = contract['ratio_absolute_cap']
    return np.clip(uncapped, -cap, cap), abs(uncapped) > cap, expected < contract['denominator_floor_log']


def predictor_matrix(raw, rows, reaction, policy):
    expected = np.array([r['expected_magnitude_log'] for r in rows])
    ratios, capped, floored = normalized_reactions(reaction, expected, policy['inherited_contract'])
    names = policy['models']['C']
    mapping = {name: i for i, name in enumerate(names)}
    matrix = np.empty((len(rows), len(names)))
    for i, record in enumerate(raw):
        inputs = {**record, 'signed_reaction': reaction[i], 'normalized_reaction': ratios[i]}
        matrix[i] = [inputs[n] for n in names]
    if not np.isfinite(matrix).all() or np.any(expected <= 0):
        raise ValueError('Required directional-study predictor is not finite')
    return matrix, mapping, ratios, capped, floored


def training_transform(x, train_idx, names):
    bounded = x.copy()
    use = [i for name, i in names.items() if name in CONTINUOUS_CLIP]
    low, high = np.quantile(x[np.ix_(train_idx, use)], [.01, .99], axis=0)
    bounded[:, use] = np.clip(x[:, use], low, high)
    location = bounded[train_idx].mean(axis=0)
    sd = bounded[train_idx].std(axis=0)
    scale = np.where(sd > 1e-12, sd, 1.)
    return (bounded - location) / scale


def by_date(dates, indices):
    groups = defaultdict(list)
    for i in indices:
        groups[dates[i]].append(i)
    return {d: np.asarray(values, dtype=int) for d, values in sorted(groups.items())}


def fit_directional(rows, folds, y, x, names, policy):
    n = len(rows)
    spec = policy['models']
    y = np.asarray(y)
    epochs = np.array([r['entry_index'] for r in rows])
    scores = {name: np.full(n, np.nan) for name in (*ARMS, *policy['ablations'])}
    group_names = policy['importance']['groups']
    replicates = policy['importance']['permutation_draws']
    shuffled = {(name, feature): np.full((n, replicates), np.nan) for name in ('C', 'D') for feature in group_names}
    reference_direction = np.full(n, np.nan)
    rng = np.random.default_rng(policy['uncertainty']['bootstrap_seed'])
    baseline_idx = [names[name] for name in spec['B']]
    all_idx = list(names.values())
    stats = []
    for quarter, fit, test in folds:
        fit, test = np.asarray(fit), np.asarray(test)
        if not len(fit) or not len(test) or not np.isfinite(y[fit]).all():
            raise ValueError(f'A fold lacks compatible training outcomes: {quarter}')
        z = training_transform(x, fit, names)
        limits = np.quantile(y[fit], spec['target_fit_quantiles'])
        response = np.clip(y[fit], *limits)
        reference_direction[test] = np.mean(y[fit] > 0) > .5
        date_groups = list(by_date(epochs[test], range(len(test))).values())
        detail = {
            'quarter': quarter, 'fit_rows': len(fit), 'validation_planned_rows': len(test),
            'last_fit_exit_at': max(rows[i]['exit_at'] for i in fit),
            'last_fit_maturity_at': max(rows[i]['hold_maturity_at'] for i in fit),
            'first_validation_information_at': min(rows[i]['information_at'] for i in test),
            'target_fit_clipping_bounds': limits.tolist(),
        }
        for name, method, indices in (('B', 'ridge', baseline_idx), ('C', 'ridge', all_idx), ('D', 'xgboost', all_idx)):
            used = z[:, indices]
            trained, _ = train(method, used[fit], response, spec)
            scores[name][test] = infer(method, trained, used[test])
            if name == 'D':
                detail['xgboost_average_split_gain'] = {k: trained.get_score(importance_type='gain').get(f'f{i}', 0.)
                                                         for k, i in names.items()}
            else:
                detail[f'{name}_ridge_coefficients'] = dict(zip((spec['C'][i] for i in indices), trained['coefficients'], strict=True))
            if name in ('C', 'D'):
                for g, members in group_names.items():
                    which = [names[k] for k in members]
                    for rep in range(replicates):
                        trial = permuted_group(used[test], which, date_groups, rng)
                        shuffled[name, g][test, rep] = infer(method, trained, trial)
        for label, omitted in policy['ablations'].items():
            subset = z[:, [i for name, i in names.items() if name not in omitted]]
            ridge, _ = train('ridge', subset[fit], response, spec)
            scores[label][test] = infer('ridge', ridge, subset[test])
        stats.append(detail)
    tested = np.flatnonzero(np.isfinite(reference_direction))
    if any(not np.isfinite(v[tested]).all() for v in (*scores.values(), *shuffled.values())):
        raise ValueError('A planned validation score is missing')
    return {'scores': scores, 'permutations': shuffled, 'validation': tested,
            'reference_direction': reference_direction, 'folds': stats}


def allocations(rows, result, minimum, fraction):
    """Commit all fixed-breadth selections before consulting path masks."""
    date_indices = [r['entry_index'] for r in rows]
    event_ids = np.array([r['event_id'] for r in rows])
    weights = np.zeros((len(rows), 4))
    identities = {}
    for day, indices in by_date(date_indices, result['validation']).items():
        if len(indices) < minimum:
            continue
        slots = max(1, int(fraction * len(indices)))
        weights[indices, 0] = 1. / len(indices)
        identities[day] = indices
        for j, name in enumerate(ARMS, 1):
            ordering = np.lexsort((event_ids[indices], -result['scores'][name][indices]))
            weights[indices[ordering[:slots]], j] = 1. / slots
    return weights, identities
