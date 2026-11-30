"""Fixed exploratory models for absolute, development-only filing reactions."""
from collections import defaultdict, deque
from math import sqrt

import numpy as np

from .business_evaluation import infer, train

MODEL_NAMES = ('A', 'B', 'C', 'D', 'E')


def issuer_history(rows, target, policy):
    """A replay can update label history only after each label's actual maturity."""
    history = defaultdict(lambda: deque(maxlen=policy['maximum_count']))
    by_acceptance = sorted(range(len(rows)), key=lambda i: rows[i]['acceptance_at'])
    by_maturity = sorted(range(len(rows)), key=lambda i: rows[i]['maturity_at'])
    output = np.empty((len(rows), 3))
    cursor = 0
    latest_used = None
    for i in by_acceptance:
        current = rows[i]
        while cursor < len(rows):
            j = by_maturity[cursor]
            if rows[j]['maturity_at'] >= current['acceptance_at']:
                break
            history[rows[j]['cik']].append((rows[j]['maturity_at'], target[j]))
            cursor += 1
        cases = history[current['cik']]
        missing = len(cases) < policy['minimum_count']
        output[i] = (np.nan if missing else np.median([value for _, value in cases]), len(cases), missing)
        if cases and not missing:
            age = (current['acceptance_at'] - cases[-1][0]).total_seconds()
            latest_used = age if latest_used is None else min(age, latest_used)
    return output, latest_used


def chronological_folds(rows, quarters, policy):
    positions = np.array([r['target_index'] for r in rows])
    quarters = np.asarray(quarters)
    rows = np.array(rows, dtype=object)

    def prior_to(later):
        mask = positions + policy['embargo_sessions'] < positions[later].min()
        cutoff = min(r['acceptance_at'] for r in rows[later])
        return np.array([i for i in np.flatnonzero(mask) if rows[i]['maturity_at'] < cutoff], dtype=int)

    for quarter in policy['evaluation_quarters']:
        test = np.flatnonzero(quarters == quarter)
        if not len(test):
            raise ValueError(f'No validation events in {quarter}')
        prior = prior_to(test)
        last_index = positions[test].min() - policy['embargo_sessions'] - 1
        cal = prior[positions[prior] > last_index - policy['calibration_sessions']]
        if len(cal) < policy['minimum_calibration_rows']:
            raise ValueError(f'Insufficient earlier calibration data in {quarter}')
        fit = prior_to(cal)
        if len(fit) < policy['minimum_fit_rows']:
            raise ValueError(f'Insufficient earlier training data in {quarter}')
        yield quarter, fit, cal, test


def feature_matrix(rows, past, policy):
    columns = [name for names in policy['feature_groups'].values() for name in names]
    index = {name: i for i, name in enumerate(columns)}
    matrix = np.empty((len(rows), len(columns)))
    regimes = []
    for i, row in enumerate(rows):
        f = row['features']
        annual_vol = f['vol_market'] * sqrt(252)
        regime = int(np.searchsorted(policy['annualized_iwm_volatility_regimes'], annual_vol, side='right'))
        regimes.append(('low', 'middle', 'high')[regime])
        past_median, past_count, past_missing = past[i]
        values = {
            **f, 'log1p_volume': np.log1p(f['volume']), 'log1p_dollar_volume': np.log1p(f['dollar_volume']),
            'form_8k': row['form'] == '8-K', 'form_10k': row['form'] == '10-K',
            'after_close': row['time_bucket'] == 'after_close', 'non_session': row['time_bucket'] == 'non_session',
            'issuer_prior_median': past_median, 'issuer_prior_count': past_count, 'issuer_prior_missing': past_missing,
            'low_vol_regime': regime == 0, 'high_vol_regime': regime == 2,
        }
        matrix[i] = [values[name] for name in columns]
    core = [i for name, i in index.items() if name != 'issuer_prior_median']
    if not np.isfinite(matrix[:, core]).all():
        raise ValueError('A required pre-event feature is not finite')
    return matrix, columns, index, np.asarray(regimes)


def scale_on_training(raw, fit, columns):
    """Keep category flags and the capped history count intact during clipping."""
    train_values = raw[fit]
    medians = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.
                        for col in train_values.T])
    filled = np.where(np.isfinite(raw), raw, medians)
    low, high = np.quantile(filled[fit], [.01, .99], axis=0)
    categorical = {'form_8k', 'form_10k', 'after_close', 'non_session', 'issuer_prior_count',
                   'issuer_prior_missing', 'low_vol_regime', 'high_vol_regime'}
    for i, name in enumerate(columns):
        if name in categorical:
            low[i], high[i] = -np.inf, np.inf
    clipped = np.clip(filled, low, high)
    mean, std = clipped[fit].mean(axis=0), clipped[fit].std(axis=0)
    return (clipped - mean) / np.where(std > 1e-12, std, 1)


def empirical_quantiles(y, bins, forms, fit, test, policy):
    quantiles = policy['quantiles']
    pool = np.quantile(y[fit], quantiles)
    output = np.empty((len(test), len(quantiles)))
    fallback = defaultdict(int)
    for v in range(3):
        selected = fit[bins[fit] == v]
        estimate = np.quantile(y[selected], quantiles) if len(selected) >= policy['minimum_empirical_cell'] else pool
        for f in ('8-K', '10-Q', '10-K'):
            here = (bins[test] == v) & (forms[test] == f)
            cell = selected[forms[selected] == f]
            if len(cell) >= policy['minimum_empirical_cell']:
                output[here] = np.quantile(y[cell], quantiles)
                fallback['form_and_volatility'] += int(here.sum())
            else:
                output[here] = estimate
                fallback['volatility' if estimate is not pool else 'pooled'] += int(here.sum())
    return output, dict(fallback)


def inverse_target(prediction, floor):
    return np.maximum(np.exp(prediction) - floor, 0.)


def calibrated_intervals(point, residual, cal_bins, test_bins, policy, conditional=False):
    low, high = policy['quantiles'][::2]
    pooled = np.quantile(residual, [low, high])
    bounds = np.broadcast_to(pooled, (len(point), 2)).copy()
    support = {}
    if conditional:
        for v in range(3):
            cell = residual[cal_bins == v]
            condition = len(cell) >= policy['minimum_interval_cell']
            support[str(v)] = {'calibration_rows': len(cell), 'used_own_cell': condition}
            if condition:
                bounds[test_bins == v] = np.quantile(cell, [low, high])
    shifts = np.column_stack([np.minimum(bounds[:, 0], 0), np.zeros(len(point)), np.maximum(bounds[:, 1], 0)])
    return inverse_target(point[:, None] + shifts, policy['target_floor']), support


def permuted_group(matrix, columns, groups, rng):
    """Shuffle together within a calendar week so one-hot encodings stay intact."""
    values = matrix.copy()
    for group in groups:
        order = rng.permutation(group)
        values[np.ix_(group, columns)] = matrix[np.ix_(order, columns)]
    return values


def evaluate_models(rows, target, quarters, policy):
    past, minimum_age = issuer_history(rows, target, policy['issuer_history'])
    raw, columns, indices, regimes = feature_matrix(rows, past, policy)
    volatility = raw[:, indices['vol_excess']]
    forms = np.array([r['form'] for r in rows])
    linked_groups = {group: [indices[name] for name in names] for group, names in policy['feature_groups'].items()}
    floor = policy['target_floor']
    log_target = np.log(target + floor)
    predictions = np.full((len(rows), len(MODEL_NAMES), 3), np.nan)
    ablations = {key: np.full(len(rows), np.nan) for key in policy['ablations']}
    permutations = {name: {key: np.full(len(rows), np.nan) for key in linked_groups} for name in ('C', 'D')}
    tail = np.zeros(len(rows), dtype=bool)
    bins = np.full(len(rows), -1)
    rng = np.random.default_rng(policy['diagnostics']['seed'])
    summaries = []
    for quarter, fit, cal, test in chronological_folds(rows, quarters, policy):
        data = scale_on_training(raw, fit, columns)
        thresholds = np.quantile(volatility[fit], policy['volatility_bins'])
        fold_bins = np.searchsorted(thresholds, volatility, side='right')
        tail_threshold = np.quantile(target[fit], .9)
        bins[test] = fold_bins[test]
        tail[test] = target[test] >= tail_threshold
        predictions[test, 0] = volatility[test, None] * np.asarray(policy['normal_absolute_multipliers'])
        predictions[test, 1], fallback = empirical_quantiles(target, fold_bins, forms, fit, test, policy)
        week_groups = defaultdict(list)
        for j, i in enumerate(test):
            week_groups[rows[i]['decision_session'].isocalendar()[:2]].append(j)
        week_groups = list(week_groups.values())
        summary = {'quarter': quarter, 'fit_rows': len(fit), 'calibration_rows': len(cal), 'validation_rows': len(test),
                   'fit_issuers': len({rows[i]['cik'] for i in fit}),
                   'calibration_issuers': len({rows[i]['cik'] for i in cal}),
                   'validation_issuers': len({rows[i]['cik'] for i in test}),
                   'fit_last_maturity': max(rows[i]['maturity_at'] for i in fit),
                   'fit_last_session': max(rows[i]['decision_session'] for i in fit),
                   'calibration_first_acceptance': min(rows[i]['acceptance_at'] for i in cal),
                   'calibration_last_session': max(rows[i]['decision_session'] for i in cal),
                   'calibration_last_maturity': max(rows[i]['maturity_at'] for i in cal),
                   'validation_first_acceptance': min(rows[i]['acceptance_at'] for i in test),
                   'validation_first_session': min(rows[i]['decision_session'] for i in test),
                   'volatility_thresholds': thresholds.tolist(), 'tail_threshold': tail_threshold,
                   'empirical_baseline_fallbacks': fallback}
        for name, method, column in (('C', 'ridge', 2), ('D', 'xgboost', 3)):
            model, size = train(method, data[fit], log_target[fit], policy['fit'])
            point = infer(method, model, data[test])
            residual = log_target[cal] - infer(method, model, data[cal])
            predictions[test, column], _ = calibrated_intervals(point, residual, fold_bins[cal], fold_bins[test], policy)
            if name == 'C':
                summary['ridge_standardized_coefficients'] = dict(zip(columns, model['coefficients'], strict=True))
                predictions[test, 4], summary['conditional_interval_cells'] = calibrated_intervals(
                    point, residual, fold_bins[cal], fold_bins[test], policy, conditional=True)
            summary[f'{name}_model_bytes_in_memory'] = size
            raw_mae = abs(predictions[test, column, 1] - target[test])
            for group, js in linked_groups.items():
                error = np.zeros(len(test))
                draws = policy['diagnostics']['permutation_draws']
                for _ in range(draws):
                    changed = permuted_group(data[test], js, week_groups, rng)
                    error += abs(inverse_target(infer(method, model, changed), floor) - target[test])
                permutations[name][group][test] = error / draws - raw_mae
        for name, groups in policy['ablations'].items():
            js = [j for group in groups for j in linked_groups[group]]
            if name == 'without_missing_flag':
                js.remove(indices['issuer_prior_missing'])
            restricted = data[:, js]
            model, _ = train('ridge', restricted[fit], log_target[fit], policy['fit'])
            ablations[name][test] = inverse_target(infer('ridge', model, restricted[test]), floor)
        summaries.append(summary)
    test = np.flatnonzero(bins >= 0)
    if not np.isfinite(predictions[test]).all() or np.any(np.diff(predictions[test], axis=-1) < 0):
        raise ValueError('Invalid or crossed out-of-sample predictions')
    return {'test': test, 'predictions': predictions, 'ablations': ablations, 'permutations': permutations,
            'tail': tail, 'bins': bins, 'regimes': regimes, 'folds': summaries, 'history_counts': past[:, 1].astype(int),
            'minimum_used_history_age_seconds': minimum_age}
