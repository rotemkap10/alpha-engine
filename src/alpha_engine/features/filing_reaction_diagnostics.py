"""Paired magnitude, distribution and dependence diagnostics for Phase 24B."""
from collections import defaultdict

import numpy as np

from .filing_reaction_learning import MODEL_NAMES

BP = 10_000


def cluster_index(rows, block_sessions):
    issuers = np.unique([r['cik'] for r in rows], return_inverse=True)[1]
    dates = np.array([r['target_index'] for r in rows])
    blocks = np.unique(dates // block_sessions, return_inverse=True)[1]
    return issuers, blocks, dates


def intervals(values, issuers, blocks, draws, seed):
    """Reweight both crossed clusters in batches, retaining common paired weights."""
    active_issuers = np.unique(issuers, return_inverse=True)[1]
    active_blocks = np.unique(blocks, return_inverse=True)[1]
    values = np.column_stack(values)
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, draws, 40):
        n = min(40, draws - start)
        weights = rng.exponential(size=(n, active_issuers.max() + 1))[:, active_issuers]
        weights *= rng.exponential(size=(n, active_blocks.max() + 1))[:, active_blocks]
        estimates.append(weights @ values / weights.sum(axis=1, keepdims=True))
    return np.quantile(np.concatenate(estimates), [.025, .975], axis=0).T.tolist()


def quantiles(values):
    return dict(zip(('50', '90', '95', '99', '100'), (np.quantile(values, [.5, .9, .95, .99, 1.]) * BP).tolist(), strict=True))


def mean(values):
    return float(np.mean(values))


def pinball(error, q):
    return np.maximum(q * error, (q - 1) * error)


def score(y, predictions, dates, qs):
    error = y[:, None] - predictions
    loss = abs(error[:, 1])
    sessions, index, n = np.unique(dates, return_inverse=True, return_counts=True)
    bins = np.bincount(index, weights=loss) / n
    return {
        'mae_bp': mean(loss) * BP, 'decision_date_balanced_mae_bp': mean(bins) * BP,
        'quantile_pinball_bp': dict(zip(map(str, qs), (pinball(error, qs).mean(axis=0) * BP).tolist(), strict=True)),
        'empirical_quantile_cdf': dict(zip(map(str, qs), (error <= 0).mean(axis=0).tolist(), strict=True)),
        'coverage': mean((error[:, 0] >= 0) & (error[:, 2] <= 0)),
        'below_interval': mean(error[:, 0] < 0), 'above_interval': mean(error[:, 2] > 0),
        'mean_width_bp': mean(predictions[:, 2] - predictions[:, 0]) * BP,
        'mean_target_minus_forecast_bp': mean(error[:, 1]) * BP, 'absolute_error_percentiles_bp': quantiles(loss),
    }


def correlation(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def dependence(residuals, dates, issuers):
    unique, idx, counts = np.unique(dates, return_inverse=True, return_counts=True)
    per_day = np.bincount(idx, weights=residuals) / counts
    adjacent = np.flatnonzero(np.diff(unique) == 1)
    per_issuer = defaultdict(list)
    for j, issuer in enumerate(issuers):
        per_issuer[issuer].append(j)
    first, second = [], []
    for group in per_issuer.values():
        ordered = sorted(group, key=lambda j: dates[j])
        first.extend(ordered[:-1])
        second.extend(ordered[1:])
    return {
        'calendar_lag1_mean_residual_correlation': correlation(per_day[adjacent], per_day[adjacent + 1]),
        'calendar_adjacent_session_pairs': len(adjacent),
        'issuer_consecutive_event_residual_correlation': correlation(residuals[first], residuals[second]),
        'issuer_consecutive_pairs': len(first),
        'issuer_mean_residual_bp': mean(np.bincount(issuers, weights=residuals) / np.bincount(issuers)) * BP,
    }


def summarize(rows, target, result, policy):
    test = result['test']
    events = [rows[i] for i in test]
    y = target[test]
    preds = result['predictions'][test]
    error = y[:, None] - preds[:, :, 1]
    loss = abs(error)
    covered = (y[:, None] >= preds[:, :, 0]) & (y[:, None] <= preds[:, :, 2])
    qs = np.asarray(policy['quantiles'])
    options = policy['diagnostics']
    issuers, blocks, dates = cluster_index(events, options['calendar_block_sessions'])
    pairs = [(MODEL_NAMES.index(a), MODEL_NAMES.index(b)) for a, b in options['comparison_pairs']]
    _, date_index, date_counts = np.unique(dates, return_inverse=True, return_counts=True)

    def assess_bands(values, mask):
        return intervals(values, issuers[mask], blocks[mask], options['bootstrap_draws'], options['seed'])

    def comparison(mask):
        delta = [(loss[mask, a] - loss[mask, b]) * BP for a, b in pairs]
        bands = assess_bands(delta, mask)
        return {
            f'{MODEL_NAMES[b]}_vs_{MODEL_NAMES[a]}': {
                'mae_gain_bp': mean(change), 'relative_mae_gain': mean(change) / (mean(loss[mask, a]) * BP),
                'crossed_cluster_95pct_bp': band,
                'episode_iid_standard_error_bp': float(np.std(change, ddof=1) / np.sqrt(len(change))) if len(change) > 1 else None,
            } for (a, b), change, band in zip(pairs, delta, bands, strict=True)
        }

    def group(mask):
        if not np.any(mask):
            return {'rows': 0}
        weights = 1 / date_counts[date_index]
        if not mask.all():
            _, inverse, n = np.unique(dates[mask], return_inverse=True, return_counts=True)
            weights = 1 / n[inverse]
        else:
            weights = weights[mask]
        return {
            'rows': int(mask.sum()), 'issuers': len(np.unique(issuers[mask])),
            'sessions': len(np.unique(dates[mask])), 'blocks': len(np.unique(blocks[mask])),
            'actual_percentiles_bp': quantiles(y[mask]),
            'mae_bp': dict(zip(MODEL_NAMES, (loss[mask].mean(axis=0) * BP).tolist(), strict=True)),
            'date_balanced_mae_bp': dict(zip(MODEL_NAMES, (np.average(loss[mask], axis=0, weights=weights) * BP).tolist(), strict=True)),
            'coverage': dict(zip(MODEL_NAMES, covered[mask].mean(axis=0).tolist(), strict=True)),
            'comparison': comparison(mask),
        }

    all_rows = np.ones(len(test), dtype=bool)
    bands = assess_bands([col.astype(float) for col in covered.T], all_rows)
    overview = group(all_rows)
    overview['model'] = {name: {
        **score(y, preds[:, i], dates, qs), 'coverage_crossed_cluster_95pct': bounds,
        'dependence': dependence(error[:, i], dates, issuers),
    } for i, (name, bounds) in enumerate(zip(MODEL_NAMES, bands, strict=True))}
    overview['tail_sum_of_magnitudes_share'] = float(y[result['tail'][test]].sum() / y.sum())
    overview['tail_sum_of_absolute_error_share'] = dict(zip(MODEL_NAMES, (
        loss[result['tail'][test]].sum(axis=0) / loss.sum(axis=0)).tolist(), strict=True))

    conditional_gain = ((pinball(y[:, None] - preds[:, 2, :], qs) - pinball(y[:, None] - preds[:, 4, :], qs)) * BP)[:, ::2]
    e_minus_c = covered[:, 4].astype(float) - covered[:, 2].astype(float)
    interval_changes = [conditional_gain[:, 0], conditional_gain[:, 1], e_minus_c]
    distribution = dict(zip(('E_vs_C_low_pinball_gain_bp', 'E_vs_C_high_pinball_gain_bp', 'E_minus_C_coverage'), [
        {'estimate': mean(value), 'crossed_cluster_95pct': band}
        for value, band in zip(interval_changes, assess_bands(interval_changes, all_rows), strict=True)
    ], strict=True))

    ablation_diffs = [(abs(result['ablations'][name][test] - y) - loss[:, 2]) * BP for name in result['ablations']]
    ablation = {
        name: {'mae_increase_without_feature_bp': mean(diff), 'crossed_cluster_95pct_bp': band}
        for name, diff, band in zip(result['ablations'], ablation_diffs, assess_bands(ablation_diffs, all_rows), strict=True)
    }
    permutation = {}
    for name, info in result['permutations'].items():
        diffs = [diff[test] * BP for diff in info.values()]
        permutation[name] = {
            feature: {'mae_increase_on_shuffle_bp': mean(diff), 'crossed_cluster_95pct_bp': band}
            for feature, diff, band in zip(info, diffs, assess_bands(diffs, all_rows), strict=True)
        }

    vol = result['bins'][test]
    forms = np.array([r['form'] for r in events])
    cross = {}
    for tier in range(3):
        for form in ('earnings-8-K', 'periodic'):
            mask = (vol == tier) & ((forms == '8-K') == (form == 'earnings-8-K'))
            subset = group(mask)
            if mask.any():
                diff = (preds[mask, 3, 1] - preds[mask, 2, 1]) * BP
                subset.update({'predicted_D_minus_C_bp': mean(diff),
                               'predicted_D_minus_C_crossed_cluster_95pct_bp': assess_bands([diff], mask)[0]})
            cross[f'{tier}:{form}'] = subset

    def clock_summary(row):
        d = row['decision_session']
        return f'{d.year}Q{(d.month - 1) // 3 + 1}'

    quarters = np.array([clock_summary(r) for r in events])
    missing = result['history_counts'][test] < policy['issuer_history']['minimum_count']
    return {
        'overall': overview,
        'by_quarter': {q: group(quarters == q) for q in policy['evaluation_quarters']},
        'by_annualized_market_regime': {k: group(result['regimes'][test] == k) for k in ('low', 'middle', 'high')},
        'by_form': {k: group(forms == k) for k in ('8-K', '10-Q', '10-K')},
        'by_prior_history_availability': {'missing': group(missing), 'covered': group(~missing)},
        'by_frozen_actual_tail': {'tail': group(result['tail'][test]), 'body': group(~result['tail'][test])},
        'calibration_comparison': distribution, 'ridge_ablations': ablation,
        'out_of_sample_permutation': permutation, 'nonlinear_interaction': cross,
    }
