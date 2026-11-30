"""Fixed probability estimators and matched evaluation for 20-session path risk."""
import numpy as np

from .filing_reaction_diagnostics import intervals
from .regimes import ranks

ARMS = ('unconditional', 'volatility_deciles', 'volatility_logistic', 'path_risk_logistic')
FULL_FEATURES = ('log_volatility_20', 'market_volatility', 'downside_to_total_volatility', 'mean_log_range_20',
                 'drawdown_60', 'residual_shock_5', 'relative_momentum_60_skip5', 'log_volume_5_over_20',
                 'log_median_dollar_volume', 'vwap_displacement', 'vwap_missing')


def design(rows):
    def finite(value):
        return np.nan if value is None else value

    matrix = []
    for r in rows:
        vol = r['log_volatility_20']
        vwap = finite(r['vwap_displacement'])
        matrix.append((vol, r['market_volatility'], finite(r['downside_20']) / np.exp(vol),
                       finite(r['mean_log_range_20']), r['drawdown_60'], r['residual_shock_5'],
                       r['relative_momentum_60_skip5'], r['log_volume_5_over_20'],
                       np.log(r['median_dollar_volume']), vwap, float(not np.isfinite(vwap))))
    return np.asarray(matrix, dtype=float)


def preprocess(train, test):
    q = np.nanquantile(train, [.25, .5, .75], axis=0)
    center = np.nan_to_num(q[1], nan=0.)
    scale = q[2] - q[0]
    scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.

    def transform(values):
        scaled = (values - center) / scale
        return np.column_stack([np.ones(len(values)), np.clip(np.nan_to_num(scaled, nan=0.), -5., 5.)])

    return transform(train), transform(test), center, scale


def logistic_probability(train, y, test, l2):
    x, z, center, scale = preprocess(train, test)
    beta = np.zeros(x.shape[1])
    penalty = np.full(len(beta), l2)
    penalty[0] = 0.

    def objective(coef):
        linear = x @ coef
        return np.mean(np.logaddexp(0., linear) - y * linear) + .5 * np.dot(penalty, coef**2)

    for step in range(40):
        probability = expit(x @ beta)
        gradient = x.T @ (probability - y) / len(x) + penalty * beta
        if np.linalg.norm(gradient, ord=np.inf) < 1e-9:
            return expit(z @ beta), {'coefficients': beta.tolist(), 'train_medians': center.tolist(),
                                    'train_iqrs_or_one': scale.tolist(), 'solver_steps': step}
        hessian = x.T @ ((probability * (1-probability))[:, None] * x) / len(x) + np.diag(penalty)
        delta = np.linalg.solve(hessian, gradient)
        previous = objective(beta)
        for shrink in range(12):
            proposal = beta - delta / 2**shrink
            if objective(proposal) < previous + 1e-14:
                beta = proposal
                break
        else:
            break
    raise ValueError('The predeclared logistic optimizer did not converge')


def expit(value):
    return 1 / (1 + np.exp(-np.clip(value, -40., 40.)))


def predict(train, y, test, policy):
    prior = (y.sum() + .5) / (len(y) + 1)
    bins = policy['volatility_empirical_bins']
    edges = np.quantile(train[:, 0], np.arange(1, bins)/bins)
    train_groups = np.searchsorted(edges, train[:, 0], side='right')
    test_groups = np.searchsorted(edges, test[:, 0], side='right')
    n = np.bincount(train_groups, minlength=bins)
    breaches = np.bincount(train_groups, weights=y, minlength=bins)
    shrink = policy['volatility_prior_strength']
    rate = (breaches + shrink * prior) / (n + shrink)
    vol_model, vol_fit = logistic_probability(train[:, :2], y, test[:, :2], policy['logistic_l2'])
    full_model, full_fit = logistic_probability(train, y, test, policy['logistic_l2'])
    return np.column_stack([np.full(len(test), prior), rate[test_groups], vol_model, full_model]), {
        'prior': prior, 'volatility_edges': edges.tolist(), 'volatility_group_n': n.tolist(),
        'volatility_group_breaches': breaches.tolist(), 'volatility_logistic': vol_fit, 'path_risk_logistic': full_fit}


def discrimination(y, p):
    events = y.sum()
    controls = len(y) - events
    if not events or not controls:
        return {'auc': None, 'average_precision': None}
    auc = (ranks(p)[y == 1].sum() - events*(events-1)/2)/(events*controls)
    order = np.argsort(-p, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(p[order])), len(y)-1]
    tp = np.cumsum(y[order])[ends]
    ap = (np.diff(np.r_[0, tp]) * tp/(ends+1)).sum()/events
    return {'auc': float(auc), 'average_precision': float(ap)}


def density(y, p, dates):
    error = (p-y)**2
    clipped = np.clip(p, 1e-8, 1-1e-8)
    _, inv, n = np.unique(dates, return_inverse=True, return_counts=True)
    return {'brier': float(error.mean()), 'date_balanced_brier': float((np.bincount(inv, weights=error)/n).mean()),
            'log_loss': float((-y*np.log(clipped)-(1-y)*np.log1p(-clipped)).mean()),
            'mean_forecast': float(p.mean()), 'breach_rate': float(y.mean()),
            'forecast_std': float(p.std()), **discrimination(y, p)}


def evaluate(y, predictions, rows, policy):
    dates = np.array([r['t'] for r in rows])
    issuers = np.unique([r['cik'] for r in rows], return_inverse=True)[1]
    losses = (predictions-y[:, None])**2
    gain = losses[:, :3] - losses[:, -1, None]
    outputs = {arm: density(y, p, dates) for arm, p in zip(ARMS, predictions.T, strict=True)}
    for arm, p in zip(ARMS, predictions.T, strict=True):
        edges = np.array(policy['calibration_edges'])
        groups = np.searchsorted(edges, p, side='right')
        bins = []
        for j in range(len(edges)+1):
            m = groups == j
            n = int(m.sum())
            if n:
                pmean, observed = float(p[m].mean()), float(y[m].mean())
                blocks = dates[m]//42
                band = (intervals([y[m]-p[m]], issuers[m], blocks, policy['bootstrap_draws'], policy['seed'])[0]
                        if arm == ARMS[-1] and len(np.unique(blocks)) >= 5 else None)
                bins.append({'bin': j, 'rows': n, 'weeks': len(np.unique(dates[m])), 'blocks_42': len(np.unique(blocks)),
                             'mean_forecast': pmean, 'observed': observed, 'observed_minus_forecast_42_range': band})
        outputs[arm]['calibration'] = bins
        outputs[arm]['weighted_absolute_calibration_error'] = sum(
            b['rows'] * abs(b['mean_forecast']-b['observed']) for b in bins)/len(y)

    paired = {arm: {'gain': float(gain[:, j].mean()), 'relative_gain': float(gain[:, j].mean()/losses[:, j].mean())}
              for j, arm in enumerate(ARMS[:-1])}
    for block in policy['bootstrap_calendar_blocks']:
        ranges = intervals(gain.T, issuers, dates//block, policy['bootstrap_draws'], policy['seed']+block)
        for arm, band in zip(ARMS[:-1], ranges, strict=True):
            paired[arm][f'range_{block}'] = band

    per_group = {}

    def summarize_group(name, m, uncertainty=False):
        n = int(sum(m))
        if not n:
            return
        d, i = dates[m], issuers[m]
        blocks = len(np.unique(d//42))
        summary = {'rows': n, 'weeks': len(np.unique(d)), 'issuers': len(np.unique(i)), 'blocks_42': blocks,
                   'breaches': int(y[m].sum()), 'arm_brier': dict(zip(ARMS, losses[m].mean(axis=0).tolist(), strict=True)),
                   'full_mean_probability': float(predictions[m, -1].mean()),
                   'gain_vs_empirical_vol': float(gain[m, 1].mean()), 'gain_vs_logistic_vol': float(gain[m, 2].mean())}
        if uncertainty and blocks >= 5:
            summary['paired_ranges_42_empirical_and_logistic_vol'] = intervals(
                gain[m, 1:].T, i, d//42, policy['bootstrap_draws'], policy['seed'])
        per_group[name] = summary

    years = np.array([r['state'].year for r in rows])
    liquidity = np.array([r['median_dollar_volume'] for r in rows])
    market = np.array([r['market_volatility'] for r in rows])
    for year in np.unique(years):
        summarize_group(f'year_{year}', years == year, True)
        summarize_group(f'omit_year_{year}', years != year, True)
    for name, values, edges in [('liquidity', liquidity, policy['dollar_liquidity_edges']),
                                ('iwm_vol', market, policy['market_volatility_edges'])]:
        group = np.searchsorted(edges, values, side='right')
        for j, label in enumerate(('low', 'medium', 'high')):
            summarize_group(f'{name}_{label}', group == j, True)
    semesters = np.array([r['fold'] for r in rows])
    for sem in np.unique(semesters):
        summarize_group(f'fold_{sem}', semesters == sem)
    n_positive = sum(s['gain_vs_empirical_vol'] > 0 and s['gain_vs_logistic_vol'] > 0
                     for name, s in per_group.items() if name.startswith('fold_'))
    passed = all(paired[a]['gain'] >= policy['min_absolute_brier_gain']
                 and paired[a]['relative_gain'] >= policy['min_relative_brier_gain']
                 and all(paired[a][f'range_{b}'][0] > 0 for b in policy['bootstrap_calendar_blocks'])
                 for a in ARMS[1:-1]) and n_positive >= policy['min_positive_semesters_vs_both_volatility_baselines']
    return {'model_scores': outputs, 'paired_brier': paired, 'groups': per_group,
            'positive_semesters_both_volatility_baselines': n_positive, 'progression_threshold_met': passed}
