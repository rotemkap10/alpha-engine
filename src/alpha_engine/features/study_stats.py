"""Development-only associations with joint date-block and issuer resampling."""

from collections import Counter
from dataclasses import dataclass
from datetime import date
from itertools import combinations

import numpy as np

from alpha_engine.features.regimes import ranks


@dataclass
class Effect:
    daily: np.ndarray
    session: np.ndarray
    issuer: np.ndarray
    contribution: np.ndarray
    event_count: np.ndarray


def finite_correlation(x, y, *, rank=False):
    if len(x) < 2:
        return None
    if rank:
        x, y = ranks(x), ranks(y)
    a, b = x - x.mean(), y - y.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(np.dot(a, b) / scale, -1, 1)) if scale else None


def day_groups(sessions, mask):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return
    boundaries = np.r_[0, np.flatnonzero(np.diff(sessions[indices]) != 0) + 1, len(indices)]
    for left, right in zip(boundaries, boundaries[1:]):
        yield int(sessions[indices[left]]), indices[left:right]


def build_effect(sessions, issuers, calendar_size, eligible, daily_function):
    scores = np.full(calendar_size, np.nan)
    counts = np.zeros(calendar_size, dtype=int)
    ids, influence = [], []
    for day, ix in day_groups(sessions, eligible):
        result = daily_function(ix)
        if result is None:
            continue
        score, delta = result
        scores[day], counts[day] = score, len(ix)
        ids.append(ix)
        influence.append(delta)
    flat = np.concatenate(ids) if ids else np.array([], dtype=int)
    return Effect(scores, sessions[flat], issuers[flat], np.concatenate(influence) if influence else np.array([]), counts)


def ic_effect(x, y, sessions, issuers, size, minimum):
    def score(ix):
        if len(ix) < minimum:
            return None
        xr, yr = ranks(x[ix]), ranks(y[ix])
        xr -= xr.mean()
        yr -= yr.mean()
        sx, sy = xr.std(), yr.std()
        if not sx or not sy:
            return None
        a, b = xr / sx, yr / sy
        corr = float(np.mean(a * b))
        influence = (a * b - .5 * corr * (a*a + b*b)) / len(ix)
        return corr, influence
    return build_effect(sessions, issuers, size, np.isfinite(x) & np.isfinite(y), score)


class BlockInference:
    """Calendar blocks preserve clusters in time. An issuer multiplier spans all its dates."""

    def __init__(self, protocol, development, issuer_count):
        self.protocol = protocol
        self.development = development
        self.issuer_count = issuer_count
        self.draws = protocol["block_bootstrap_replicates"]
        self.samples = {}

    def weights(self, length):
        if length not in self.samples:
            rng = np.random.default_rng(self.protocol["bootstrap_seed"] + length)
            n = len(self.development)
            count = (n + length - 1) // length
            start = rng.integers(0, n, size=(self.draws, count))
            bins = (start[..., None] + np.arange(length)) % n
            weights = np.zeros((self.draws, n), dtype=np.int16)
            np.add.at(weights, (np.arange(self.draws)[:, None], bins.reshape(self.draws, -1)[:, :n]), 1)
            full = np.zeros((self.draws, self.development[-1] + 1), dtype=np.int16)
            full[:, self.development] = weights
            issuer_weights = rng.poisson(1, size=(self.draws, self.issuer_count)).astype(np.int8) - 1
            self.samples[length] = full, issuer_weights
        return self.samples[length]

    def summarize(self, effect, selection, length, comparator=None):
        groups = [selection & np.isfinite(effect.daily)]
        if comparator is not None:
            groups.append(comparator & np.isfinite(effect.daily))
        information = []
        for group in groups:
            event_ix = group[effect.session]
            dates = np.flatnonzero(group)
            issuer_count = len(np.unique(effect.issuer[event_ix]))
            information.append({"dates": len(dates), "issuers": issuer_count, "events": int(effect.event_count[group].sum()),
                                "horizon_blocks": len(np.unique(dates // length)),
                                "mean": float(effect.daily[group].mean()) if len(dates) else None})
        estimate = information[0]["mean"]
        if comparator is not None:
            estimate = (estimate - information[1]["mean"]
                        if estimate is not None and information[1]["mean"] is not None else None)
        summary = {"effect": estimate, "samples": information, "block_sessions": length,
                   "interval_95": None, "nominal_p": None, "effective_bootstrap_draws": 0}
        if estimate is None or any(group["dates"] < self.protocol["minimum_inference_dates"]
                                   or group["issuers"] < self.protocol["minimum_inference_issuers"]
                                   or group["horizon_blocks"] < self.protocol["minimum_inference_horizon_blocks"]
                                   for group in information):
            summary["limited_sample"] = True
            return summary
        time_weights, issuer_weights = self.weights(length)
        bootstrap = []
        for group in groups:
            ix = group[effect.session]
            event_sessions = effect.session[ix]
            event_issuers = effect.issuer[ix]
            influence = effect.contribution[ix]
            day_samples = time_weights[:, group].astype(np.float64)
            numerator = day_samples @ effect.daily[group]
            denominator = day_samples.sum(axis=1)
            for start in range(0, self.draws, 48):
                stop = min(start + 48, self.draws)
                weighted = time_weights[start:stop, event_sessions] * issuer_weights[start:stop, event_issuers]
                numerator[start:stop] += weighted @ influence
            with np.errstate(invalid="ignore", divide="ignore"):
                bootstrap.append(numerator / denominator)
        draws = bootstrap[0] if len(bootstrap) == 1 else bootstrap[0] - bootstrap[1]
        draws = draws[np.isfinite(draws)]
        if len(draws) < .9 * self.draws:
            summary["limited_sample"] = True
            return summary
        summary.update(interval_95=np.quantile(draws, (.025, .975)).tolist(),
                       nominal_p=float((1 + np.count_nonzero(np.abs(draws - estimate) >= abs(estimate))) / (1 + len(draws))),
                       effective_bootstrap_draws=len(draws), limited_sample=False)
        return summary


def holm(pvalues):
    """Preserve the preregistered family size when a contrast cannot be estimated."""
    ordered = sorted(pvalues, key=lambda k: 1 if pvalues[k] is None else pvalues[k])
    adjusted, running = {}, 0.0
    for position, key in enumerate(ordered):
        p = pvalues[key]
        running = max(running, (len(ordered) - position) * (1 if p is None else p))
        adjusted[key] = min(1, running) if p is not None else None
    return adjusted


def distribution(values):
    good = values[np.isfinite(values)]
    n = len(good)
    return {"valid": n, "missing": len(values) - n, "p01_p25_p50_p75_p99":
            np.quantile(good, (.01, .25, .5, .75, .99)).tolist() if n else None}


def feature_structure(values, development, features, sessions):
    columns = {name: values[name][development] for name in features}
    correlations = []
    for a, b in combinations(features, 2):
        x, y = columns[a], columns[b]
        pair = np.isfinite(x) & np.isfinite(y)
        n = int(pair.sum())
        correlations.append({"a": a, "b": b, "events": n,
                             "pearson": finite_correlation(x[pair], y[pair]) if n >= 30 else None,
                             "spearman": finite_correlation(x[pair], y[pair], rank=True) if n >= 30 else None})
    redundancy = sorted((r for r in correlations if r["spearman"] is not None and abs(r["spearman"]) >= .8),
                        key=lambda r: -abs(r["spearman"]))
    panels = {
        "company_core": ("sue", "revenue_yoy_growth", "simple_return_20", "vendor_relative_volume_20",
                         "return_zscore_20", "realized_volatility_20", "beta_iwm_60"),
        "company_expanded": ("sue", "revenue_yoy_growth", "revenue_surprise", "earnings_acceleration",
                             "operating_margin_yoy_change", "net_margin_yoy_change", "simple_return_20",
                             "simple_return_60", "relative_return_iwm_20", "vendor_relative_volume_20",
                             "return_zscore_20", "realized_volatility_20", "beta_iwm_60"),
        "market_context": ("spy_momentum_20", "iwm_momentum_20", "spy_realized_volatility_20",
                           "spy_distance_to_sma_200", "spy_drawdown_from_252_high", "survivor_cohort_advancing_share",
                           "survivor_cohort_return_dispersion"),
    }
    vif = {}
    for name, members in panels.items():
        matrix = np.column_stack([columns[key] for key in members])
        if name == "market_context":
            # Shared market inputs enter this panel once per decision session.
            development_sessions = sessions[development]
            once = np.r_[True, np.diff(development_sessions) != 0] if len(development_sessions) else []
            matrix = matrix[once]
        finite = matrix[np.isfinite(matrix).all(axis=1)]
        row = {"rows": len(finite), "feature_count": len(members), "rank": None, "condition_number": None,
               "vif": dict.fromkeys(members)}
        if len(finite) >= max(30, len(members) * 3):
            center = finite - finite.mean(axis=0)
            sd = center.std(axis=0)
            unit = center / np.where(sd > 0, sd, 1)
            rank = np.linalg.matrix_rank(unit)
            row["rank"] = int(rank)
            if rank == len(members):
                row["condition_number"] = float(np.linalg.cond(unit))
                row["vif"] = dict(zip(members, np.diag(np.linalg.inv(unit.T @ unit / len(unit))).tolist()))
        vif[name] = row
    return {"distributions": {name: distribution(column) for name, column in columns.items()},
            "pairwise_correlations": correlations, "high_spearman_pairs": redundancy, "vif": vif}


def quantile_curves(x, y, sessions, issuers, size, dev_mask, minimum):
    daily_means = []
    daily_counts = []

    def score(ix):
        if len(ix) < minimum:
            return None
        bins = np.minimum((ranks(x[ix]) * 5 / len(ix)).astype(int), 4)
        counts = np.bincount(bins, minlength=5)
        if not np.all(counts):
            return None
        means = np.bincount(bins, weights=y[ix], minlength=5) / counts
        daily_means.append(means)
        daily_counts.append(counts)
        gradients = np.array([-1, 0, 0, 0, 1])
        influence = gradients[bins] * (y[ix] - means[bins]) / counts[bins]
        return float(means[-1] - means[0]), influence

    result = build_effect(sessions, issuers, size, dev_mask & np.isfinite(x) & np.isfinite(y), score)
    if not daily_means:
        return result, {"dates": 0, "mean_returns": None, "events_per_bin": None, "tail_mid_curvature": None}
    means = np.mean(daily_means, axis=0)
    return result, {"dates": len(daily_means), "mean_returns": means.tolist(),
                    "events_per_bin": np.sum(daily_counts, axis=0).tolist(),
                    "tail_mid_curvature": float((means[0] + means[-1]) / 2 - means[2])}


def interaction_effect(x, modifier, y, sessions, issuers, size, threshold_x, threshold_b, kind, minimum):
    def score(ix):
        if len(ix) < minimum * (4 if kind == "company" else 2):
            return None
        high_x = x[ix] > threshold_x
        high_b = modifier[ix] > threshold_b
        cells = high_x.astype(int)
        weights = np.array([-1, 1])
        if kind == "company":
            cells = cells + 2 * high_b
            weights = np.array([1, -1, -1, 1])
        counts = np.bincount(cells, minlength=len(weights))
        if np.any(counts < minimum):
            return None
        means = np.bincount(cells, weights=y[ix], minlength=len(weights)) / counts
        return float(weights @ means), weights[cells] * (y[ix] - means[cells]) / counts[cells]
    return build_effect(sessions, issuers, size, np.isfinite(x) & np.isfinite(modifier) & np.isfinite(y), score)


def daily_context(values, sessions, size, primary, development, names):
    selected = np.flatnonzero(np.isfinite(primary))
    sums = np.bincount(sessions[selected], weights=primary[selected], minlength=size)
    counts = np.bincount(sessions[selected], minlength=size)
    returns = np.full(size, np.nan)
    np.divide(sums, counts, where=counts > 0, out=returns)
    result = {}
    for name in names:
        context = np.full(size, np.nan)
        context[sessions] = values[name]
        train = context[~development & np.isfinite(context)]
        valid = development & np.isfinite(context) & np.isfinite(returns)
        n = int(valid.sum())
        bins = None
        if len(train) >= 50 and n >= 30:
            thresholds = np.quantile(train, (.2, .4, .6, .8))
            ids = np.searchsorted(thresholds, context[valid], side="right")
            bins = [{"dates": int(np.count_nonzero(ids == b)),
                     "mean_daily_event_return": float(returns[valid][ids == b].mean()) if np.any(ids == b) else None}
                    for b in range(5)]
        result[name] = {"dates": n, "events": int(counts[valid].sum()),
                        "pearson": finite_correlation(context[valid], returns[valid]) if n >= 30 else None,
                        "spearman": finite_correlation(context[valid], returns[valid], rank=True) if n >= 30 else None,
                        "train_calibrated_quintiles": bins}
    return result


def regime_selections(values, sessions, dates, development, table, horizon, protocol):
    regime = np.full(len(dates), "unclassified", dtype=object)
    regime[sessions] = table["context_regime"].to_pylist()
    decline = np.full(len(dates), np.nan)
    decline[sessions] = values["spy_drawdown_from_252_high"]
    split = {"positive_trend": np.char.startswith(regime.astype(str), "above"),
             "negative_trend": np.char.startswith(regime.astype(str), "below"),
             "high_volatility": np.char.endswith(regime.astype(str), "high_vol"),
             "lower_volatility": np.char.endswith(regime.astype(str), "normal_vol"),
             "drawdown_10pct_or_more": decline <= protocol["drawdown_threshold"],
             "drawdown_less_than_10pct": decline > protocol["drawdown_threshold"],
             **{key: regime == key for key in ("above_trend.normal_vol", "above_trend.high_vol",
                                               "below_trend.normal_vol", "below_trend.high_vol")}}
    prohibited = np.zeros(len(dates), dtype=bool)
    last = np.minimum(np.arange(len(dates)) + protocol["entry_delay_sessions"] + horizon, len(dates)-1)
    for episode, (start_str, end_str) in protocol["episodes"].items():
        start, end = map(date.fromisoformat, (start_str, end_str))
        overlaps = (dates < end) & (dates[last] >= start)
        split[f"inside_{episode}"] = (start <= dates) & (dates < end)
        split[f"exclude_{episode}"] = ~overlaps
        prohibited |= overlaps
    split["exclude_all_exceptional_windows"] = ~prohibited
    return {name: mask & development for name, mask in split.items()}


def analyze(table, protocol, days, folds, company, context):
    dates = np.asarray(days)
    positions = {day: i for i, day in enumerate(days)}
    sessions = np.array([positions[day] for day in table["decision_session"].to_pylist()])
    issuer_ids, issuers = np.unique(table["cik"].to_numpy(), return_inverse=True)
    size = len(dates)
    development = dates >= date.fromisoformat(protocol["inspected_development_start"])
    event_dev = development[sessions]
    inference = BlockInference(protocol, np.flatnonzero(development), len(issuer_ids))
    minimum = protocol["minimum_ic_events_per_date"]
    h_primary = protocol["primary_horizon"]
    values = {name: table[name].to_numpy().astype(float) for name in (*company, *context)}
    available = {h: {benchmark: table[f"{benchmark}_excess_return_{h}"].to_numpy().astype(float)
                     for benchmark in ("iwm", "spy")} for h in protocol["horizons"]}
    fold_coverage, sue_horizons, labels, matched_benchmark_levels = {}, {}, {}, {}
    for h in protocol["horizons"]:
        fold_coverage[h] = []
        train_masks = table[f"train_fold_mask_{h}"].to_numpy()
        validation_masks = table[f"validation_fold_mask_{h}"].to_numpy()
        for fold in folds:
            bit = 1 << fold["fold_id"]
            train, val = (train_masks & bit) != 0, (validation_masks & bit) != 0
            fold_coverage[h].append({"fold_id": fold["fold_id"], "training_events": int(train.sum()),
                                     "validation_events": int(val.sum()), "training_issuers": len(np.unique(issuers[train])),
                                     "validation_issuers": len(np.unique(issuers[val]))})
        sue_horizons[h], labels[h] = {}, {}
        for benchmark in ("iwm", "spy"):
            y = available[h][benchmark]
            codes = np.array(table[f"{benchmark}_status_{h}"].to_pylist())
            valid = np.isfinite(y)
            labels[h][benchmark] = {"all_pre_holdout": dict(Counter(codes)),
                                    "development": dict(Counter(codes[event_dev])),
                                    "development_eligible_issuers": len(np.unique(issuers[valid & event_dev])),
                                    "development_eligible_dates": len(np.unique(sessions[valid & event_dev]))}
            effect = ic_effect(values["sue"], y, sessions, issuers, size, minimum)
            block = max(30, h)
            summary = inference.summarize(effect, development, block)
            summary["paired_development_events"] = int((event_dev & valid & np.isfinite(values["sue"])).sum())
            if h == h_primary and benchmark == "iwm":
                summary["longer_block_sensitivity"] = inference.summarize(effect, development, block * 2)
            sue_horizons[h][benchmark] = summary

        matched = event_dev & np.isfinite(available[h]["iwm"]) & np.isfinite(available[h]["spy"])
        levels = {name: [] for name in ("iwm", "spy")}
        for _, ix in day_groups(sessions, matched):
            for benchmark in levels:
                levels[benchmark].append(float(available[h][benchmark][ix].mean()))
        matched_benchmark_levels[h] = {"matched_events": int(matched.sum()), "matched_dates": len(levels["iwm"]),
                                      "daily_mean_event_excess_return": {name: float(np.mean(v)) if v else None
                                                                         for name, v in levels.items()}}

    primary = available[h_primary]["iwm"]
    primary_block = max(30, h_primary)
    feature_diagnostics = feature_structure(values, event_dev, (*company, *context), sessions)
    company_results = {}
    yyears = {year: np.array([day.year == year for day in dates]) & development for year in (2020, 2021, 2022)}
    for name in company:
        x = values[name]
        score = ic_effect(x, primary, sessions, issuers, size, minimum)
        spread, shape = quantile_curves(x, primary, sessions, issuers, size, event_dev,
                                        protocol["minimum_quantile_events_per_date"])
        company_results[name] = {"ic": inference.summarize(score, development, primary_block),
                                 "paired_development_events": int((event_dev & np.isfinite(x) & np.isfinite(primary)).sum()),
                                 "quantile_curve": shape,
                                 "quintile_5_minus_1": inference.summarize(spread, development, primary_block),
                                 "ic_by_year": {yr: inference.summarize(score, mask, primary_block) for yr, mask in yyears.items()},
                                 "distribution_by_year": {yr: distribution(x[mask[sessions]]) for yr, mask in yyears.items()}}
    passing = table[f"validation_fold_mask_{h_primary}"].to_numpy()
    sues = {}
    for fold in folds:
        y = np.where((passing & (1 << fold["fold_id"])) != 0, primary, np.nan)
        effect = ic_effect(values["sue"], y, sessions, issuers, size, minimum)
        sues[fold["fold_id"]] = inference.summarize(effect, development, primary_block)

    regime_masks = regime_selections(values, sessions, dates, development, table, h_primary, protocol)
    regime_results = {}
    for name in ("sue", "simple_return_20", "revenue_yoy_growth"):
        effect = ic_effect(values[name], primary, sessions, issuers, size, minimum)
        pair = np.isfinite(values[name]) & np.isfinite(primary)
        regime_results[name] = {
            key: {**inference.summarize(effect, mask, primary_block), "paired_events": int((pair & mask[sessions]).sum()),
                  "context_sessions": int(mask.sum())} for key, mask in regime_masks.items()}
        for a, b in (("positive_trend", "negative_trend"), ("high_volatility", "lower_volatility"),
                     ("drawdown_10pct_or_more", "drawdown_less_than_10pct")):
            regime_results[name][f"{a}_minus_{b}"] = inference.summarize(
                effect, regime_masks[a], primary_block, comparator=regime_masks[b])

    interactions = {}
    for name, other, kind in protocol["interactions"]:
        x, z = values[name], values[other]
        unique_days = np.r_[True, np.diff(sessions) != 0]
        calibration_x = x[~event_dev & np.isfinite(x)]
        calibration_z = z[~event_dev & np.isfinite(z) & (unique_days if kind == "market" else True)]
        key = f"{name}_x_{other}"
        summary = {"kind": kind, "threshold_x": None, "threshold_modifier": None,
                   "training_x": len(calibration_x), "training_modifier": len(calibration_z),
                   "paired_development_events": int((event_dev & np.isfinite(x) & np.isfinite(z) & np.isfinite(primary)).sum()),
                   "nominal_p": None}
        if len(calibration_x) >= 30 and len(calibration_z) >= 30:
            cutoff_x, cutoff_z = float(np.median(calibration_x)), float(np.median(calibration_z))
            effect = interaction_effect(x, z, primary, sessions, issuers, size, cutoff_x, cutoff_z, kind,
                                        protocol["interaction_minimum_per_cell"])
            high = np.full(size, False)
            high[sessions] = z > cutoff_z
            test = (inference.summarize(effect, development & high, primary_block, comparator=development & ~high)
                    if kind == "market" else inference.summarize(effect, development, primary_block))
            summary.update(threshold_x=cutoff_x, threshold_modifier=cutoff_z, **test)
        interactions[key] = summary

    family = {f"sue_iwm_{h}": row["iwm"]["nominal_p"] for h, row in sue_horizons.items() if h != h_primary}
    family.update({key: row["nominal_p"] for key, row in interactions.items()})
    adjustment = holm(family)
    for key, row in interactions.items():
        row["holm_adjusted_p"] = adjustment[key]
    for h in protocol["horizons"]:
        if h != h_primary:
            sue_horizons[h]["iwm"]["holm_adjusted_p"] = adjustment[f"sue_iwm_{h}"]
    return {
        "all_issuer_count": len(issuer_ids), "development_events": int(event_dev.sum()),
        "latest_development_decision": max(table["decision_session"].to_pylist()),
        "label_coverage": labels, "sue_by_horizon": sue_horizons, "matched_benchmark_levels": matched_benchmark_levels,
        "walk_forward_coverage": fold_coverage,
        "sue_primary_walk_forward_validation": sues,
        "feature_structure": feature_diagnostics, "company_diagnostics_primary": company_results,
        "market_context_diagnostics_primary": daily_context(values, sessions, size, primary, development, context),
        "limited_interactions_primary": interactions, "regime_sensitivity_primary": regime_results,
        "multiplicity": {"primary_development_comparison": f"sue_iwm_{h_primary}", "holm_family_size": len(family),
                         "holm_adjusted_p": adjustment, "additional_diagnostics": "descriptive"},
        "revenue_surprise_eligibility_development": dict(Counter(np.array(
            table["revenue_surprise_status"].to_pylist())[event_dev])),
        "repeated_issuer_counts": {"all": int(np.count_nonzero(np.bincount(issuers) > 1)),
                                   "development": int(np.count_nonzero(np.bincount(issuers[event_dev]) > 1))},
    }
