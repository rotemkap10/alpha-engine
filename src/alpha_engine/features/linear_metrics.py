"""Comparable development metrics, ranking and dependence-aware paired tests."""

from itertools import combinations

import numpy as np
import pyarrow as pa

from alpha_engine.features.study_stats import (
    BlockInference, Effect, build_effect, distribution, finite_correlation, holm, ic_effect, quantile_curves, regime_selections,
)


def scores(y, prediction, baseline):
    if not len(y):
        return {"events": 0, "mae": None, "rmse": None, "oos_r2_vs_fold_mean": None,
                "pearson": None, "spearman": None}
    error = y - prediction
    denom = np.dot(y - baseline, y - baseline)
    return {"events": len(y), "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.mean(error**2))),
            "oos_r2_vs_fold_mean": float(1 - np.dot(error, error) / denom) if denom else None,
            "pearson": finite_correlation(y, prediction), "spearman": finite_correlation(y, prediction, rank=True)}


def averages(values, sessions, issuers, size):
    def mean(ix):
        result = float(values[ix].mean())
        return result, (values[ix] - result) / len(ix)
    return build_effect(sessions, issuers, size, np.isfinite(values), mean)


def top_weights(signal, fraction):
    """Allocate the top fraction, sharing boundary allocation across exact ties."""
    n = len(signal)
    length = fraction * n
    cutoff = np.sort(signal)[n - int(np.ceil(length))]
    more = signal > cutoff
    at_boundary = signal == cutoff
    weights = np.zeros(n)
    weights[more] = 1
    weights[at_boundary] = (length - np.count_nonzero(more)) / np.count_nonzero(at_boundary)
    return weights / length


def top_effects(prediction, y, sessions, issuers, size, minimum, fraction):
    count = 0
    effective_allocations = 0.

    def effect(lift):
        def calculate(ix):
            nonlocal count, effective_allocations
            signal = prediction[ix]
            if len(ix) < minimum or np.all(signal == signal[0]):
                return None
            weights = top_weights(signal, fraction)
            gross = float(weights @ y[ix])
            influence = weights * (y[ix] - gross)
            if lift:
                average = y[ix].mean()
                gross -= average
                influence -= (y[ix] - average) / len(ix)
            else:
                count += int(np.count_nonzero(weights))
                effective_allocations += fraction * len(ix)
            return gross, influence
        return build_effect(sessions, issuers, size, np.isfinite(prediction) & np.isfinite(y), calculate)
    gross, lift = effect(False), effect(True)
    return gross, lift, {"events_with_positive_top_weight": count, "nominal_top_allocations": effective_allocations}


def coefficient_stability(folds, name):
    maps = [fold["models"][name]["coefficients"] for fold in folds]
    keys = sorted(set().union(*(set(m) for m in maps)))
    vectors = np.array([[m.get(key, 0) for key in keys] for m in maps])
    cosines, jaccard = [], []
    for a, b in combinations(vectors, 2):
        magnitude = np.linalg.norm(a) * np.linalg.norm(b)
        if magnitude:
            cosines.append(float(np.dot(a, b) / magnitude))
        union = (a != 0) | (b != 0)
        if union.any():
            jaccard.append(float(np.count_nonzero((a != 0) & (b != 0)) / np.count_nonzero(union)))
    return {"median_pairwise_cosine": float(np.median(cosines)) if cosines else None,
            "median_nonzero_jaccard": float(np.median(jaccard)) if jaccard else None,
            "features": {key: {"positive_folds": int((vectors[:, j] > 0).sum()),
                              "negative_folds": int((vectors[:, j] < 0).sum()),
                              "nonzero_folds": int((vectors[:, j] != 0).sum()),
                              "coefficient_min": float(vectors[:, j].min()), "coefficient_max": float(vectors[:, j].max())}
                         for j, key in enumerate(keys)}}


def effect_mean(effect, mask):
    y = effect.daily[mask & np.isfinite(effect.daily)]
    return {"dates": len(y), "mean": float(y.mean()) if len(y) else None}


def portfolio_free_summary(top, lift, allocation, inference, selection, costs, length):
    gross = inference.summarize(top, selection, length)
    effect = gross["effect"]
    costs_report = {}
    for cost in costs:
        charge = cost / 10_000
        costs_report[str(cost)] = {
            "net_average_excess": effect - charge if effect is not None else None,
            "interval_95": [p - charge for p in gross["interval_95"]] if gross["interval_95"] else None,
        }
    return {"gross_top_quintile": gross, "lift_vs_same_date_all_events": inference.summarize(lift, selection, length),
            "cost_sensitivity_round_trip_bps": costs_report, **allocation}


def evaluate(panel, predictions, fold_details, policy, protocol):
    sessions = panel.sessions
    size = len(panel.days)
    ids, issuers = np.unique([r["cik"] for r in panel.rows], return_inverse=True)
    y = np.where(panel.validation != 0, panel.target, np.nan)
    valid = np.isfinite(y)
    observed_sue = valid & np.isfinite(panel.features["sue"])
    dates = np.asarray(panel.days)
    development = dates >= np.datetime64(protocol["inspected_development_start"]).astype(object)
    infer = BlockInference(protocol, np.flatnonzero(development), len(ids))
    regimes = regime_selections(panel.features, sessions, dates, development,
                                pa.table({"context_regime": [r["context_regime"] for r in panel.rows]}), 30, protocol)
    selected_regimes = (
        "positive_trend", "negative_trend", "high_volatility", "lower_volatility", "drawdown_10pct_or_more",
        "drawdown_less_than_10pct", "inside_covid_stress", "inside_covid_recovery",
        "inside_inflation_tightening_2022", "exclude_inflation_tightening_2022", "exclude_all_exceptional_windows",
    )
    rank_floor = policy["ranking_min_events"]
    rank_fraction = policy["ranking_fraction"]
    baseline = predictions["train_mean"]
    baseline_error = (y - baseline) ** 2
    main_block, wide_block = policy["block_sessions"]
    metrics, loss_tests, rank_effects = {}, {}, {}
    for name, prediction in predictions.items():
        rank = ic_effect(prediction, y, sessions, issuers, size, protocol["minimum_ic_events_per_date"])
        rank_effects[name] = rank
        top, lift, allocation = top_effects(prediction, y, sessions, issuers, size, rank_floor, rank_fraction)
        loss = averages(baseline_error - (y - prediction)**2, sessions, issuers, size)
        effect = infer.summarize(loss, development, main_block)
        if name != "train_mean":
            loss_tests[name] = effect["nominal_p"]
        _, quintiles = quantile_curves(prediction, y, sessions, issuers, size, valid, rank_floor)
        restricted_rank = ic_effect(prediction, np.where(observed_sue, y, np.nan), sessions, issuers, size,
                                    protocol["minimum_ic_events_per_date"])
        by_regime = {}
        for regime_name in selected_regimes:
            mask = regimes[regime_name]
            rows = valid & mask[sessions]
            by_regime[regime_name] = {
                "events": int(rows.sum()), "issuers": len(np.unique(issuers[rows])),
                "dates": len(np.unique(sessions[rows])), "error": scores(y[rows], prediction[rows], baseline[rows]),
                "date_rank_ic": infer.summarize(rank, mask, main_block),
                "top_quintile_gross": infer.summarize(top, mask, main_block),
                "top_quintile_lift": infer.summarize(lift, mask, main_block),
            }
        folds = []
        for detail in fold_details:
            fid = detail["fold"]["fold_id"]
            rows = panel.validation == 1 << fid
            mask = np.zeros(size, dtype=bool)
            mask[sessions[rows]] = True
            folds.append({"fold_id": fid, **scores(y[rows], prediction[rows], baseline[rows]),
                          "date_rank_ic": effect_mean(rank, mask), "top_quintile_gross": effect_mean(top, mask),
                          "top_quintile_lift": effect_mean(lift, mask),
                          "mean_excess_return": float(y[rows].mean()), "prediction_std": float(prediction[rows].std())})
        metrics[name] = {
            "common_validation": scores(y[valid], prediction[valid], baseline[valid]),
            "sue_observed_comparison": {"scores": scores(y[observed_sue], prediction[observed_sue], baseline[observed_sue]),
                                        "date_rank_ic": infer.summarize(restricted_rank, development, main_block)},
            "mean_excess_return": float(y[valid].mean()), "median_excess_return": float(np.median(y[valid])),
            "average_excess_by_decision_date": effect_mean(averages(y, sessions, issuers, size), development),
            "prediction_distribution": distribution(prediction[valid]) | {"std": float(prediction[valid].std())},
            "date_rank_ic": infer.summarize(rank, development, main_block),
            "date_rank_ic_long_block": infer.summarize(rank, development, wide_block),
            "prediction_quintile_returns": quintiles,
            "top_ranked": portfolio_free_summary(top, lift, allocation, infer, development, policy["cost_bps"], main_block),
            "paired_loss_gain_vs_train_mean": effect,
            "loss_gain_long_block": infer.summarize(loss, development, wide_block),
            "folds": folds, "regimes": by_regime, "coefficients": coefficient_stability(fold_details, name),
        }
    adjustments = holm(loss_tests)
    for name, adjusted in adjustments.items():
        metrics[name]["paired_loss_gain_vs_train_mean"]["holm_p"] = adjusted

    increments, paired_rank = {}, {}
    pairs = [("ridge_B", "ridge_A"), ("ridge_C", "ridge_B"), ("elastic_B", "elastic_A"), ("elastic_C", "elastic_B"),
             *((f"elastic_{key}", f"ridge_{key}") for key in "ABC"), ("ridge_B", "ridge_B_no_indicators")]
    for newer, older in pairs:
        gain = (y - predictions[older])**2 - (y - predictions[newer])**2
        key = f"{newer}_over_{older}"
        increments[key] = infer.summarize(averages(gain, sessions, issuers, size), development, main_block)
        a, b = rank_effects[newer], rank_effects[older]
        common = development & np.isfinite(a.daily) & np.isfinite(b.daily)
        rank_difference = Effect(a.daily-b.daily, np.r_[a.session, b.session], np.r_[a.issuer, b.issuer],
                                 np.r_[a.contribution, -b.contribution], a.event_count)
        paired_rank[key] = {"common_date_ic_new": effect_mean(a, common), "common_date_ic_old": effect_mean(b, common),
                            "paired_rank_ic_change": infer.summarize(rank_difference, common, main_block)}
    return {"validation_events": int(valid.sum()), "sue_observed_validation_events": int(observed_sue.sum()),
            "metrics": metrics, "paired_feature_group_diagnostics": increments, "matched_date_rank_diagnostics": paired_rank,
            "loss_multiplicity_family": adjustments, "advancement": advancement(metrics, policy)}


def advancement(metrics, policy):
    threshold = policy["advancement_gate"]
    outcomes = {}
    for name, kind, _, _ in policy["models"]:
        if kind not in ("ridge", "elastic"):
            continue
        model = metrics[name]
        passing_regimes = [key for key in ("positive_trend", "negative_trend", "high_volatility", "lower_volatility",
                                           "drawdown_10pct_or_more", "drawdown_less_than_10pct")
                           if (model["regimes"][key]["top_quintile_lift"]["interval_95"] or [0])[0] > 0]
        fold_wins = sum((row["oos_r2_vs_fold_mean"] or 0) > 0 for row in model["folds"])
        p = model["paired_loss_gain_vs_train_mean"]["holm_p"]
        economic = model["top_ranked"]["cost_sensitivity_round_trip_bps"][str(threshold["cost_bps"])]["interval_95"]
        cos = model["coefficients"]["median_pairwise_cosine"]
        gates = {
            "pooled_oos_r2": model["common_validation"]["oos_r2_vs_fold_mean"] >= threshold["min_pooled_oos_r2"],
            "positive_folds": fold_wins >= threshold["positive_folds"],
            "loss_gain_holm": p is not None and p < threshold["max_holm_p"]
            and (model["paired_loss_gain_vs_train_mean"]["effect"] or 0) > 0,
            "rank_ic_positive_interval": (model["date_rank_ic"]["interval_95"] or [0])[0] > 0,
            "top_lift_positive_interval": (model["top_ranked"]["lift_vs_same_date_all_events"]["interval_95"] or [0])[0] > 0,
            "cost_stressed_top_return": bool(economic and economic[0] > 0),
            "regime_lift": len(passing_regimes) >= threshold["min_supported_regimes_with_positive_lift"],
            "coefficient_stability": cos is not None and cos >= threshold["min_median_pairwise_coefficient_cosine"],
        }
        outcomes[name] = {"passes": all(gates.values()), "gates": gates, "positive_r2_folds": fold_wins,
                          "supported_positive_lift_regimes": passing_regimes}
    return {"any_pass": any(m["passes"] for m in outcomes.values()), "by_model": outcomes, "holdout_unlocked": False}
