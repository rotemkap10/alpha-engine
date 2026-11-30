"""Classification primitives for chronological, month-weighted research."""
from dataclasses import asdict

import numpy as np

from alpha_engine.features.linear_models import Transform, design
from alpha_engine.features.regimes import ranks
from alpha_engine.features.study_stats import day_groups


def sigmoid(logits):
    return np.exp(-np.logaddexp(0, -np.asarray(logits)))


def month_weights(sessions):
    weights = np.empty(len(sessions), dtype=float)
    groups = list(day_groups(sessions, np.ones(len(sessions), dtype=bool)))
    for _, indices in groups:
        weights[indices] = 1 / (len(groups) * len(indices))
    return weights


def within_month_ranks(values, sessions):
    if not np.isfinite(values).all() or len(values) != len(sessions) or np.any(np.diff(sessions) < 0):
        raise ValueError("Require finite time-sorted formation inputs for ranks")
    result = np.empty(len(values), dtype=float)
    for _, indices in day_groups(sessions, np.ones(len(sessions), dtype=bool)):
        result[indices] = (ranks(values[indices]) + .5) / len(indices) - .5
    return result


def robust_transforms(columns, policy):
    result = []
    for name, values in columns.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite selected inputs for {name}")
        lo, hi = np.quantile(values, policy["outlier_quantiles"])
        clipped = np.clip(values, lo, hi)
        q1, mid, q3 = np.quantile(clipped, (.25, .5, .75))
        scale = q3 - q1
        if scale <= 1e-12:
            scale = clipped.std()
        if scale <= 1e-12:
            raise ValueError(f"No variation in registered training feature {name}")
        result.append(Transform(name, float(mid), float(scale), float(lo), float(hi), float(mid)))
    return tuple(result)


def training_design(columns, train, predict, policy):
    train_columns = {key: col[train] for key, col in columns.items()}
    predict_columns = {key: col[predict] for key, col in columns.items()}
    if any(not np.isfinite(col).all() for col in predict_columns.values()):
        raise ValueError("Missing feature in the registered forecast panel")
    transforms = robust_transforms(train_columns, policy)
    return design(train_columns, transforms), design(predict_columns, transforms), transforms


def fit_logistic(inputs, labels, weights, policy, *, nonnegative=False):
    """Damped Newton on the weighted Bernoulli objective with an unpenalized intercept."""
    if nonnegative and inputs.shape[1] != 1:
        raise ValueError("Monotone calibration expects one input")
    weights = weights / weights.sum()
    prior = float(weights @ labels)
    if not 0 < prior < 1:
        raise ValueError("Both training classes are required")
    design_matrix = np.column_stack((np.ones(len(inputs)), inputs))
    penalty = np.r_[0., np.full(inputs.shape[1], policy["logistic_l2"])]
    coefficients = np.r_[np.log(prior / (1 - prior)), np.zeros(inputs.shape[1])]

    def loss(theta):
        logit = design_matrix @ theta
        return float(weights @ (np.logaddexp(0., logit) - labels * logit) + .5 * np.dot(penalty, theta**2))

    for step in range(policy["logistic_max_steps"] + 1):
        probability = sigmoid(design_matrix @ coefficients)
        gradient = design_matrix.T @ (weights * (probability - labels)) + penalty * coefficients
        error = float(np.max(np.abs(gradient)))
        if error <= policy["logistic_tolerance"]:
            if nonnegative and coefficients[1] < 0:
                coefficients[:] = [np.log(prior / (1 - prior)), 0.]
            return coefficients, {"steps": step, "unconstrained_gradient_max": error}
        curvature = weights * probability * (1 - probability)
        hessian = design_matrix.T @ (design_matrix * curvature[:, None]) + np.diag(penalty)
        direction = np.linalg.solve(hessian, gradient)
        start = loss(coefficients)
        reduction = 1e-4 * float(gradient @ direction)
        for attempt in range(25):
            scale = 2.**-attempt
            candidate = coefficients - scale * direction
            if loss(candidate) <= start - scale * reduction + 1e-15:
                coefficients = candidate
                break
        else:
            raise ValueError("Logistic line search failed")
    raise ValueError("Logistic optimizer exceeded the frozen step limit")


def predict_arm(arm, arrays, dates, outcome, train, forecast, policy):
    labels = outcome[train]
    weights = month_weights(dates[train])
    prior = float(weights @ labels)
    momentum = arrays["raw_momentum"]
    if arm == "training_probability":
        probability = np.full(forecast.sum(), prior)
        return probability, probability, {"training_probability": prior}
    if arm == "momentum":
        columns = {"raw_momentum": momentum}
    else:
        features = policy["market_features"]
        if arm in {"logistic_combined", "xgboost"}:
            features = features + policy["fundamental_features"]
        columns = {key: arrays[key] for key in features}
    x, v, transforms = training_design(columns, train, forecast, policy)
    detail = {"transforms": [asdict(t) for t in transforms]}
    if arm == "xgboost":
        import xgboost as xgb

        if xgb.__version__ != policy["xgboost_version"]:
            raise ValueError("XGBoost version differs from the frozen configuration")
        matrix = xgb.DMatrix(x, label=labels, weight=weights * len(weights), feature_names=list(columns), nthread=1)
        valid = xgb.DMatrix(v, feature_names=list(columns), nthread=1)
        fitted = xgb.train({**policy["xgboost"], "base_score": prior}, matrix, num_boost_round=policy["xgboost_rounds"])
        probability = fitted.predict(valid).astype(float)
        detail.update(xgboost_version=xgb.__version__, total_split_gain=fitted.get_score(importance_type="total_gain"))
    else:
        coeff, convergence = fit_logistic(x, labels, weights, policy, nonnegative=arm == "momentum")
        probability = sigmoid(coeff[0] + v @ coeff[1:])
        detail.update(convergence, coefficients=dict(zip(columns, map(float, coeff[1:]), strict=True)), intercept=float(coeff[0]))
    return probability, momentum[forecast] if arm == "momentum" else probability, detail


def binary_scores(labels, prob, score, policy, *, excess=None):
    n = len(labels)
    positive = int(labels.sum())
    if not n or np.any((labels != 0) & (labels != 1)) or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("Classification metrics require finite probabilities and binary labels")
    negative = n - positive
    hard = prob >= policy["probability_threshold"]
    auc, ap, balanced = None, None, None
    if positive and negative:
        auc = float((ranks(score)[labels == 1].sum() - positive * (positive - 1) / 2) / (positive * negative))
        order = np.argsort(-score, kind="stable")
        end = np.r_[np.flatnonzero(np.diff(score[order]) != 0), n - 1]
        true = np.cumsum(labels[order])[end]
        ap = float(np.dot(np.diff(np.r_[0, true]) / positive, true / (end + 1)))
        balanced = float((hard[labels == 1].mean() + (~hard[labels == 0]).mean()) / 2)
    epsilon = policy["probability_epsilon"]
    p = np.clip(prob, epsilon, 1 - epsilon)
    result = {"rows": n, "positives": positive, "prevalence": positive / n, "mean_probability": float(prob.mean()),
              "roc_auc": auc, "average_precision": ap, "balanced_accuracy": balanced,
              "brier": float(np.mean((prob - labels)**2)),
              "log_loss": float(np.mean(-labels * np.log(p) - (1 - labels) * np.log1p(-p)))}
    if excess is not None:
        count = policy["calibration_bins"]
        bins = np.minimum((count * prob).astype(int), count - 1)
        reliability = []
        for which in range(count):
            keep = bins == which
            if keep.any():
                reliability.append({"lower": which / count, "upper": (which + 1) / count, "rows": int(keep.sum()),
                                    "mean_probability": float(prob[keep].mean()), "observed_rate": float(labels[keep].mean()),
                                    "mean_iwm_relative": float(excess[keep].mean())})
        result["calibration"] = reliability
        result["expected_calibration_error"] = sum(b["rows"] * abs(b["mean_probability"] - b["observed_rate"])
                                                   for b in reliability) / n
    return result
