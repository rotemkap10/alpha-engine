"""Fold-local preprocessing and deterministic dense regularized linear solvers."""

from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class Transform:
    feature: str
    center: float
    scale: float
    lower: float = 0.
    upper: float = 0.
    median: float = 0.
    missing_indicator: bool = False

    @property
    def name(self):
        return f"{self.feature}__missing" if self.missing_indicator else self.feature


def design(features, transforms, *, neutral_missing=False):
    columns = []
    for spec in transforms:
        values = features[spec.feature]
        missing = ~np.isfinite(values)
        if spec.missing_indicator:
            result = (missing.astype(float) - spec.center) / spec.scale
        else:
            prepared = np.clip(np.where(missing, spec.median, values), spec.lower, spec.upper)
            result = (prepared - spec.center) / spec.scale
            if neutral_missing:
                result[missing] = 0
        columns.append(result)
    return np.column_stack(columns) if columns else np.empty((len(next(iter(features.values()))), 0))


def fit_transforms(features, names, policy, *, indicators):
    result = []
    minimum = policy["min_feature_observations"]
    for name in names:
        x = features[name]
        good = np.isfinite(x)
        n = int(good.sum())
        if n >= minimum:
            quantiles = np.quantile(x[good], policy["outlier_quantiles"])
            lo, hi = map(float, quantiles)
            median = float(np.median(x[good]))
            fitted = np.clip(np.where(good, x, median), lo, hi)
            center, scale = float(fitted.mean()), float(fitted.std())
            if scale > 1e-12:
                result.append(Transform(name, center, scale, lo, hi, median))
        if indicators and min(n, len(x)-n) >= policy["min_missing_indicator_class"]:
            center = 1 - n / len(x)
            result.append(Transform(name, center, (center * (1-center)) ** .5, missing_indicator=True))
    return result


@dataclass(frozen=True)
class LinearModel:
    transforms: tuple[Transform, ...]
    coefficients: tuple[float, ...]
    intercept: float
    neutral_missing: bool = False
    constant_on_missing: str | None = None
    missing_prediction: float | None = None

    def predict(self, features):
        x = design(features, self.transforms, neutral_missing=self.neutral_missing)
        out = self.intercept + x @ np.asarray(self.coefficients)
        if self.constant_on_missing is not None:
            out[~np.isfinite(features[self.constant_on_missing])] = self.missing_prediction
        return out

    def record(self):
        return asdict(self)

    @classmethod
    def restore(cls, record):
        return cls(tuple(Transform(**x) for x in record["transforms"]), tuple(record["coefficients"]),
                   record["intercept"], record["neutral_missing"], record["constant_on_missing"],
                   record["missing_prediction"])


@dataclass
class Regression:
    center_x: np.ndarray
    center_y: float
    gram: np.ndarray
    cross: np.ndarray

    @classmethod
    def prepare(cls, x, y):
        if len(x) != len(y) or len(y) < 2 or not np.isfinite(y).all() or not np.isfinite(x).all():
            raise ValueError("Regression requires finite training designs and observed targets")
        cx, cy = x.mean(axis=0), float(y.mean())
        xx = x - cx
        return cls(cx, cy, xx.T @ xx / len(y), xx.T @ (y - cy) / len(y))

    def solve(self, transforms, *, penalty, ratio, tolerance, max_iterations):
        if penalty <= 0 or not 0 <= ratio <= 1:
            raise ValueError("Invalid regularization")
        if not len(self.cross):
            raise ValueError("No supported predictors in the training fold")
        l1, l2 = penalty * ratio, penalty * (1 - ratio)
        if not l1:
            coef = np.linalg.solve(self.gram + l2 * np.eye(len(self.cross)), self.cross)
            error = float(np.max(np.abs(self.cross - self.gram @ coef - l2 * coef)))
            iterations = 1
        else:
            coef, error, iterations = self.coordinate_descent(l1, l2, tolerance, max_iterations)
        if not isfinite(error) or error > tolerance or not np.isfinite(coef).all():
            raise RuntimeError(f"Regularized solver failed convergence, KKT error {error:.6g}")
        intercept = self.center_y - float(self.center_x @ coef)
        return LinearModel(tuple(transforms), tuple(coef.tolist()), intercept), {
            "kkt_error": error, "solver_iterations": iterations}

    def coordinate_descent(self, l1, l2, tolerance, max_iterations):
        """Cyclic exact coordinate minimization on the centered Gram matrix."""
        coef = np.zeros(len(self.cross))
        residual = self.cross.copy()
        diagonal = np.diag(self.gram)
        denominator = diagonal + l2
        if np.any(denominator <= 0):
            raise ValueError("A coordinate has no curvature")
        error = float("inf")
        for iteration in range(1, max_iterations + 1):
            for j, old in enumerate(coef):
                partial = residual[j] + diagonal[j] * old
                updated = np.copysign(max(abs(partial) - l1, 0), partial) / denominator[j]
                delta = updated - old
                if delta:
                    coef[j] = updated
                    residual -= delta * self.gram[:, j]
            if iteration % 8 == 0:
                self.polish_orthant(coef, l1, l2)
            residual = self.cross - self.gram @ coef
            active = coef != 0
            gradient = residual - l2 * coef
            violation = np.where(active, np.abs(gradient - l1 * np.sign(coef)), np.maximum(0, np.abs(gradient) - l1))
            error = float(np.max(violation))
            if error <= tolerance:
                return coef, error, iteration
        return coef, error, max_iterations


    def polish_orthant(self, coef, l1, l2):
        """Solve the current active orthant, stopping at its first sign boundary."""
        active = np.flatnonzero(coef)
        if not len(active):
            return
        old = coef[active]
        curvature = self.gram[np.ix_(active, active)] + l2 * np.eye(len(active))
        candidate = np.linalg.solve(curvature, self.cross[active] - l1 * np.sign(old))
        crossing = old * candidate <= 0
        if np.any(crossing):
            times = old[crossing] / (old[crossing] - candidate[crossing])
            step = times.min()
            coef[active] = old + step * (candidate - old)
            coef[active[crossing][times <= step + 1e-13]] = 0
        else:
            coef[active] = candidate


def fit_baseline(kind, features, y, policy):
    center = float(y.mean())
    if kind in ("zero", "mean"):
        return LinearModel((), (), 0. if kind == "zero" else center), len(y)
    if kind == "rule":
        weights = policy["rule_weights"]
        transforms = fit_transforms(features, weights, policy, indicators=False)
        coefficients = tuple(float(policy["rule_scale"] * weights[t.feature]) for t in transforms)
        return LinearModel(tuple(transforms), coefficients, center, neutral_missing=True), len(y)
    if kind != "sue":
        raise ValueError(f"Unknown baseline {kind}")
    observed = np.isfinite(features["sue"])
    sue = features["sue"][observed]
    if sum(observed) < policy["min_feature_observations"]:
        return LinearModel((), (), center), int(sum(observed))
    local = {"sue": sue}
    transforms = fit_transforms(local, ("sue",), policy, indicators=False)
    if not transforms:
        return LinearModel((), (), center), int(sum(observed))
    centered = design(local, transforms)[:, 0]
    slope = float(np.dot(centered - centered.mean(), y[observed] - y[observed].mean()) /
                  np.dot(centered - centered.mean(), centered - centered.mean()))
    intercept = float(y[observed].mean() - slope * centered.mean())
    return LinearModel(tuple(transforms), (slope,), intercept, constant_on_missing="sue",
                       missing_prediction=center), int(sum(observed))
