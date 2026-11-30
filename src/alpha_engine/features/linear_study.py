"""Phase 3B chronological study over the pinned Phase 3A event artifact."""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from hashlib import file_digest, sha256
from importlib.resources import files
from itertools import combinations
from pathlib import Path
from time import perf_counter
import json
import platform
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.linear_models import LinearModel, Regression, design, fit_baseline, fit_transforms
from alpha_engine.features.regimes import CLOCK_STEP, HOLDOUT_START, holdout_clock
from alpha_engine.features.source import grid
from alpha_engine.features.study import COMPANY_FEATURES, CONTEXT_FEATURES, build_folds, fold_masks, load_protocol
from alpha_engine.features.study_stats import finite_correlation

NAME = "phase3b_linear_v1.json"
TARGET = "iwm_excess_return_30"
METADATA = (
    "event_id", "cik", "security_id", "event_accession", "period_end", "decision_session", "decision_at",
    "sec_acceptance_proxy_at", "market_available_at", "context_available_at", "market_observation_session",
    "mode", "protocol_version", "fundamental_clock_basis", "market_clock_basis", "fundamental_snapshot_ids",
    "revenue_surprise_version_ids", "context_regime", "entry_session_30", "exit_session_30",
    "label_available_at_30", "iwm_status_30", "train_fold_mask_30", "validation_fold_mask_30",
)


@dataclass
class Panel:
    rows: list
    features: dict
    target: np.ndarray
    days: tuple
    sessions: np.ndarray
    maturity: np.ndarray
    folds: list
    train: np.ndarray
    validation: np.ndarray
    audit: dict


def read_registration():
    config = files("alpha_engine.features").joinpath(NAME).read_bytes()
    policy = json.loads(config)
    if (policy["holdout_start"] != HOLDOUT_START.isoformat() or policy["holdout_locked"] is not True
            or policy["target"] != TARGET or policy["mode"] != "exploratory"):
        raise ValueError("Phase 3B requires the locked 30-session exploratory IWM target")
    return policy, sha256(config).hexdigest()


def feature_allowlist(policy, manifest):
    allowed = [name for group in "ABC" for name in policy["feature_groups"][group]]
    if allowed != [*COMPANY_FEATURES, *CONTEXT_FEATURES] or allowed != manifest["predictor_columns"]:
        raise ValueError("Feature allowlist differs from the frozen predictor schema")
    if any(name not in allowed for name in policy["rule_weights"]):
        raise ValueError("The fixed baseline references an unsupported predictor")
    return allowed


def check_clocks(rows, protocol, calendar, folds):
    days, opens, positions = calendar
    cutoff = holdout_clock(HOLDOUT_START)
    sessions, maturity = [], []
    for row in rows:
        day, decision = row["decision_session"], row["decision_at"]
        if day >= HOLDOUT_START or decision >= cutoff:
            raise ValueError("Final holdout decision rejected before target projection")
        i = positions[day]
        if (i == 0 or row["mode"] != "exploratory" or row["protocol_version"] != protocol["version"]
                or row["fundamental_clock_basis"] != "sec_acceptance_proxy"
                or row["market_clock_basis"] != protocol["context_clock_basis"]
                or row["market_observation_session"] != days[i-1]
                or decision != opens[i-1] + CLOCK_STEP
                or max(row["sec_acceptance_proxy_at"], row["market_available_at"], row["context_available_at"]) >= decision):
            raise ValueError("Unexpected historical feature clocks or protocol")
        entry, exit_, at = (row[name] for name in ("entry_session_30", "exit_session_30", "label_available_at_30"))
        label_eligible = row["iwm_status_30"] == "eligible"
        if entry is not None and (entry >= HOLDOUT_START or positions[entry] != i + protocol["entry_delay_sessions"]):
            raise ValueError("Invalid or held-out entry")
        if at is None:
            if exit_ is not None or label_eligible or row["iwm_status_30"] != "censored_holdout_boundary":
                raise ValueError("An absent label clock must retain its censor reason")
            train, validation = 0, 0
            maturity.append(len(days))
        else:
            if at >= cutoff or exit_ is None or exit_ >= HOLDOUT_START:
                raise ValueError("Final holdout label maturity rejected before target projection")
            j = positions[exit_]
            if entry is None or j != positions[entry] + 30 or j+1 >= len(days) or at != opens[j]:
                raise ValueError("Invalid primary horizon or maturity clock")
            maturity.append(j+1)
            train, validation = fold_masks(day, days[j+1], folds) if label_eligible else (0, 0)
        if (train != row["train_fold_mask_30"] or validation != row["validation_fold_mask_30"]
                or train & validation or validation.bit_count() > 1):
            raise ValueError("Chronological fold mask failed independent reconstruction")
        sessions.append(i)
    if any(a > b for a, b in zip(sessions, sessions[1:])):
        raise ValueError("Frozen event rows are out of chronological order")
    return np.asarray(sessions), np.asarray(maturity)


def audit_events(rows, features, target):
    strata = {
        "all_pre_holdout": np.ones(len(rows), dtype=bool),
        "development_2020_2022": np.array([r["decision_session"] >= date(2020, 1, 1) for r in rows]),
        "walk_forward_validation": np.array([bool(r["validation_fold_mask_30"]) for r in rows]),
    }
    status = np.asarray([r["iwm_status_30"] for r in rows])
    sue = np.isfinite(features["sue"])
    coverage = {}
    for name, mask in strata.items():
        coverage[name] = {"events": int(mask.sum()), "observed_targets": int(np.count_nonzero(mask & np.isfinite(target))),
                          "observed_sue": int(np.count_nonzero(mask & sue)),
                          "joint_sue_and_target": int(np.count_nonzero(mask & sue & np.isfinite(target))),
                          "label_status": dict(Counter(status[mask])),
                          "missing_predictors": {key: int(np.count_nonzero(mask & ~np.isfinite(v)))
                                                 for key, v in features.items()}}
    duplicates = {}
    for fields in (("event_id",), ("cik", "decision_session"), ("cik", "period_end"), ("cik", "event_accession")):
        duplicates["+".join(fields)] = len(rows) - len({tuple(r[k] for k in fields) for r in rows})
    if any(duplicates.values()):
        raise ValueError("Duplicate economic event in the frozen dataset")
    security_ids, issuer_ids = defaultdict(set), defaultdict(set)
    for r in rows:
        issuer_ids[r["security_id"]].add(r["cik"])
        security_ids[r["cik"]].add(r["security_id"])
    if any(len(s) != 1 for s in (*issuer_ids.values(), *security_ids.values())):
        raise ValueError("Non-unique issuer/security mapping in the frozen dataset")
    return {
        "coverage": coverage, "duplicate_events": duplicates,
        "issuers": len(security_ids), "issuers_with_multiple_security_ids": 0,
        "repeated_issuers": sum(n > 1 for n in Counter(r["cik"] for r in rows).values()),
        "events_without_fundamental_lineage": sum(not r["fundamental_snapshot_ids"] for r in rows),
        "observed_revenue_surprise_without_lineage": sum(int(np.isfinite(value) and not r["revenue_surprise_version_ids"])
                                                        for value, r in zip(features["revenue_surprise"], rows)),
        "original_phase2_initial_sue_count": 9835, "original_phase2_sue_issuer_count": 925,
        "latest_decision": max(r["decision_at"] for r in rows),
        "latest_primary_maturity": max(r["label_available_at_30"] for r in rows if r["label_available_at_30"]),
        "projected_outcome_columns": [TARGET], "authoritative_database_opened": False,
        "holdout_boundary_verified_before_target_projection": True,
    }


def load_panel(data_dir, policy):
    reports = Path(data_dir) / "reports"
    metadata = (reports / policy["manifest_name"]).read_bytes()
    if sha256(metadata).hexdigest() != policy["manifest_sha256"]:
        raise ValueError("Frozen Phase 3A manifest SHA-256 mismatch")
    manifest = json.loads(metadata)
    protocol, digest = load_protocol()
    if (manifest["protocol"] != protocol or manifest["protocol_sha256"] != digest
            or manifest["holdout_labels_enabled"] is not False or manifest["dataset_sha256"] != policy["dataset_sha256"]):
        raise ValueError("Frozen Phase 3A manifest violates holdout or protocol")
    names = feature_allowlist(policy, manifest)
    calendar = grid(date.fromisoformat(protocol["source_start"]), HOLDOUT_START)
    folds = build_folds(protocol, calendar[0])
    if json.dumps(folds, default=str) != json.dumps(manifest["folds"]):
        raise ValueError("Frozen fold manifest disagrees with the exchange calendar")
    with (reports / policy["dataset_name"]).open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != policy["dataset_sha256"]:
            raise ValueError("Frozen event Parquet SHA-256 mismatch")
        handle.seek(0)
        file = pq.ParquetFile(handle)
        rows = file.read(columns=list(METADATA), use_threads=False).to_pylist()
        if len(rows) != manifest["events"] or not rows:
            raise ValueError("Frozen event count mismatch")
        sessions, maturity = check_clocks(rows, protocol, calendar, folds)
        projected = file.read(columns=[*names, TARGET], use_threads=False)
    features = {name: projected[name].to_numpy().astype(float) for name in names}
    y = projected[TARGET].to_numpy().astype(float)
    if not np.array_equal(np.isfinite(y), [row["iwm_status_30"] == "eligible" for row in rows]):
        raise ValueError("Observed labels differ from frozen eligibility")
    audit = audit_events(rows, features, y)
    return Panel(rows, features, y, calendar[0], sessions, maturity, folds,
                 np.asarray([r["train_fold_mask_30"] for r in rows]),
                 np.asarray([r["validation_fold_mask_30"] for r in rows]), audit), protocol


def inner_folds(panel, outer_train, outer, policy, embargo):
    end = bisect_left(panel.days, outer["train_before"])
    length = policy["inner_window_sessions"]
    start = end - policy["inner_windows"] * length
    if start <= embargo:
        raise ValueError("Insufficient history for registered inner windows")
    for left in range(start, end, length):
        right = left + length
        train = outer_train & (panel.sessions < left - embargo) & (panel.maturity < left - embargo)
        validation = outer_train & (panel.sessions >= left) & (panel.sessions < right) & (panel.maturity < right)
        if not np.any(train) or not np.any(validation) or np.any(train & validation):
            raise ValueError("Inner chronological purge leaves no usable sample")
        yield train, validation, {
            "training_before": panel.days[left-embargo], "validation_start": panel.days[left],
            "validation_before": panel.days[right], "training_events": int(train.sum()),
            "validation_events": int(validation.sum()),
        }


def subset(panel, mask):
    return {name: values[mask] for name, values in panel.features.items()}


def candidates(kind, policy):
    if kind == "ridge":
        return [(p, 0.) for p in policy["ridge_penalties_descending"]]
    return [(p, ratio) for p in policy["elastic_penalties_descending"] for ratio in policy["elastic_l1_ratios"]]


def solver(regression, transformers, candidate, policy):
    penalty, ratio = candidate
    return regression.solve(transformers, penalty=penalty, ratio=ratio,
                            tolerance=policy["solver_tolerance"], max_iterations=policy["solver_max_iterations"])


def tune(kind, names, indicators, panel, splits, policy, record, experiment):
    grid_ = candidates(kind, policy)
    accum = {pair: [0., 0, 0] for pair in grid_}
    for i, (train, val, info) in enumerate(splits):
        x, v = subset(panel, train), subset(panel, val)
        tf = fit_transforms(x, names, policy, indicators=indicators)
        setup = Regression.prepare(design(x, tf), panel.target[train])
        for pair in grid_:
            details = {"stage": "inner", **experiment, "inner_split": i, "split": info,
                       "penalty": pair[0], "l1_ratio": pair[1]}
            try:
                model, diagnostic = solver(setup, tf, pair, policy)
                error = np.square(model.predict(v) - panel.target[val])
                acc = accum[pair]
                acc[0] += float(error.sum())
                acc[1] += len(error)
                acc[2] += 1
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                record({**details, "status": "failed", "detail": str(exc)})
            else:
                record({**details, "status": "complete", "mse": float(error.mean()), **diagnostic})
    qualified = [p for p in grid_ if accum[p][2] == len(splits)]
    if not qualified:
        raise ValueError(f"No converged inner candidate for {experiment}")
    chosen = min(qualified, key=lambda p: accum[p][0] / accum[p][1])
    return chosen, accum[chosen][0] / accum[chosen][1]


def training_dependence(features, names):
    pairs = []
    for a, b in combinations(names, 2):
        x, z = features[a], features[b]
        ix = np.isfinite(x) & np.isfinite(z)
        n = int(ix.sum())
        if n >= 30:
            pearson = finite_correlation(x[ix], z[ix])
            if pearson is not None and abs(pearson) >= .75:
                pairs.append({"a": a, "b": b, "events": n, "pearson": pearson})
    matrix = np.column_stack([features[name] for name in names])
    valid = matrix[np.isfinite(matrix).all(axis=1)]
    result = {"complete_rows": len(valid), "largest_correlations": sorted(pairs, key=lambda p: -abs(p["pearson"])),
              "rank": None, "condition_number": None, "maximum_vif": None, "vif": None}
    if len(valid) > 3 * len(names):
        x = valid - valid.mean(axis=0)
        scale = x.std(axis=0)
        x /= np.where(scale > 0, scale, 1)
        rank = np.linalg.matrix_rank(x)
        result["rank"] = int(rank)
        if rank == len(names):
            result["condition_number"] = float(np.linalg.cond(x))
            v = np.diag(np.linalg.inv(x.T @ x / len(x)))
            result["vif"] = dict(zip(names, v.tolist()))
            result["maximum_vif"] = float(v.max())
    return result


def fit_all(panel, policy, protocol, root, record):
    from alpha_engine.features.linear_metrics import scores

    predictions = {model[0]: np.full(len(panel.rows), np.nan) for model in policy["models"]}
    fold_details = []
    models = root / "models"
    models.mkdir()
    for fold in panel.folds:
        fid = fold["fold_id"]
        train, val = (panel.train & (1 << fid)) != 0, (panel.validation & (1 << fid)) != 0
        if not train.any() or not val.any() or not np.isfinite(panel.target[train | val]).all():
            raise ValueError("A registered fold lacks observed targets")
        splits = list(inner_folds(panel, train, fold, policy, protocol["embargo_sessions"]))
        x, y = subset(panel, train), panel.target[train]
        v, vy = subset(panel, val), panel.target[val]
        groups = {key: [name for sub in "ABC"[:i+1] for name in policy["feature_groups"][sub]]
                  for i, key in enumerate("ABC")}
        mean = float(y.mean())
        detail = {"fold": fold, "training_events": len(y), "validation_events": len(vy),
                  "inner_folds": [r[2] for r in splits], "dependence": {k: training_dependence(x, names)
                                                                      for k, names in groups.items()}, "models": {}}
        for name, kind, group, indicators in policy["models"]:
            registration = {"model": name, "outer_fold": fid}
            try:
                if kind in ("ridge", "elastic"):
                    names = groups[group]
                    chosen, inner_mse = tune(kind, names, indicators, panel, splits, policy, record, registration)
                    tf = fit_transforms(x, names, policy, indicators=indicators)
                    model, solver_info = solver(Regression.prepare(design(x, tf), y), tf, chosen, policy)
                    fitted_rows = len(y)
                    settings = {"penalty": chosen[0], "l1_ratio": chosen[1], "inner_mse": inner_mse, **solver_info}
                else:
                    model, fitted_rows = fit_baseline(kind, x, y, policy)
                    settings = {}
                train_prediction, val_prediction = model.predict(x), model.predict(v)
                if not np.isfinite(train_prediction).all() or not np.isfinite(val_prediction).all():
                    raise ValueError("Model produced a nonfinite prediction")
                artifact = {"model_name": name, "outer_fold": fid, "settings": settings,
                            "preprocessing_and_coefficients": model.record()}
                file = models / f"fold_{fid}_{name}.json"
                file.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n")
                reloaded = LinearModel.restore(json.loads(file.read_text())["preprocessing_and_coefficients"])
                if not np.array_equal(reloaded.predict(v), val_prediction):
                    raise ValueError("Serialized model failed exact validation replay")
                predictions[name][val] = val_prediction
                coef = {spec.name: value for spec, value in zip(model.transforms, model.coefficients)}
                detail["models"][name] = {
                    "settings": settings, "training_events": len(y), "events_used_to_fit": fitted_rows,
                    "validation_events": len(vy), "intercept": model.intercept, "coefficients": coef,
                    "positive_coefficients": sorted(k for k, value in coef.items() if value > 0),
                    "negative_coefficients": sorted(k for k, value in coef.items() if value < 0),
                    "nonzero_coefficients": sum(value != 0 for value in coef.values()),
                    "training_error": scores(y, train_prediction, np.full_like(y, mean)),
                    "validation_error": scores(vy, val_prediction, np.full_like(vy, mean)),
                }
            except Exception as exc:
                record({"stage": "outer_fit", **registration, "status": "failed", "detail": str(exc)})
                raise
            record({"stage": "outer_fit", **registration, "status": "complete", "configuration": settings,
                    "events_used_to_fit": fitted_rows, "validation_events": len(vy)})
        fold_details.append(detail)
    selection = panel.validation != 0
    if any(not np.array_equal(np.isfinite(p), selection) for p in predictions.values()):
        raise ValueError("Pooled forecasts must share exactly the frozen eligible validation cohort")
    return predictions, fold_details


def run_linear_study(data_dir, output):
    from alpha_engine.features.linear_metrics import evaluate

    start = perf_counter()
    policy, digest = read_registration()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "registration.json").write_text(json.dumps({
        "protocol_sha256": digest, "registered_candidates": policy,
        "python": platform.python_version(), "numpy": np.__version__, "pyarrow": pa.__version__,
        "backend": "NumPy centered Gram solve and cyclic coordinate descent with active-orthant refinement", "thread_budget": 1,
    }, indent=2) + "\n")
    pa.set_cpu_count(1)
    finish = output / "report.json"
    sequence = 0
    with (output / "experiments.jsonl").open("x", encoding="utf-8", buffering=1) as ledger:
        def record(entry):
            nonlocal sequence
            sequence += 1
            ledger.write(json.dumps({"sequence": sequence, **entry}, default=str, allow_nan=False) + "\n")

        record({"stage": "registration", "status": "complete", "protocol_sha256": digest})
        try:
            panel, protocol = load_panel(data_dir, policy)
            (output / "dataset_audit.json").write_text(json.dumps(panel.audit, indent=2, default=str, allow_nan=False) + "\n")
            record({"stage": "dataset_audit", "status": "complete", "events": len(panel.rows)})
            predictions, folds = fit_all(panel, policy, protocol, output, record)
            metrics = evaluate(panel, predictions, folds, policy, protocol)
            valid = np.flatnonzero(panel.validation)
            names = ("event_id", "cik", "decision_session", "decision_at", "label_available_at_30")
            rows = {name: [panel.rows[i][name] for i in valid] for name in names}
            pq.write_table(pa.table({**rows, "fold_id": [int(panel.validation[i]).bit_length()-1 for i in valid],
                                     TARGET: panel.target[valid], **{name: p[valid] for name, p in predictions.items()}}),
                           output / "validation_predictions.parquet", compression="zstd")
            report = {"protocol_version": policy["version"], "registration_sha256": digest, "target": TARGET,
                      "mode": policy["mode"], "holdout_start": HOLDOUT_START, "holdout_outcomes_read": False,
                      "dataset_audit": panel.audit, "folds": folds, **metrics, "runtime_seconds": round(perf_counter()-start, 4),
                      "peak_rss_bytes": peak_rss_bytes(), "cost_usd": 0, "data_provider_requests": 0, "runtime_llm_calls": 0,
                      "artifacts_bytes_before_report": sum(path.stat().st_size for path in output.rglob("*") if path.is_file()),
                      "disk_free_bytes": shutil.disk_usage(output).free, "experiment_records_before_completion": sequence}
            finish.write_text(json.dumps(report, default=str, indent=2, allow_nan=False) + "\n")
        except BaseException as exc:
            record({"stage": "study", "status": "failed", "exception": type(exc).__name__, "detail": str(exc)})
            raise
        record({"stage": "study", "status": "complete", "validation_events": report["validation_events"]})
    return {"validation_events": report["validation_events"], "advancement": report["advancement"]["any_pass"],
            "holdout_outcomes_read": False, "report": str(finish), "runtime_seconds": report["runtime_seconds"],
            "peak_rss_bytes": report["peak_rss_bytes"], "cost_usd": 0}
