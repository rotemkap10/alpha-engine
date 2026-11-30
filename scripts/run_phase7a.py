"""Register and evaluate the local, formation-first IWM outperformance experiment."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import fcntl
import json
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features import classification, phase6a_inputs, return_labels
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.linear_metrics import top_weights
from alpha_engine.features.pead_evidence import digest
from alpha_engine.features.phase6a_inputs import folds_for, policy_for, prepare, prices, readiness, request_digest, support
from alpha_engine.features.phase6a_metrics import block_summary, masks_and_boot, mean_effect, weighted_effect
from alpha_engine.features.research_benchmark import disjoint_count
from alpha_engine.features.research_universe import LOCK, load
from alpha_engine.features.return_labels import plan_window
from alpha_engine.features.study_stats import day_groups, ic_effect
from run_phase6d_rank import downside, paired_ic, scored_weights

POLICY = Path("config/phase7a_classification_v1.json")
REGISTRY = Path("docs/PHASE_7A_EXPERIMENT_REGISTRY.md")
ARMS = ("training_probability", "momentum", "logistic_market", "logistic_combined", "xgboost")


def row_key(row):
    return row["decision_session"], row["security_id"]


def verify_fold_bounds(gate):
    for fold in gate["folds"]:
        if not fold["passed"] or not (fold["last_train_maturity"] < fold["train_maturity_before"]
                                    < fold["start"] < fold["first_validation_entry"]):
            raise ValueError("Training maturity or validation entry escaped its registered fold")


def input_panel(settings, store, policy):
    parent = policy_for(settings)
    parent_receipt = settings.data_dir / "reports/phase6a/registration.json"
    if (policy["lock"] != str(LOCK) or policy["horizon"] != 60 or policy["entry_delay_sessions"] != 1
        or policy["target"] != "asset_60_session_price_return_strictly_exceeds_iwm"
        or policy["date_bounds"] != parent["date_bounds"] or policy["embargo_sessions"] != parent["embargo_sessions"]
        or digest(phase6a_inputs.POLICY) != policy["phase6a_policy_sha256"]
        or digest(parent_receipt) != policy["phase6a_registration_sha256"]):
        raise ValueError("Study policy differs from the existing 60-session lock")
    prior = prepare(settings, store, parent)
    if json.loads(json.dumps(prior["manifest"], default=str)) != load(parent_receipt):
        raise ValueError("Historical source, cohort or return requests changed")
    calendar = prior["calendar"]
    months = {r["decision_session"]: plan_window(calendar, r["decision_session"], 60) for r in prior["rows"]}
    source = {row_key(r): jobs for r, jobs in zip(prior["ml"], prior["ml_requests"], strict=True)}
    rows, windows, requests, indices = [], [], [], []
    for r in sorted(prior["rows"], key=row_key):
        window = months[r["decision_session"]]
        cash_volume = r["vendor_daily_median_dollar_volume_20"]
        if not (window.mature and r["momentum_formation_supported"] and cash_volume is not None
                and np.isfinite(cash_volume) and cash_volume > 0):
            continue
        features = {**r, "log_vendor_dollar_volume_20": float(np.log(cash_volume))}
        if not all(features[k] is not None and np.isfinite(features[k]) for k in policy["rank_features"]):
            continue
        context = prior["context"][r["decision_session"]]
        if not context["context_available_at"] < r["decision_at"]:
            raise ValueError("Detected post-decision context")
        if row_key(r) in source:
            jobs = source[row_key(r)]
            if jobs[0].window != window or jobs[0].benchmark.security_id != "seed-iwm":
                raise ValueError("Unexpected window or benchmark in frozen request")
            requests.append(jobs)
            indices.append(len(rows))
        rows.append({**features, **{k: context[k] for k in policy["market_context"]}})
        windows.append(window)
    if len(requests) != len(source):
        raise ValueError("Formation lost a Phase 6A compatible row")
    names = policy["rank_features"] + policy["market_context"]
    raw = {k: np.array([r[k] for r in rows], dtype=float) for k in names}
    if not all(np.isfinite(v).all() for v in raw.values()):
        raise ValueError("Nonfinite selected predictor in formation")
    dates = np.array([calendar[2][r["decision_session"]] for r in rows])
    arrays = {k: classification.within_month_ranks(raw[k], dates) if k in policy["rank_features"] else raw[k] for k in names}
    arrays["raw_momentum"] = raw["raw_252_21_price_momentum"]
    folds = folds_for(rows, windows, calendar, policy)
    structural = np.zeros(len(rows), dtype=bool)
    structural[indices] = True
    gate = readiness(rows, windows, folds, policy, structural)
    verify_fold_bounds(gate)
    scored_at = np.logical_or.reduce([f["validation"] for f in folds])
    seen = Counter(r["decision_session"].isoformat() for r, include in zip(rows, structural & scored_at, strict=True) if include)
    if not gate["passed"] or not seen or min(seen.values()) < policy["minimum_names_per_rank_date"]:
        raise ValueError("Predictor-only support falls below exploratory thresholds")
    check = sha256()
    for i, (r, w) in enumerate(zip(rows, windows, strict=True)):
        item = [row_key(r), r["cik"], r["decision_at"], r["snapshot_id"], asdict(w),
                [float(raw[k][i]) for k in names], [float(arrays[k][i]) for k in names],
                [[bool(f["train"][i]), bool(f["validation"][i])] for f in folds]]
        check.update((json.dumps(item, default=str, separators=(",", ":")) + "\n").encode())
    broad = [r for r in prior["rows"] if r["path_60"]]
    broad_windows = {months[r["decision_session"]] for r in broad}
    manifest = {
        "version": policy["version"], "registration_sha256": digest(POLICY), "registry_document_sha256": digest(REGISTRY),
        "source_receipt_sha256": digest(parent_receipt), "input_hashes": parent["input_sha256"],
        "implementation_sha256": {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in (Path(__file__), Path("scripts/run_phase6d_rank.py"),
                                       Path(classification.__file__), Path(phase6a_inputs.__file__), Path(return_labels.__file__))},
        "formation_values_and_masks_sha256": check.hexdigest(),
        "compatible_request_sha256": request_digest([rows[i] for i in indices], requests),
        "eligible_before_pricing": support(rows, structural),
        "formation": support(rows, np.ones(len(rows), dtype=bool)), "oos_formation": support(rows, scored_at),
        "matched_breadth_by_validation_date": dict(seen), "readiness": gate,
        "downside_path_feasibility": {"structural_phase5d_rows": len(broad),
                                     "issuers": len({r["cik"] for r in broad}),
                                     "months": len(broad_windows), "disjoint_holds": disjoint_count(broad_windows),
                                     "candidate_threshold": policy["planned_future_downside_cutoff"], "downside_labels_constructed": False},
        "numeric_outcomes_accessed_in_registration": False,
    }
    audit = {**prior["audit"], "selected_features": names,
             "formation_and_scored_breadth": {str(calendar[0][d]): {"formation": len(ix), "compatible": int(structural[ix].sum())}
                                              for d, ix in day_groups(dates, np.ones(len(rows), dtype=bool))},
             "raw_formation_pearson": np.corrcoef([raw[k] for k in names]).tolist(),
             "transformed_formation_pearson": np.corrcoef([arrays[k] for k in names]).tolist(),
             "transform_coverage": {k: {"rows": int(np.isfinite(arrays[k]).sum()),
                                        "unique_within_month_fraction": float(np.mean([len(np.unique(raw[k][ix])) / len(ix)
                                        for _, ix in day_groups(dates, np.ones(len(rows), dtype=bool))]))} for k in names}}
    return manifest, audit, rows, windows, arrays, indices, requests, dates, folds, calendar, prior["context"]


def proper_losses(y, probability, epsilon):
    clipped = np.clip(probability, epsilon, 1 - epsilon)
    return (y - probability)**2, -y * np.log(clipped) - (1 - y) * np.log1p(-clipped)


def evaluate_arms(rows, windows, dates, calendars, context, probability, scores, fold_ids, asset, iwm, policy):
    observed = (fold_ids > 0) & np.isfinite(asset) & np.isfinite(iwm)
    use = np.flatnonzero(observed)
    validation = np.flatnonzero(fold_ids > 0)
    relative = asset[use] - iwm[use]
    labels = (relative > 0).astype(int)
    source_dates = dict(day_groups(dates, fold_ids > 0))
    selected_rows = [rows[i] for i in use]
    sessions, issuers, size, boot = masks_and_boot(selected_rows, calendars, policy)
    years = np.array([r["decision_session"].year for r in selected_rows])
    child = fold_ids[use]
    all_obs = np.ones(len(use), dtype=bool)
    weights, errors, ic, metrics, cost_rows = {}, {}, {}, {}, {}
    record = [{"security_id": rows[i]["security_id"], "cik": rows[i]["cik"], "decision": windows[i].decision,
               "decision_at": rows[i]["decision_at"], "entry": windows[i].entry, "exit": windows[i].exit,
               "maturity": windows[i].maturity, "fold": int(fold_ids[i]), "marked": bool(observed[i]),
               "stock_price_return": float(asset[i]) if observed[i] else None,
               "iwm_price_return": float(iwm[i]) if observed[i] else None,
               "iwm_relative_return": float(asset[i]-iwm[i]) if observed[i] else None,
               "class_label": int(asset[i] > iwm[i]) if observed[i] else None} for i in validation]
    for name, prob in probability.items():
        score = scores[name]
        p, ranking = prob[use], score[use]
        summary = classification.binary_scores(labels, p, ranking, policy, excess=relative)
        summary["folds"] = {str(i): classification.binary_scores(labels[child == i], p[child == i], ranking[child == i], policy,
                              excess=relative[child == i]) for i in sorted(set(child))}
        summary["years"] = {str(y): classification.binary_scores(labels[years == y], p[years == y], ranking[years == y], policy,
                              excess=relative[years == y]) for y in sorted(set(years))}
        ic[name] = ic_effect(ranking, relative, sessions, issuers, size, policy["minimum_names_per_rank_date"])
        errors[name] = proper_losses(labels, p, policy["probability_epsilon"])
        summary["rank_ic"] = block_summary(boot, ic[name], calendars, 60)
        output_weight = np.zeros(len(use))
        formation_weight = np.zeros(len(rows))
        months = []
        for day, ix in day_groups(sessions, all_obs):
            formation = source_dates[day]
            marked = observed[formation]
            if not np.array_equal(formation[marked], use[ix]):
                raise ValueError("Scored and formed rows lost key agreement")
            top, kept, unpriced = scored_weights(score[formation], marked, policy["fraction"])
            output_weight[ix] = kept
            formation_weight[formation] = top
            quintiles = []
            previous = np.zeros(len(formation))
            for k in range(1, 6):
                cumulative = top_weights(score[formation], k/5) * (k/5)
                bucket = np.maximum(0, cumulative - previous)[marked]
                covered = bucket.sum()
                quintiles.append({"iwm_relative": float(bucket @ relative[ix] / covered),
                                  "outperformance_frequency": float(bucket @ labels[ix] / covered)} if covered > 0 else None)
                previous = cumulative
            i = use[ix[0]]
            w = windows[i]
            months.append({"decision": w.decision, "entry": w.entry, "exit": w.exit, "fold": int(fold_ids[i]),
                           "formation_names": len(formation), "marked_names": len(ix),
                           "spy_trend": "above" if context[w.decision]["spy_distance_to_sma_200"] >= 0 else "below",
                           "gross_price": float(kept @ asset[use[ix]]), "iwm_relative": float(kept @ relative[ix]),
                           "selected_outperformance_frequency": float(kept @ labels[ix]),
                           "unpriced_formation_weight": unpriced, "effective_names": float(1 / (kept @ kept)),
                           "quintiles_low_to_high": quintiles[::-1]})
        draws = {}
        for cost in policy["cost_bps"]:
            stress = cost / 10_000
            draws[str(cost)] = {"top_price_net": float(np.mean([m["gross_price"] for m in months]) - stress),
                                "top_iwm_relative_net": float(np.mean([m["iwm_relative"] for m in months]) - stress)}
        totals = defaultdict(float)
        for i, w in zip(use, output_weight, strict=True):
            totals[rows[i]["cik"]] += float(w) / len(months)
        summary.update(monthly=months, costs=draws, downside_at_75_bps=downside(months, policy["primary_cost_bps"]),
                       largest_cumulative_issuer_weight=max(totals.values()),
                       mean_effective_names=float(np.mean([m["effective_names"] for m in months])),
                       mean_unpriced_formation_weight=float(np.mean([m["unpriced_formation_weight"] for m in months])),
                       top_iwm_relative=block_summary(boot, weighted_effect(relative, sessions, issuers, size,
                           lambda ix: (output_weight[ix], np.zeros(len(ix)))), calendars, 60),
                       quintiles_low_to_high=[{key: float(np.mean([m["quintiles_low_to_high"][i][key] for m in months
                           if m["quintiles_low_to_high"][i] is not None])) for key in ("iwm_relative", "outperformance_frequency")}
                           for i in range(5)])
        for i, r in zip(validation, record, strict=True):
            r[f"probability_{name}"] = float(prob[i])
            r[f"score_{name}"] = float(score[i])
            r[f"formation_weight_{name}"] = float(formation_weight[i])
        weights[name], metrics[name], cost_rows[name] = output_weight, summary, months

    def relative_effect(a, b):
        return weighted_effect(relative, sessions, issuers, size, lambda ix: (weights[a][ix], weights[b][ix]))

    pairs = {}
    comparisons = [(a, b) for a in ARMS[1:] for b in (ARMS[0], "momentum") if a != b]
    comparisons += [("logistic_combined", "logistic_market"), ("xgboost", "logistic_combined")]
    for first, second in comparisons:
        if first not in metrics or second not in metrics:
            continue
        lift = relative_effect(first, second)
        rows_both = list(zip(cost_rows[first], cost_rows[second], strict=True))
        fold_lifts = {str(i): float(np.mean([a["iwm_relative"] - b["iwm_relative"] for a, b in rows_both if a["fold"] == i]))
                      for i in sorted(set(child))}
        trend = {kind: float(np.mean([a["iwm_relative"] - b["iwm_relative"] for a, b in rows_both if a["spy_trend"] == kind]))
                 for kind in sorted({a["spy_trend"] for a, _ in rows_both})}
        pairs[f"{first}_minus_{second}"] = {
            "top_lift": block_summary(boot, lift, calendars, 60), "fold_top_lifts": fold_lifts, "trend_top_lifts": trend,
            "rank_ic_increment": block_summary(boot, paired_ic(ic[first], ic[second]), calendars, 60),
            **{key: block_summary(boot, mean_effect(errors[second][j] - errors[first][j], sessions, issuers, size), calendars, 60)
               for j, key in enumerate(("brier_gain", "log_loss_gain"))}}
    holds = disjoint_count({windows[i] for i in use})
    gates = {}
    for arm in ARMS[2:]:
        if arm not in metrics:
            continue
        comparison = pairs[f"{arm}_minus_momentum"]
        equal = pairs[f"{arm}_minus_training_probability"]
        bounded = [comparison[k][sample]["interval_95"] for k in ("top_lift", "rank_ic_increment")
                   for sample in ("primary", "longer_block")]
        gates[arm] = {"enough_disjoint_holds": holds >= policy["minimum_confirmatory_disjoint_holds"],
                      "material_top_lift": comparison["top_lift"]["primary"]["effect"] >= policy["material_lift_bps"] / 10_000,
                      "material_rank_increment": (comparison["rank_ic_increment"]["primary"]["effect"] or 0) >= policy["material_rank_ic_increment"],
                      "positive_paired_lower_bounds": all(ci and ci[0] > 0 for ci in bounded),
                      "positive_lift_in_folds": sum(v > 0 for v in comparison["fold_top_lifts"].values()) >= policy["minimum_positive_lift_folds"],
                      "beats_equal_weight": equal["top_lift"]["primary"]["effect"] > 0,
                      "positive_net_iwm_excess": metrics[arm]["costs"][str(policy["primary_cost_bps"])]["top_iwm_relative_net"] > 0,
                      "positive_brier_gain": equal["brier_gain"]["primary"]["effect"] > 0}
    return {"models": metrics, "paired": pairs, "advancement": gates, "disjoint_holds": holds,
            "observed_positives": int(labels.sum()), "observed_exact_ties": int((relative == 0).sum()),
            "oos_marked": len(use), "oos_formation": len(validation), "oos_censored_or_missing": len(validation) - len(use),
            "last_scored_maturity": max(windows[i].maturity for i in use)}, record


def evaluate(store, data, policy, output):
    _, _, rows, windows, arrays, indices, requests, dates, folds, calendar, context = data
    asset, iwm = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for i, marked in zip(indices, prices(store, [rows[i] for i in indices], requests), strict=True):
        if marked is not None:
            asset[i], iwm[i] = marked["asset"], marked["IWM"]
    observed = np.isfinite(asset) & np.isfinite(iwm)
    outcome = np.where(observed, (asset > iwm).astype(float), np.nan)
    support_after = readiness(rows, windows, folds, policy, observed)
    verify_fold_bounds(support_after)
    stats = {"actual_support": support_after, "priced": int(observed.sum()), "request_missing": len(indices)-int(observed.sum()),
             "holdout_marks_read": False, "statistical_class_floor": policy["min_class_rows_per_fold"]}
    all_observed = [Counter(dates[f["validation"] & observed]) for f in folds]
    if not support_after["passed"] or any(not g or min(g.values())<policy["minimum_names_per_rank_date"] for g in all_observed):
        return {**stats, "status": "insufficient_marked_support", "models_fitted": 0}
    balances = []
    for fold in folds:
        balances.append({role: [int(np.count_nonzero(outcome[fold[role] & observed] == y)) for y in (0, 1)]
                         for role in ("train", "validation")})
    stats["class_support_by_fold_negative_positive"] = balances
    if min(v for fold in balances for counts in fold.values() for v in counts) < policy["min_class_rows_per_fold"]:
        return {**stats, "status": "insufficient_class_support", "models_fitted": 0}
    probability = {arm: np.full(len(rows), np.nan) for arm in ARMS}
    rank_score = {arm: np.full(len(rows), np.nan) for arm in ARMS}
    ids = np.zeros(len(rows), dtype=int)
    attempts = []
    for i, fold in enumerate(folds, 1):
        train, validation = fold["train"] & observed, fold["validation"]
        ids[validation] = i
        record = {"fold": i, "decision_start": fold["start"], "models": {}}
        for arm in ARMS:
            started = perf_counter()
            try:
                prob, score, model = classification.predict_arm(arm, arrays, dates, outcome, train, validation, policy)
                if not np.isfinite(prob).all() or not np.isfinite(score).all() or np.any((prob < 0) | (prob > 1)):
                    raise ValueError("Invalid probability or ranking output")
                probability[arm][validation] = prob
                rank_score[arm][validation] = score
                record["models"][arm] = {"status": "fit", "fit_seconds": round(perf_counter() - started, 4), **model}
            except (ArithmeticError, ValueError, RuntimeError, ImportError) as error:
                record["models"][arm] = {"status": "failed", "type": type(error).__name__, "error": str(error)}
        attempts.append(record)
    save_json(output/"model_attempts.json", attempts)
    complete = {arm: p for arm, p in probability.items() if np.isfinite(p[ids > 0]).all()}
    stats["failed_arms"] = [arm for arm in ARMS if arm not in complete]
    if not {"training_probability", "momentum"} <= set(complete):
        return {**stats, "status": "required_baseline_failed"}
    report, predictions = evaluate_arms(rows, windows, dates, calendar, context, complete, rank_score, ids, asset, iwm, policy)
    destination = output/"validation_predictions.parquet"
    temporary = destination.with_suffix(".partial")
    pq.write_table(pa.Table.from_pylist(predictions), temporary, compression="zstd", row_group_size=4096)
    os.replace(temporary, destination)
    return {**stats, **report, "status": "evaluated", "prediction_file": destination.name}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "evaluate"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    started = perf_counter()
    policy = load(POLICY)
    settings = load_settings(Path("config/settings.yaml"))
    output = args.output or settings.data_dir/"reports/phase7a"
    output.mkdir(parents=True, exist_ok=True)
    with (output/"study.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registration = output/"registration.json"
        if args.stage == "evaluate" and not registration.is_file():
            raise ValueError("Freeze study registration before accessing outcomes")
        with Store(settings.data_dir, settings.batch_size, resources=settings.storage, read_only=True) as store:
            data = input_panel(settings, store, policy)
            manifest = json.loads(json.dumps(data[0], default=str))
            if registration.is_file() and load(registration) != manifest:
                raise ValueError("The study registration changed")
            if args.stage == "register":
                if not registration.is_file():
                    save_json(registration, manifest)
                save_json(output/"feature_audit.json", data[1])
                result = {"formation": manifest["formation"], "eligible_before_pricing": manifest["eligible_before_pricing"],
                          "oos_formation": manifest["oos_formation"], "readiness": manifest["readiness"]}
            else:
                report = evaluate(store, data, policy, output)
                save_json(output/"results.json", report)
                result = {key: report.get(key) for key in ("status", "priced", "oos_marked", "failed_arms", "last_scored_maturity")}
        resources = {"runtime_seconds": round(perf_counter() - started, 3), "peak_rss_bytes": peak_rss_bytes(), "cost_usd": 0}
        save_json(output/f"{args.stage}_resources.json", resources)
        print(json.dumps({**result, **resources}, default=str, indent=2))


if __name__ == "__main__":
    main()
