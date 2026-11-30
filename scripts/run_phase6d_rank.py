"""Register and evaluate one formation-first 60-session ranking study."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from datetime import date
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.linear_metrics import top_weights
from alpha_engine.features.linear_models import design, fit_transforms
from alpha_engine.features.pead_evidence import digest
from alpha_engine.features.phase6a_inputs import (
    folds_for, policy_for, prepare, prices, readiness, request_digest,
)
from alpha_engine.features.phase6a_metrics import block_summary, masks_and_boot, summarize, weighted_effect
from alpha_engine.features.regimes import ranks
from alpha_engine.features.research_benchmark import disjoint_count
from alpha_engine.features.research_universe import LOCK, load
from alpha_engine.features.return_labels import plan_window
from alpha_engine.features.study_stats import Effect, day_groups, ic_effect

ARM_NAMES = ("equal_weight", "momentum", "raw_additive", "rank_additive", "rank_interaction")


def percentiles(values):
    return (ranks(values) + 0.5) / len(values) - 0.5


def current_ranks(matrix, dates):
    transformed = np.empty_like(matrix)
    for _, indices in day_groups(dates, np.ones(len(dates), bool)):
        transformed[indices] = np.column_stack([percentiles(col[indices]) for col in matrix.T])
    return transformed


def fit_rank(raw, target, dates, train, predict, names, policy):
    """Fit clipping, scaling and an equal-month penalized rank regression on mature labels."""
    train_target = target[train]
    train_dates = dates[train]
    scores = np.empty(len(train_target))
    weights = np.empty_like(scores)
    for _, ix in day_groups(train_dates, np.isfinite(train_target)):
        scores[ix] = percentiles(train_target[ix])
        weights[ix] = 1 / len(ix)
    weights /= weights.sum()
    observations = dict(zip(names, raw[train].T, strict=True))
    transforms = fit_transforms(observations, names, policy, indicators=False)
    if len(transforms) != len(names):
        raise ValueError("Registered feature lacks variation or train support")
    x = design(observations, transforms)
    offset = weights @ x
    center = float(weights @ scores)
    centered = x - offset
    gram = centered.T @ (centered * weights[:, None]) + policy["penalty"] * np.eye(len(names))
    coefficients = np.linalg.solve(gram, centered.T @ (weights * (scores - center)))
    prediction = design(dict(zip(names, raw[predict].T, strict=True)), transforms)
    return (prediction - offset) @ coefficients + center, {
        "coefficients": dict(zip(names, map(float, coefficients), strict=True)),
        "transforms": [asdict(t) for t in transforms],
    }


def prepare_study(settings, store, policy, policy_path):
    if policy["lock"] != str(LOCK) or policy["horizon"] != 60 or policy["embargo_sessions"] != 5:
        raise ValueError("Unexpected historical evaluation bounds")
    if set((policy["primary"], *policy["controls"])) != set(ARM_NAMES):
        raise ValueError("Unexpected ranking arms")
    prior = prepare(settings, store, policy_for(settings))
    prior_path = settings.data_dir/"reports/phase6a/registration.json"
    if json.loads(json.dumps(prior["manifest"], default=str)) != load(prior_path):
        raise ValueError("Phase 6A evidence or requests differ from its registered receipt")
    calendar = prior["calendar"]
    keys = lambda r: (r["decision_session"], r["security_id"])
    names = policy["feature_names"]
    cohort = []
    for row in sorted(prior["rows"], key=keys):
        if not (row["momentum_formation_supported"] and plan_window(calendar, row["decision_session"], 60).mature):
            continue
        dollars = row["vendor_daily_median_dollar_volume_20"]
        if not dollars or not np.isfinite(dollars) or dollars <= 0:
            continue
        values = {**row, "log_vendor_dollar_volume_20": float(np.log(dollars))}
        if all(values[key] is not None and np.isfinite(values[key]) for key in names):
            cohort.append(values)
    raw = np.array([[r[name] for name in names] for r in cohort])
    dates = np.array([calendar[2][r["decision_session"]] for r in cohort])
    windows = [plan_window(calendar, r["decision_session"], 60) for r in cohort]
    by_key = dict(zip(map(keys, prior["ml"]), prior["ml_requests"], strict=True))
    request_indices = [i for i, row in enumerate(cohort) if keys(row) in by_key]
    requests = [by_key[keys(cohort[i])] for i in request_indices]
    if any(req[0].window != windows[i] or not req[0].window.mature
           for req, i in zip(requests, request_indices, strict=True)):
        raise ValueError("Mark request escaped its formation window")
    eligible = np.zeros(len(cohort), bool)
    eligible[request_indices] = True
    folds = folds_for(cohort, windows, calendar, policy)
    gate = readiness(cohort, windows, folds, policy, eligible)
    if not gate["passed"]:
        raise ValueError("Existing mature mark requests fail exploratory readiness")
    checks = sha256()
    for row, x, window in zip(cohort, raw, windows, strict=True):
        checks.update(json.dumps([keys(row), row["cik"], asdict(window), x.tolist()], default=str).encode()+b"\n")
    manifest = {
        "version": policy["version"], "protocol_sha256": digest(policy_path),
        "runner_sha256": digest(Path(__file__)), "phase6a_registration_sha256": digest(prior_path),
        "formation_digest": checks.hexdigest(), "formation_rows": len(cohort),
        "formation_by_date": dict(Counter(str(r["decision_session"]) for r in cohort)),
        "registered_marks": len(requests), "registered_marks_digest": request_digest(
            [cohort[i] for i in request_indices], requests),
        "readiness_before_label_access": gate,
        "feature_availability": {name: {k: summary[k] for k in (
            "group", "usable_rows", "core_rows_present", "largest_pair_correlation_with_registered")}
            for name, summary in prior["audit"]["audit"].items()},
        "catalogue_count": prior["audit"]["catalogue_count"],
        "validation_labels_read_at_registration": False,
    }
    return manifest, cohort, raw, dates, windows, requests, request_indices, folds, calendar, prior["context"]


def scored_weights(score, observed, fraction):
    formation = top_weights(score, fraction)
    retained = float(formation[observed].sum())
    if retained <= 0.0:
        raise ValueError("A registered basket retained no priced names")
    return formation, formation[observed] / retained, max(0.0, 1.0 - retained)


def paired_ic(a, b):
    common = np.isfinite(a.daily) & np.isfinite(b.daily)
    ai, bi = common[a.session], common[b.session]
    if not np.array_equal(a.session[ai], b.session[bi]) or not np.array_equal(a.issuer[ai], b.issuer[bi]):
        raise ValueError("Ranking comparison lost matched support")
    return Effect(np.where(common, a.daily-b.daily, np.nan), a.session[ai], a.issuer[ai],
                  a.contribution[ai]-b.contribution[bi], np.where(common, a.event_count, 0))


def downside(months, cost):
    arr = np.array([r["gross_price"] for r in months])-cost/10000
    n = max(1, int(np.ceil(len(arr)*0.1)))
    end = date.min
    chosen = []
    for row in months:
        if row["entry"] > end:
            chosen.append(row["gross_price"]-cost/10000)
            end = row["exit"]
    path = np.r_[1., np.cumprod(1+np.array(chosen))]
    return {"worst_month": float(arr.min()), "negative_month_fraction": float((arr<0).mean()),
            "worst_decile_mean": float(np.sort(arr)[:n].mean()), "disjoint_holds": len(chosen),
            "endpoint_max_drawdown": float(np.min(path/np.maximum.accumulate(path)-1))}


def evaluate_study(store, prepared, policy, output):
    manifest, rows, raw, dates, windows, requests, request_indices, folds, calendar, context = prepared
    mark_rows = [rows[i] for i in request_indices]
    marks = prices(store, mark_rows, requests)
    asset, iwm = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for i, mark in zip(request_indices, marks, strict=True):
        if mark is not None:
            asset[i], iwm[i] = mark["asset"], mark["IWM"]
    target = asset - iwm
    observed = np.isfinite(target)
    gate = readiness(rows, windows, folds, policy, observed)
    if not gate["passed"]:
        raise ValueError("Marked observations fail the registered readiness floor")
    feature_names = policy["feature_names"]
    ranked = current_ranks(raw, dates)
    lhs, rhs = (feature_names.index(name) for name in policy["interaction"])
    interaction = np.column_stack((ranked, ranked[:, lhs]*ranked[:, rhs]))
    data = {"raw_additive": raw, "rank_additive": ranked, "rank_interaction": interaction}
    score = {name: np.full(len(rows), np.nan) for name in ARM_NAMES}
    actual_rank = np.full(len(rows), np.nan)
    for _, ix in day_groups(dates, observed):
        actual_rank[ix] = percentiles(target[ix])
    fold_ids = np.full(len(rows), -1, dtype=int)
    fit_records = []
    for j, fold in enumerate(folds):
        train = fold["train"] & observed
        forecast = fold["validation"]
        fold_ids[forecast] = j
        score["equal_weight"][forecast] = 0
        score["momentum"][forecast] = raw[forecast, 0]
        result = {"fold": str(fold["start"]), "models": {}}
        for arm, matrix in data.items():
            names = feature_names + (["momentum_x_margin"] if arm == "rank_interaction" else [])
            score[arm][forecast], result["models"][arm] = fit_rank(matrix, target, dates, train, forecast, names, policy)
        fit_records.append(result)
    if not all(np.isfinite(v[fold_ids>=0]).all() for v in score.values()):
        raise ValueError("Nonfinite validation forecasts")
    use = np.flatnonzero((fold_ids>=0)&observed)
    common_rows = [rows[i] for i in use]
    sessions, issuers, size, boot = masks_and_boot(common_rows, calendar, policy)
    groups = dict(day_groups(dates, fold_ids>=0))
    minimum = policy["minimum_common_names_per_date"]
    arm_weights = {}
    ic = {}
    summary = {}
    selected_months = sorted({windows[i].decision: windows[i] for i in use}.values(), key=lambda w: w.decision)
    holds = disjoint_count(selected_months)
    if len(set(sessions)) != len(groups) or any(n < minimum for n in Counter(sessions).values()):
        raise ValueError("A validation month lacks the matched breadth floor")
    prediction_rows = [{"security_id": r["security_id"], "cik": r["cik"],
                        "decision": r["decision_session"], "entry": windows[i].entry,
                        "exit": windows[i].exit, "maturity": windows[i].maturity,
                        "fold": int(fold_ids[i])+1, "marked": bool(observed[i]),
                        "stock_price_return": float(asset[i]) if observed[i] else None,
                        "iwm_price_return": float(iwm[i]) if observed[i] else None}
                       for i, r in enumerate(rows) if fold_ids[i]>=0]
    for name, prediction in score.items():
        matched = prediction[use]
        ic[name] = ic_effect(matched, target[use], sessions, issuers, size, minimum)
        w = np.zeros(len(use))
        before = np.zeros(len(rows))
        monthly = []
        for day, ix in day_groups(sessions, np.ones(len(use), bool)):
            source = groups[day]
            original, retained, missing = scored_weights(prediction[source], observed[source], policy["fraction"])
            if not np.array_equal(source[observed[source]], use[ix]):
                raise ValueError("Formation and marking keys differ")
            w[ix], before[source] = retained, original
            i = use[ix[0]]
            window = windows[i]
            monthly.append({"decision": window.decision, "entry": window.entry, "exit": window.exit,
                            "fold": int(fold_ids[i])+1, "gross_price": float(retained@asset[use[ix]]),
                            "iwm_relative": float(retained@target[use[ix]]), "unpriced_formation_weight": missing,
                            "formation_names": len(source), "marked_names": len(ix),
                            "spy_trend": "above" if context[window.decision]["spy_distance_to_sma_200"]>=0 else "below"})
        for i, record in zip(np.flatnonzero(fold_ids>=0), prediction_rows, strict=True):
            record[f"score_{name}"] = float(prediction[i])
            record[f"formed_weight_{name}"] = float(before[i])
        arm_weights[name] = w
        relative = weighted_effect(target[use], sessions, issuers, size, lambda ix: (w[ix], np.zeros(len(ix))))
        abs_mean = float(np.mean([r["gross_price"] for r in monthly]))
        excess = float(np.mean([r["iwm_relative"] for r in monthly]))
        err = None if name=="momentum" else float(np.mean([
            np.mean((matched[ix]-actual_rank[use[ix]])**2)
            for _, ix in day_groups(sessions, np.ones(len(use), bool))]))
        summary[name] = {"rank_ic": block_summary(boot, ic[name], calendar, 60),
                         "gross_top_price_return": abs_mean,
                         "top_iwm_excess": block_summary(boot, relative, calendar, 60),
                         "rank_percentile_mse": err,
                         "mean_unpriced_formation_weight": float(np.mean([r["unpriced_formation_weight"] for r in monthly])),
                         "costs": {str(bp): {"net_price": abs_mean-bp/10000, "net_iwm_excess": excess-bp/10000}
                                   for bp in policy["cost_bps"]},
                         "downside": downside(monthly, policy["primary_cost_bps"]), "monthly": monthly}
    trends = {i: "above" if value >= 0 else "below" for i, day in enumerate(calendar[0][:size])
              if (value := context.get(day, {}).get("spy_distance_to_sma_200")) is not None}
    comparisons = {}
    for a, b in (("rank_interaction","momentum"), ("rank_interaction","equal_weight"),
                 ("momentum","equal_weight"), ("rank_additive","raw_additive"), ("rank_interaction","rank_additive")):
        left, right = arm_weights[a], arm_weights[b]
        effect = weighted_effect(target[use], sessions, issuers, size, lambda ix: (left[ix], right[ix]))
        inc = paired_ic(ic[a], ic[b]) if b!="equal_weight" else None
        contrasts = {str(j+1): summarize(boot, effect, np.isin(np.arange(size), sessions[fold_ids[use]==j]), 60)
                     for j in range(len(folds))}
        trend = {name: summarize(boot, effect, np.array([trends.get(i)==name for i in range(size)]), 60)
                 for name in ("above", "below")}
        comparisons[f"{a}_minus_{b}"] = {
            "top_lift": block_summary(boot, effect, calendar, 60),
            "rank_ic_increment": block_summary(boot, inc, calendar, 60) if inc is not None else None,
            "fold_lift": contrasts, "spy_trend_lift": trend,
        }
    primary = summary[policy["primary"]]
    comp = comparisons[f'{policy["primary"]}_minus_momentum']
    ic_delta, lift = (comp[key]["primary"] for key in ("rank_ic_increment", "top_lift"))
    gates = {
        "enough_independent_holds": holds >= policy["minimum_confirmation_holds"],
        "material_ic_increment": ic_delta["effect"] is not None and ic_delta["effect"] >= policy["material_rank_ic_increment"],
        "material_top_lift": lift["effect"] is not None and lift["effect"] >= policy["material_top_lift_bps"]/10000,
        "positive_paired_lower_bounds": all(x["interval_95"] is not None and x["interval_95"][0]>0 for x in (ic_delta,lift)),
        "positive_folds": sum(x["effect"] is not None and x["effect"]>0 for x in comp["fold_lift"].values()) >= policy["minimum_positive_folds"],
        "positive_lift_vs_equal_weight": (comparisons[f'{policy["primary"]}_minus_equal_weight']["top_lift"]["primary"]["effect"] or 0) > 0,
        "positive_net_hurdle": primary["costs"][str(policy["primary_cost_bps"])]["net_iwm_excess"]>0,
    }
    pq.write_table(pa.Table.from_pylist(prediction_rows), output/"predictions.parquet", compression="zstd")
    return {"status": "advance" if all(gates.values()) else "do_not_advance",
            "registration_sha256": digest(output/"registration.json"), "gates": gates,
            "after_price_readiness": gate, "n_formed": len(prediction_rows), "n_marked": len(use),
            "price_requests": len(requests), "prices_missing_on_eligible_requests": sum(m is None for m in marks),
            "last_maturity": max(windows[i].maturity for i in use), "disjoint_holds": holds,
            "fits": fit_records, "arms": summary, "comparisons": comparisons}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "evaluate"))
    parser.add_argument("--protocol", type=Path, default=Path("config/phase6d_rank_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("data/reports/phase6d_rank"))
    args = parser.parse_args()
    policy = load(args.protocol)
    settings = load_settings(Path("config/settings.yaml"))
    started = perf_counter()
    frozen = args.output/"registration.json"
    if args.stage == "evaluate" and not frozen.is_file():
        raise ValueError("Register predictor-only experiment before evaluation")
    with Store(settings.data_dir, settings.batch_size, resources=settings.storage, read_only=True) as store:
        payload = prepare_study(settings, store, policy, args.protocol)
        registered = json.loads(json.dumps(payload[0], default=str))
        if args.stage == "register":
            args.output.mkdir(parents=True, exist_ok=False)
            save_json(frozen, registered)
            result = {k: v for k, v in registered.items() if k not in ("feature_availability","formation_by_date")}
        else:
            if registered != load(frozen) or any((args.output/name).exists() for name in ("results.json","predictions.parquet")):
                raise ValueError("Registration changed or output already exists")
            result = evaluate_study(store, payload, policy, args.output)
            save_json(args.output/"results.json", result)
            result = {k:v for k,v in result.items() if k not in ("arms","fits","comparisons")}
    measurement = {"seconds": round(perf_counter()-started,3), "peak_rss_bytes": peak_rss_bytes(), "cost_usd": 0}
    save_json(args.output/f"{args.stage}_resources.json", measurement)
    print(json.dumps({**result, **measurement}, indent=2, default=str))


if __name__ == "__main__":
    main()
