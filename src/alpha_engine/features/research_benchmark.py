"""Outcome-blind readiness and the separately registered price momentum benchmark."""
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date
from itertools import batched
from math import isfinite
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.pead_evidence import digest, frozen_source
from alpha_engine.features.regimes import CLOCK_STEP
from alpha_engine.features.research_universe import (
    BENCHMARKS, DEVELOPMENT, LOCK, MOMENTUM, POLICY, PREDICTOR_FIELDS, Universe,
    action_terms, covering_action_window, hold_presence, identity_ledger, load, market_presence, retained_evidence, grid,
)
from alpha_engine.features.return_labels import Request, evaluate, path_reasons, plan_window
from alpha_engine.features.study_stats import BlockInference, build_effect, ic_effect

BASIS = "split_adjusted_price"


def registration():
    policy, original = load(POLICY), load(MOMENTUM)
    criteria = policy["momentum"]
    if (policy["holdout_exclusive"] != str(LOCK) or policy["development_start"] != str(DEVELOPMENT)
            or (criteria["lookback_sessions"], criteria["skip_sessions"], criteria["holding_sessions"],
                policy["entry_delay_sessions"], policy["comparators"])
            != (original["long_lookback_sessions"], original["skip_sessions"], original["holding_sessions"],
                original["entry_delay_sessions"], [original["primary_comparator"], original["sensitivity_comparator"]])):
        raise ValueError("Research benchmark must preserve the registered momentum schedule")
    return policy


def predictor_rows(path):
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(columns=PREDICTOR_FIELDS, batch_size=4096, use_threads=False):
        for row in batch.to_pylist():
            day = row["decision_session"]
            if not row["start_session"] < row["end_session"] < row["market_observation_session"] < day < LOCK:
                raise ValueError("Archived predictor chronology is invalid")
            if day >= DEVELOPMENT:
                yield row


def summary(rows):
    return {"securities": len({x["security_id"] for x in rows}), "issuer_groups": len({x["cik"] for x in rows if x["cik"]}),
            "security_months": len(rows), "months": len({x["decision_session"] for x in rows})}


def disjoint_count(windows):
    end = None
    n = 0
    for window in sorted(windows, key=lambda w: w.exit):
        if end is None or window.entry > end:
            end, n = window.exit, n+1
    return n


def date_support(rows, windows, criteria):
    groups = defaultdict(list)
    for row in rows:
        groups[row["decision_session"]].append(row)
    dates = sorted(d for d, xs in groups.items() if len(xs) >= criteria["minimum_names_per_month"])
    issuers = {row["cik"] for d in dates for row in groups[d]}
    blocks = disjoint_count([windows[d] for d in dates])
    return {"months_with_minimum_names": len(dates), "issuer_groups_on_qualifying_months": len(issuers),
            "max_names_per_month": max(map(len, groups.values()), default=0), "disjoint_holding_intervals": blocks,
            "passed": (len(dates) >= criteria["minimum_months"] and len(issuers) >= criteria["minimum_issuers"]
                       and blocks >= criteria["minimum_disjoint_holds"]),
            "qualifying_dates": dates, "monthly_names": {str(d): len(xs) for d, xs in sorted(groups.items())}}


def request_for(universe, row, interval, window, comparator, policy, *, basis=BASIS):
    stock = universe.leg(row["security_id"], interval.symbol, window, interval=interval)
    index = universe.leg(BENCHMARKS[comparator], comparator, window)
    return Request(window, stock, index, basis, round_trip_bps=tuple(policy["cost_bps"]))


def classify_stage(candidates, universe, calendar, windows, presence, policy):
    formed = []
    stages = Counter()
    template = policy["momentum"]
    for row in candidates:
        interval, why = universe.formation(row)
        stages[why or "formation_supported"] += 1
        if not interval:
            continue
        window = windows[row["decision_session"]]
        common = hold_presence(calendar, window, presence, row["security_id"])
        sides = {}
        for benchmark, sid in BENCHMARKS.items():
            req = request_for(universe, row, interval, window, benchmark, policy)
            reasons = path_reasons(req) + common + tuple(f"{benchmark}:{r}" for r in
                       hold_presence(calendar, window, presence, sid))
            sides[benchmark] = tuple(dict.fromkeys(reasons))
        formed.append({**row, "interval": interval, "window": window, "path_reasons": sides})

    mature = [r for r in formed if r["window"].mature]
    unmarked = [r for r in mature if not any(reason.startswith("asset:") or ":" not in reason
                                          for reason in r["path_reasons"]["IWM"])]
    benchmarks = {name: [r for r in mature if not r["path_reasons"][name]] for name in BENCHMARKS}
    paired = [r for r in benchmarks["SPY"] if not r["path_reasons"]["IWM"]]
    counters = {name: dict(Counter(reason for row in formed for reason in row["path_reasons"][name]))
                for name in BENCHMARKS}
    return formed, {"formation": summary(formed), "formation_first_reason": dict(stages),
                    "mature_formation": summary(mature), "compatible_stock_open_paths": summary(unmarked),
                    "matched_compatible_paths": {name: summary(rows) for name, rows in benchmarks.items()},
                    "maturity_censored_before_any_price_request": len(formed)-len(mature),
                    "holding_reasons_overlapping": counters, "formation_readiness": date_support(mature, windows, template),
                    "paired_benchmark_readiness": date_support(paired, windows, template)}


def fundamental_presence(store, rows):
    keys = set()
    for batch in batched(rows, 256):
        panel = pa.Table.from_pylist([{"sid": r["security_id"], "cik": r["cik"], "at": r["decision_at"]}
                                      for r in batch])
        store.db.register("phase5a_financial_dates", panel)
        try:
            values = store.db.execute("""
                SELECT DISTINCT d.sid,d.at FROM phase5a_financial_dates d
                JOIN fundamental_feature_snapshots f ON f.cik=d.cik AND f.available_at<d.at
                WHERE f.mode='exploratory' AND f.period_end>=cast(d.at AS DATE)-INTERVAL 190 DAY
                  AND f.revenue_yoy_growth IS NOT NULL AND f.operating_margin IS NOT NULL
            """).fetchall()
            keys.update(values)
        finally:
            store.db.unregister("phase5a_financial_dates")
    return keys


def held_window_flags(calendar, row, universe, presence, policy):
    result = {}
    for horizon in policy["standard_horizons"]:
        window = plan_window(calendar, row["decision_session"], horizon)
        interval = row["interval"]
        stock = universe.leg(row["security_id"], interval.symbol, window, interval=interval)
        sid = row["security_id"]
        days = presence[sid]
        reasons = [*stock.censors]
        if not window.mature:
            reasons.append("maturity_censored_by_holdout_or_invalid")
        elif window.entry not in days or window.exit not in days:
            reasons.append("missing_stock_mark")
        by_leg = {"stock": sorted(set(reasons))}
        for name, benchmark in BENCHMARKS.items():
            req = request_for(universe, row, interval, window, name, policy)
            extra = [flag for flag in path_reasons(req) if flag.startswith("benchmark:")]
            for day in (window.entry, window.exit):
                if window.mature and day not in presence[benchmark]:
                    extra.append(f"{name}:missing_benchmark_mark")
            by_leg[name] = sorted(set(reasons + extra))
        result[str(horizon)] = by_leg
    return result


def base_months(dates, universe, calendar, closes, prior_sessions):
    """Formation layer reusable by experiments with different lookbacks and horizons."""
    days, next_opens, index = calendar
    supported = []
    reasons = Counter()
    for sid, intervals in universe.intervals.items():
        if not intervals:
            continue
        for decision in sorted(dates):
            t = index[decision]
            if t < prior_sessions:
                reasons["short_calendar_warmup"] += 1
                continue
            start, anchor = days[t-prior_sessions], days[t-1]
            interval = universe.identity(sid, start, decision)
            if not interval:
                reasons["insufficient_dated_issue_bookends"] += 1
                continue
            observed = closes.get(sid, set())
            if any(day not in observed for day in days[t-prior_sessions:t]):
                reasons["short_history_or_volume_unavailable"] += 1
                continue
            action = covering_action_window(universe.actions.get(interval.symbol, ()), start, decision)
            _, flags = action_terms(action, universe.official.get(interval.cik, ()), start, decision, formation=True)
            if flags:
                reasons[flags[0]] += 1
                continue
            supported.append({"security_id": sid, "cik": interval.cik, "interval": interval,
                              "decision_session": decision, "decision_at": next_opens[t-1]+CLOCK_STEP,
                              "start_session": start, "market_observation_session": anchor})
    return supported, dict(reasons)


def save_universe(output, formed, finance, universe, policy, calendar, presence, momentum_rows):
    rows = []
    counts = {str(h): {group: [] for group in ("stock", *BENCHMARKS)} for h in policy["standard_horizons"]}
    exclusions = {h: {group: Counter() for group in kinds} for h, kinds in counts.items()}
    momentum = {(row["security_id"], row["decision_session"]): row["path_reasons"] for row in momentum_rows}
    for row in formed:
        flags = held_window_flags(calendar, row, universe, presence, policy)
        for h, kinds in flags.items():
            for name, reasons in kinds.items():
                if not reasons:
                    counts[h][name].append(row)
                exclusions[h][name].update(reasons)
        inherited = momentum.get((row["security_id"], row["decision_session"]))
        rows.append({"security_id": row["security_id"], "cik": row["cik"], "ticker": row["interval"].symbol,
                     "decision_session": row["decision_session"], "decision_at": row["decision_at"],
                     "recent_sec_revenue_and_margin_proxy":
                         (row["security_id"], row["decision_at"]) in finance,
                     "identity_evidence": list(row["interval"].sources),
                     "lookback_start": row["start_session"], "anchor_session": row["market_observation_session"],
                     "path_flags_json": json.dumps(flags, sort_keys=True),
                     "momentum_formation_supported": inherited is not None,
                     "momentum_63_spy_flags": list(inherited["SPY"]) if inherited else None,
                     "momentum_63_iwm_flags": list(inherited["IWM"]) if inherited else None,
                     "tier": "conditional_surviving"})
    path = output / "issuer_months.parquet"
    temp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows), temp, compression="zstd", row_group_size=512)
    os.replace(temp, path)
    return {h: {name: {**summary(subset), "overlapping_exclusions": dict(exclusions[h][name])}
                for name, subset in kinds.items()} for h, kinds in counts.items()}


def build_universe(settings, store, output):
    if not store.read_only:
        raise ValueError("Historical research audit requires read-only DuckDB")
    timer_policy = registration()
    reports = settings.data_dir / "reports"
    frozen_source(settings.data_dir)
    predictor = reports / "phase3c_momentum" / "predictors_only.parquet"
    ids = load(reports / "phase1d_alpaca_cohort.json")
    refs = {row["security_id"]: row for row in store.query("""
        SELECT security_id,ticker,cik,exchange FROM securities_master
        WHERE security_id IN (SELECT unnest(?::VARCHAR[])) AND NOT benchmark AND security_type='common_stock'
          AND cik IS NOT NULL
    """, [ids])}
    first, expanded, actions, originals = retained_evidence(settings, refs)
    official, halts = identity_ledger(settings)
    historical_ledger = load(reports/"phase3f_ledger_v1/ledger.json")
    links = {instrument["instrument_id"]: instrument for instrument in historical_ledger["instruments"]}
    if any(claim["valid_from"] and claim["valid_to_exclusive"] and claim["eligible_universe_interval"]
           and links[claim["instrument_id"]]["stable_link_proves_historical_continuity"]
           and links[claim["instrument_id"]]["archive_link"] for claim in historical_ledger["ticker_claims"]):
        raise ValueError("New strictly dated claims need an eligibility review")
    calendar = grid(date(2016, 11, 25), LOCK)
    positions = calendar[2]
    candidates = list(predictor_rows(predictor))
    original = load(MOMENTUM)
    dates = {r["decision_session"] for r in candidates}
    days, next_opens, _ = calendar
    for row in candidates:
        i = positions[row["decision_session"]]
        if (days[i-1] != row["market_observation_session"] or
                days[i-1-original["long_lookback_sessions"]] != row["start_session"] or
                days[i-1-original["skip_sessions"]] != row["end_session"] or
                row["decision_at"] != next_opens[i-1]+CLOCK_STEP or
                (i > 1 and days[i-1].month == row["decision_session"].month)):
            raise ValueError("Frozen momentum predictor no longer matches the registered calendar")
    windows = {day: plan_window(calendar, day, timer_policy["benchmark_horizon"], momentum=True) for day in dates}
    ready = Universe(expanded, actions, official, halts)
    documented_ids = {sid for sid, spans in expanded.items() if spans}
    observed = market_presence(store, documented_ids | set(BENCHMARKS.values()), "open", DEVELOPMENT)
    minimum = timer_policy["universe_minimum_previous_sessions"]
    closes = market_presence(store, documented_ids, "close", days[min(positions[d] for d in dates)-minimum])
    initial = Universe(first, actions, official, halts)
    _, first_stats = classify_stage(candidates, initial, calendar, windows, observed, timer_policy)
    first_base, _ = base_months(dates, initial, calendar, closes, minimum)
    formed, expanded_stats = classify_stage(candidates, ready, calendar, windows, observed, timer_policy)
    base, base_reasons = base_months(dates, ready, calendar, closes, minimum)
    finance = fundamental_presence(store, base)
    financial = [r for r in base if (r["security_id"], r["decision_at"]) in finance]
    financial_disjoint = [r for r in financial if r["security_id"] not in first]
    intervals_path = output / "intervals.json"
    intervals = [asdict(span) for sid in sorted(expanded) for span in expanded[sid]]
    save_json(intervals_path, {"version": timer_policy["version"], "conditional_bookends": intervals,
                              "authority": "retained SEC originals and conditional dated endpoints",
                              "continuous_historical_membership": False})
    hstats = save_universe(output, base, finance, ready, timer_policy, calendar, observed, formed)

    local_source_paths = [reports / "phase4f" / name for name in
                          ("cover_receipts.json", "action_receipts.json", "formation_freeze.json", "price_study.json")]
    local_source_paths += [reports / s / "text_sources.json" for s in ("phase4d", "phase4e")]
    extra = output / "benchmark_actions.json"
    if extra.is_file():
        local_source_paths.append(extra)
    evidence_manifest = {str(p.relative_to(settings.data_dir)): digest(p) for p in [predictor, *local_source_paths]}
    audits = {
        "version": timer_policy["version"], "policy_sha256": digest(POLICY), "sources_sha256": evidence_manifest,
        "intervals_sha256": digest(intervals_path), "issuer_months_sha256": digest(output/"issuer_months.parquet"),
        "archive_cohort_size": len(ids), "archive_development_predictor_coverage": summary(candidates),
        "archive_mature_candidate_coverage": summary([r for r in candidates if windows[r["decision_session"]].mature]),
        "security_ids_with_cik_reference": len(refs),
        "original_60_issuer_scope": {**first_stats, "candidate_issuers": len(first),
                                    "reusable_base": summary(first_base),
                                    "securities_with_cover_bookends": sum(bool(v) for v in first.values())},
        "expanded_cached_evidence": {**expanded_stats, "securities_with_any_cover_claim": len(expanded),
                                    "securities_with_cover_bookends": sum(bool(v) for v in expanded.values()),
                                    "number_of_cover_intervals": len(intervals),
                                    "securities_with_cover_bookends_and_action_receipt":
                                        sum(bool(v) and refs[k]["ticker"] in actions for k, v in expanded.items())},
        "strict_admissions": {"securities": 0, "issuer_months": 0},
        "vendor_total_return_admissions": {"securities": 0, "issuer_months": 0},
        "conditional_reusable_universe": {**summary(base), "first_reason_exclusions": base_reasons},
        "recent_joint_financial_inputs_acceptance_proxy": summary(financial),
        "recent_joint_financial_inputs_disjoint_from_phase4f_sample": summary(financial_disjoint),
        "conditional_5_20_60_90_endpoint_coverage": hstats,
        "numeric_forward_values_projected": [], "held_outcomes_accessed": False,
    }
    return audits, (calendar, ready, observed, originals, formed)


def rank_quintiles(rows):
    by_day = defaultdict(list)
    for row in rows:
        by_day[row["decision_session"]].append(row)
    result = []
    for _, ordered in sorted(by_day.items()):
        ordered.sort(key=lambda r: (r["signal"], r["security_id"]))
        for rank, row in enumerate(ordered):
            result.append({**row, "quintile": 1+5*rank//len(ordered)})
    return result


def evaluate_momentum(settings, store, output, audit, data):
    """Apply the frozen readiness gates before looking up any numeric prices."""
    policy = registration()
    staged = audit["expanded_cached_evidence"]
    support = staged["paired_benchmark_readiness"]
    failed = {"original_total_return_status": "blocked_by_historical_membership_and_total_return_evidence",
              "conditional_status": "readiness_gate_failed", "evaluated": False,
              "outcome_marks_projected": [], "support": support}
    if not staged["formation_readiness"]["passed"] or not support["passed"]:
        return failed

    calendar, universe, _, _, rows = data
    rows = [r for r in rows if r["decision_session"] in set(support["qualifying_dates"])]
    keys = {(r["security_id"], r["decision_session"]): r for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate security decision for momentum")
    predictor = settings.data_dir/"reports/phase3c_momentum/predictors_only.parquet"
    signal_rows = pq.ParquetFile(predictor).iter_batches(
        columns=["security_id", "decision_session", "raw_price_momentum"], batch_size=4096, use_threads=False)
    selected = []
    for batch in signal_rows:
        for r in batch.to_pylist():
            key = r["security_id"], r["decision_session"]
            if key in keys:
                if not isfinite(r["raw_price_momentum"]):
                    raise ValueError("Registered momentum predictor is not finite")
                selected.append({**keys[key], "signal": r["raw_price_momentum"]})
    if len(selected) != len(keys):
        raise ValueError("Frozen decision keys incomplete")
    ranked = rank_quintiles(selected)
    priced = [r for r in ranked if not r["path_reasons"]["SPY"] and not r["path_reasons"]["IWM"]]
    requests = tuple(request_for(universe, r, r["interval"], r["window"], symbol, policy)
                     for r in priced for symbol in BENCHMARKS)
    freeze = {"policy_sha256": digest(POLICY), "audit_sources_sha256": audit["sources_sha256"],
              "issuer_months_sha256": audit["issuer_months_sha256"],
              "formation": [{k: r[k] for k in ("security_id", "cik", "decision_session", "signal", "quintile",
                                              "path_reasons")} for r in ranked],
              "requests": [asdict(req) for req in requests]}
    path = output/"momentum_freeze.json"
    payload = json.loads(json.dumps(freeze, default=str))
    if path.is_file() and load(path) != payload:
        raise ValueError("The registered momentum outcome package changed")
    if not path.is_file():
        save_json(path, payload)
    if load(path) != payload:
        raise ValueError("Unable to verify the frozen momentum outcome package")

    labels = evaluate(store, requests, registered_windows=requests)
    observed, unavailable = [], []
    evidence = []
    count = len(BENCHMARKS)
    for row, group in zip(priced, batched(labels, count, strict=True), strict=True):
        key = {"security_id": row["security_id"], "decision": row["decision_session"]}
        if any(label["status"] != "observed" for label in group):
            unavailable.append({**key, "marks": [label for label in group if label["status"] != "observed"]})
            continue
        spy, iwm = group
        if spy["asset"] != iwm["asset"]:
            raise ValueError("Benchmark choice altered the asset return")
        observed.append({**row, "asset": spy["asset"], "SPY": spy["benchmark"], "IWM": iwm["benchmark"]})
        evidence.append({**key, "marks": {name: label["marks"] for name, label in zip(BENCHMARKS, group)}})
    stats = calculate_momentum(observed, calendar, policy)
    save_json(output/"momentum_marks.json", {"provenance": evidence, "unavailable": unavailable})
    return {**failed, "conditional_status": "evaluated", "evaluated": True, "outcome_marks_projected": ["open"],
            "ranked": summary(ranked), "observed": summary(observed), "after_formation_censored": len(ranked)-len(priced),
            "missing_after_request": len(unavailable), "freeze_sha256": digest(path), "statistics": stats}


def calculate_momentum(rows, calendar, policy):
    cfg = policy["momentum"]
    windows = {r["decision_session"]: r["window"] for r in rows}
    support = date_support(rows, windows, cfg)
    date_set = set(support["qualifying_dates"])
    rows = sorted((r for r in rows if r["decision_session"] in date_set),
                  key=lambda r: (r["decision_session"], r["security_id"]))
    if not rows:
        return {"support": support, "effects": {}}
    names = {name: i for i, name in enumerate(sorted({r["cik"] for r in rows}))}
    sessions = np.array([calendar[2][r["decision_session"]] for r in rows])
    issuers = np.array([names[r["cik"]] for r in rows])
    quintile = np.array([r["quintile"] for r in rows])
    asset, spy, iwm = (np.array([r[k] for r in rows]) for k in ("asset", "SPY", "IWM"))
    size = int(sessions.max())+1
    control = {
        "bootstrap_seed": cfg["bootstrap_seed"],
        "block_bootstrap_replicates": cfg["bootstrap_replicates"],
        "minimum_inference_dates": cfg["minimum_months"],
        "minimum_inference_issuers": cfg["minimum_issuers"],
        "minimum_inference_horizon_blocks": cfg["minimum_disjoint_holds"],
    }
    bootstrap = BlockInference(control, np.arange(sessions.min(), size), len(names))
    effects = {
        "spearman_ic": ic_effect(np.array([row["signal"] for row in rows]), asset, sessions,
                                issuers, size, cfg["minimum_names_per_month"]),
    }
    def contrast(indices, name):
        top, bottom = quintile[indices] == 5, quintile[indices] == 1
        if not top.any() or (name == "top_minus_bottom" and not bottom.any()):
            return None
        values = asset[indices]
        if name in ("top_minus_spy", "top_minus_iwm"):
            values = values - (spy if name == "top_minus_spy" else iwm)[indices]
        def mean_with_influence(mask):
            mu = values[mask].mean()
            score = np.zeros(len(values))
            score[mask] = (values[mask]-mu) / mask.sum()
            return mu, score
        estimate, contribution = mean_with_influence(top)
        if name in ("top_minus_equal_weight", "top_minus_bottom"):
            reference = bottom if name == "top_minus_bottom" else np.ones(len(values), bool)
            baseline, correction = mean_with_influence(reference)
            estimate, contribution = estimate-baseline, contribution-correction
        return float(estimate), contribution
    for name in ("top_absolute_price", "top_minus_bottom", "top_minus_equal_weight", "top_minus_spy", "top_minus_iwm"):
        effects[name] = build_effect(sessions, issuers, size, np.ones(len(rows), bool),
                                     lambda idx: contrast(idx, name))
    point = {}
    for name, effect in effects.items():
        days = np.flatnonzero(np.isfinite(effect.daily))
        if not len(days):
            continue
        mean = float(effect.daily[days].mean())
        annual = {}
        for year in sorted({calendar[0][i].year for i in days}):
            cell = [i for i in days if calendar[0][i].year == year]
            annual[str(year)] = {"months": len(cell), "mean": float(effect.daily[cell].mean())}
        interval = {str(n): bootstrap.summarize(effect, np.ones(size, bool), n)
                    for n in cfg["block_sessions"]} if support["passed"] else {}
        cost = {str(bps): mean-bps*(2 if name == "top_minus_bottom" else 1)/10_000
                for bps in policy["cost_bps"]} if name not in ("spearman_ic", "top_minus_equal_weight") else {}
        point[name] = {"mean": mean, "dates": len(days), "annual": annual, "uncertainty": interval,
                       "net_with_round_trip_cost": cost}
    return {"support": support, "descriptive_only": not support["passed"], "effects": point}
