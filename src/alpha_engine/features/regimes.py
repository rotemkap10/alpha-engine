"""Exploratory point-in-time market context and pre-holdout diagnostics."""

from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, time, timedelta
from itertools import batched
from math import sqrt
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo
import csv
import json

import numpy as np

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import stable_hash
from alpha_engine.features.market import compute_market
from alpha_engine.features.source import MARKET_CLOCK, align_market, grid, market_inputs, resolve_targets, table_exists

VERSION = "market-context-v1"
FIRST = date(2016, 11, 25)
HOLDOUT_START = date(2023, 1, 1)
TRAIN_END = date(2020, 1, 1)
HORIZON = 5
MIN_BREADTH = 100
MIN_CROSS_SECTION = 5
HAC_LAGS = (10, 20, 40)
NY = ZoneInfo("America/New_York")
CLOCK_STEP = timedelta(microseconds=1)
EPISODES = {
    "covid_acute": (date(2020, 2, 24), date(2020, 5, 1)),
    "inflation_tightening_2022": (date(2022, 1, 1), date(2023, 1, 1)),
}
SUE_VERSION = "d4d7e5d7972037742d767299"
BENCHMARK_FEATURES = {
    "momentum_20": "simple_return_20",
    "momentum_60": "simple_return_60",
    "momentum_252": "simple_return_252",
    "drawdown_from_252_high": "distance_trailing_high_252",
    "max_drawdown_60": "rolling_max_drawdown_60",
    "realized_volatility_20": "realized_volatility_20",
    "realized_volatility_60": "realized_volatility_60",
    "distance_to_sma_50": "distance_moving_average_50",
    "distance_to_sma_200": "distance_moving_average_200",
}
REGIMES = ("above_trend.normal_vol", "above_trend.high_vol", "below_trend.normal_vol", "below_trend.high_vol")


def holdout_clock(day):
    return datetime.combine(day, time.min, tzinfo=NY).astimezone(UTC)


def split_guard(start, train_end, holdout_start):
    if not start < train_end < holdout_start <= HOLDOUT_START:
        raise ValueError(f"Require start < training end < holdout start <= {HOLDOUT_START}")


def causal_fields(inputs, key, calendar, groups, names, *, benchmark_inputs=None):
    """Recompute only when dated revision or corporate-action evidence becomes known."""
    days, opens, _ = calendar
    clocks = tuple(at + CLOCK_STEP for at in opens)
    peers = benchmark_inputs or {}
    breaks = {0, len(days)}
    for source, target in ((inputs, key), *peers.values()):
        breaks.update(bisect_right(clocks, r["detected_at"]) for r in source.revisions[target])
        breaks.update(bisect_right(clocks, a["ingested_at"]) for a in source.actions[target])
    edges = sorted(breaks)
    output = {name: np.full(len(days), np.nan) for name in names}
    for left, right in zip(edges, edges[1:]):
        aligned = align_market(inputs, key, calendar, clocks[left], start=days[0])
        benchmark_series = {name: align_market(source, target, calendar, clocks[left], start=days[0]).series
                            for name, (source, target) in peers.items()}
        result = compute_market(aligned.series, benchmark_series, mode="exploratory", groups=groups)
        for name in names:
            output[name][left:right] = result.values[name][left:right]
    return output


def breadth_columns(count, advances, total, squares, minimum=MIN_BREADTH):
    share = np.full(len(count), np.nan)
    dispersion = share.copy()
    valid = count >= minimum
    share[valid] = advances[valid] / count[valid]
    variance = (squares[valid] - total[valid] ** 2 / count[valid]) / (count[valid] - 1)
    dispersion[valid] = np.sqrt(np.maximum(0, variance))
    return share, dispersion


def classify(dates, volatility, trend, train_end):
    train = np.array([day < train_end for day in dates]) & np.isfinite(volatility)
    threshold = float(np.quantile(volatility[train], 0.75)) if np.count_nonzero(train) >= 60 else None
    labels = np.full(len(dates), "unclassified", dtype=object)
    if threshold is not None:
        eligible = np.array([day >= train_end for day in dates]) & np.isfinite(volatility) & np.isfinite(trend)
        for i in np.flatnonzero(eligible):
            labels[i] = ("above_trend" if trend[i] >= 0 else "below_trend") + (
                ".high_vol" if volatility[i] > threshold else ".normal_vol")
    return threshold, int(np.count_nonzero(train)), labels


def market_path(inputs, key, calendar, cutoff):
    """Open-price outcome observations with pre-holdout vintage and quality checks."""
    days, _, index = calendar
    aligned = align_market(inputs, key, calendar, cutoff, start=days[0])
    opens = np.full(len(days), np.nan)
    for day, bar in aligned.rows.items():
        i = index.get(day)
        value = bar.get("open")
        if i is not None and value is not None and np.isfinite(value) and value > 0 and not aligned.series.excluded[i]:
            opens[i] = value
    daily = compute_market(aligned.series, groups=("returns",)).values["simple_return_1"]
    with np.errstate(divide="ignore", invalid="ignore"):
        changes = np.abs(np.diff(np.log(opens), prepend=np.nan))
    edges = np.isfinite(daily) & np.isfinite(changes) & (changes < np.log(1.5) - 1e-12)
    return opens, edges


def forward_return(path, entry, exit_):
    opens, edges = path
    if not (0 <= entry < exit_ < len(opens)):
        raise ValueError("Outcome window is outside the pre-holdout price axis")
    if np.isfinite(opens[entry]) and np.all(edges[entry + 1:exit_ + 1]):
        return float(opens[exit_] / opens[entry] - 1)
    return None


def earnings_events(store, cohort, opens, train_end, holdout_start):
    if not table_exists(store, "fundamental_feature_snapshots"):
        raise ValueError("Phase 2 sparse fundamental snapshots are required")
    by_cik = defaultdict(list)
    for security in cohort:
        if security.cik is not None:
            by_cik[security.cik].append(security.security_id)
    mapped = {cik: ids[0] for cik, ids in by_cik.items() if len(ids) == 1}
    rows = store.db.execute("""
        SELECT cik,available_at,sue,snapshot_id FROM fundamental_feature_snapshots
        WHERE mode='exploratory' AND feature_version=? AND cik IN (SELECT unnest(?::BIGINT[]))
          AND available_at>=? AND available_at<? AND sue IS NOT NULL
          AND json_extract_string(event,'$.vintage')='initial_report'
          AND json_extract_string(event,'$.clock_basis')='sec_acceptance_proxy'
        ORDER BY available_at,snapshot_id
    """, [SUE_VERSION, list(mapped), holdout_clock(train_end) - timedelta(days=7),
          holdout_clock(holdout_start)]).fetchall()
    # The decision uses the first open strictly after the SEC clock and the
    # previous day's context. The hypothetical return starts one open later.
    events = defaultdict(dict)
    counts = Counter({"read_initial_sue": len(rows)})
    for cik, available, sue, _ in rows:
        t = bisect_right(opens, available)
        if t >= len(opens) or not train_end <= opens[t].astimezone(NY).date() < holdout_start:
            counts["outside_development_decisions"] += 1
        elif t + 2 + HORIZON >= len(opens):
            counts["purged_at_holdout_boundary"] += 1
        else:
            target = events[mapped[cik]]
            counts["duplicate_security_decision_replaced"] += int(t in target)
            target[t] = sue
    return events, counts


def ranks(values):
    idx = np.argsort(values, kind="stable")
    sorted_values = values[idx]
    breaks = np.r_[0, np.flatnonzero(np.diff(sorted_values) != 0) + 1, len(values)]
    ordered = np.repeat((breaks[:-1] + breaks[1:] - 1) / 2, np.diff(breaks))
    result = np.empty(len(values))
    result[idx] = ordered
    return result


def session_ic(rows, size):
    scores = np.full(size, np.nan)
    used = np.zeros(size, dtype=int)
    for session, pairs in rows.items():
        if len(pairs) < MIN_CROSS_SECTION:
            continue
        x, y = np.asarray(pairs).T
        xr, yr = ranks(x), ranks(y)
        xr -= xr.mean()
        yr -= yr.mean()
        denominator = np.linalg.norm(xr) * np.linalg.norm(yr)
        if denominator:
            scores[session] = np.dot(xr, yr) / denominator
            used[session] = len(pairs)
    return scores, used


def summarize_ic(scores, used, eligible, events_by_session):
    valid = eligible & np.isfinite(scores)
    n = int(np.count_nonzero(valid))
    blocks = len(set(np.flatnonzero(valid) // 20))
    result = {"eligible_events": int(events_by_session[eligible].sum()), "events_in_ic": int(used[valid].sum()),
              "ic_dates": n, "calendar_20_session_blocks": blocks, "mean_daily_rank_ic": None,
              "hac_95_intervals": {}, "limited_sample": n < 30 or blocks < 4}
    if n:
        mean = float(scores[valid].mean())
        result["mean_daily_rank_ic"] = mean
        if not result["limited_sample"]:
            residual = np.where(valid, scores - mean, 0)
            for lag in HAC_LAGS:
                variance = float(np.dot(residual, residual))
                for k in range(1, min(lag + 1, len(residual))):
                    variance += 2 * (1 - k / (lag + 1)) * float(np.dot(residual[k:], residual[:-k]))
                half_width = 1.96 * sqrt(max(variance, 0) / (n * (n - 1)))
                result["hac_95_intervals"][str(lag)] = [mean - half_width, mean + half_width]
    return result


def relationship_report(observations, dates, labels, train_end):
    size = len(dates)
    dev = np.array([day >= train_end for day in dates])
    overlap = {}
    inside = {}
    for name, (start, end) in EPISODES.items():
        inside[name] = np.array([start <= day < end for day in dates])
        overlap[name] = np.array([day < end and i + 1 + HORIZON < size
                                  and dates[i + 1 + HORIZON] >= start
                                  for i, day in enumerate(dates)])
    variants = {"all_development": dev,
                "exclude_covid_acute": dev & ~overlap["covid_acute"],
                "exclude_2022": dev & ~overlap["inflation_tightening_2022"],
                "exclude_both": dev & ~overlap["covid_acute"] & ~overlap["inflation_tightening_2022"],
                **{f"inside_{name}": dev & mask for name, mask in inside.items()}}
    output = {}
    for feature, rows in observations.items():
        scores, used = session_ic(rows, size)
        count = np.array([len(rows.get(i, ())) for i in range(size)])
        output[feature] = {name: {label: summarize_ic(scores, used, mask if label == "all" else mask & (labels == label), count)
                                  for label in ("all", *REGIMES, "unclassified")}
                           for name, mask in variants.items()}
    return output


def audit_regimes(store, data_dir, start, train_end, holdout_start, output):
    split_guard(start, train_end, holdout_start)
    prefix = Path(output)
    csv_path, report_path = (Path(str(prefix) + suffix) for suffix in (".csv", ".json"))
    if csv_path.exists() or report_path.exists():
        raise ValueError("Use a new regime audit report prefix")
    started = perf_counter()
    targets, benchmarks = resolve_targets(store, data_dir)
    cohort = [s for s in targets if not s.benchmark]
    calendar = grid(start, holdout_start)
    bars, opens, _ = calendar
    if len(bars) < 2 or set(benchmarks) != {"SPY", "IWM"}:
        raise ValueError("The research period and both benchmark series are required")
    cutoff = holdout_clock(holdout_start)
    dates = bars[1:]
    opens = opens[:len(dates)]
    n = len(dates)
    # Drop the final source-bar index. Its next-open availability is outside the
    # protected development period. The raw bar may still be used as an exit.
    benchmark_data = market_inputs(store, [s.security_id for s in benchmarks.values()], start, holdout_start)
    fields = {}
    for ticker, security in sorted(benchmarks.items()):
        values = causal_fields(benchmark_data, security.security_id, calendar, ("returns", "trend", "risk"),
                               BENCHMARK_FEATURES.values())
        fields.update({f"{ticker.lower()}_{key}": values[name][:n] for key, name in BENCHMARK_FEATURES.items()})
    spy_path = market_path(benchmark_data, benchmarks["SPY"].security_id, calendar, cutoff)
    threshold, training_days, labels = classify(dates, fields["spy_realized_volatility_20"],
                                                fields["spy_distance_to_sma_200"], train_end)
    events, event_counts = earnings_events(store, cohort, opens, train_end, holdout_start)
    observations = {"initial_sue": defaultdict(list), "stock_momentum_20_at_earnings": defaultdict(list)}
    count, advances = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    total, squares = np.zeros(n), np.zeros(n)
    for chunk in batched(cohort, max(1, min(32, store.batch_size // 160))):
        batch = market_inputs(store, [s.security_id for s in chunk], start, holdout_start)
        for security in chunk:
            key = security.security_id
            names = ("simple_return_1", "simple_return_20") if key in events else ("simple_return_1",)
            values = causal_fields(batch, key, calendar, ("returns",), names)
            daily = values["simple_return_1"][:n]
            present = np.isfinite(daily)
            count += present
            advances += present & (daily > 0)
            total[present] += daily[present]
            squares[present] += daily[present] ** 2
            if key not in events:
                continue
            path = market_path(batch, key, calendar, cutoff)
            for t, sue in events[key].items():
                entry, exit_ = t + 2, t + 2 + HORIZON
                own = forward_return(path, entry, exit_)
                peer = forward_return(spy_path, entry, exit_)
                if own is None or peer is None:
                    event_counts["missing_or_flagged_outcome_path"] += 1
                    continue
                excess = own - peer
                event_counts["valid_matched_outcome"] += 1
                observations["initial_sue"][t].append((sue, excess))
                momentum = values["simple_return_20"][t]
                if np.isfinite(momentum):
                    observations["stock_momentum_20_at_earnings"][t].append((momentum, excess))
    breadth, dispersion = breadth_columns(count, advances, total, squares)
    fields["survivor_cohort_advancing_share"] = breadth
    fields["survivor_cohort_return_dispersion"] = dispersion
    relationships = relationship_report(observations, dates, labels, train_end)
    result = {
        "version": VERSION, "mode": "exploratory", "clock_basis": MARKET_CLOCK,
        "cohort": "Phase 1D surviving equity cohort", "cohort_sha256": stable_hash([s.security_id for s in cohort]),
        "equities": len(cohort), "benchmarks": sorted(benchmarks),
        "start": start, "train_end_exclusive": train_end, "holdout_start_inclusive": holdout_start,
        "latest_price_session_read": bars[-1], "latest_exit_session_eligible_for_outcomes": bars[-2],
        "outcome_horizon_sessions": HORIZON, "sue_feature_version": SUE_VERSION,
        "training_session_count_for_volatility_threshold": training_days, "training_volatility_p75": threshold,
        "context_sessions": n, "features": list(fields),
        "development_context_sessions_by_regime": dict(Counter(labels[np.array([d >= train_end for d in dates])])),
        "context_numeric_counts": {key: int(np.isfinite(values).sum()) for key, values in fields.items()},
        "breadth_denominator_min_median_max": [int(count.min()), float(np.median(count)), int(count.max())],
        "events": dict(event_counts), "descriptive_episodes_start_inclusive_end_exclusive": EPISODES,
        "relationships": relationships, "provider_data_requests": 0,
        "runtime_seconds": round(perf_counter() - started, 4), "peak_rss_bytes": peak_rss_bytes(),
    }
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("decision_session", "decision_at", "market_source_session", "available_at", "clock_basis",
                         "regime", "survivor_cohort_eligible_count", *fields))
        for i, day in enumerate(dates):
            writer.writerow((day, (opens[i] + CLOCK_STEP).isoformat(), bars[i], opens[i].isoformat(), MARKET_CLOCK,
                             labels[i], count[i], *(values[i] if np.isfinite(values[i]) else "" for values in fields.values())))
    with report_path.open("x") as handle:
        json.dump(result, handle, default=str, indent=2, allow_nan=False)
        handle.write("\n")
    return {"report": str(report_path), "context": str(csv_path), **{k: v for k, v in result.items() if k != "relationships"}}
