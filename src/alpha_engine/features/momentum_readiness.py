"""Monthly predictor and open-presence audit. There is no outcome pricing interface."""

from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from itertools import batched
from pathlib import Path
from statistics import median
from time import perf_counter
import csv
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import stable_hash
from alpha_engine.features.regimes import CLOCK_STEP, HOLDOUT_START
from alpha_engine.features.source import MARKET_PROVIDER, RAW_BASIS, align_market, grid, market_inputs, resolve_targets


def load_registration(path):
    raw = Path(path).read_bytes()
    policy = json.loads(raw)
    if policy["holdout_boundary_exclusive"] != HOLDOUT_START.isoformat():
        raise ValueError("Momentum audit requires the registered holdout lock")
    return policy, sha256(raw).hexdigest()


def monthly_schedule(days, opens, entry_delay, horizon):
    records = []
    for i in range(1, len(days)):
        if (days[i].year, days[i].month) == (days[i-1].year, days[i-1].month):
            continue
        if days[i] >= HOLDOUT_START:
            raise ValueError("A monthly decision crosses the holdout")
        entry, exit_ = i + entry_delay, i + entry_delay + horizon
        available = exit_ + 1 < len(days)
        records.append({
            "decision": days[i], "decision_at": opens[i-1] + CLOCK_STEP, "anchor": i-1,
            "entry": entry if entry < len(days) else None, "exit": exit_ if available else None,
            "maturity": exit_+1 if available else None,
        })
    return records


def historical_slices(series):
    close = series.close
    valid = np.isfinite(close) & (close > 0) & np.isfinite(series.volume) & (series.volume > 0) & ~series.excluded
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.abs(np.diff(np.log(np.where(valid, close, np.nan)), prepend=np.nan))
    break_signal = (delta >= np.log(1.5) - 1e-12) | series.split_before | series.identity_break | series.action_break
    return valid, break_signal


def predictor(positions, series, lookback, skip):
    t = positions
    first, last = t-lookback, t-skip
    if first < 0:
        return "awaiting_calendar_warmup", None, None
    valid, breaks = series[1:]
    bars = series[0]
    if not valid[t]:
        reason = "zero_vendor_volume_anchor" if bars.volume[t] == 0 else "missing_or_ineligible_anchor"
        return reason, None, None
    if not valid[first:last+1].all():
        if np.any(bars.volume[first:last+1] == 0):
            return "zero_vendor_volume_in_ranking_history", None, None
        return "missing_or_ineligible_ranking_history", None, None
    if breaks[first+1:t+1].any():
        return "suspected_or_known_action_or_identity_break", None, None
    liquidity = bars.close[t-19:t+1] * bars.volume[t-19:t+1]
    daily_liquidity = float(np.median(liquidity)) if valid[t-19:t+1].all() and np.isfinite(liquidity).all() else None
    return "eligible_exploratory", float(bars.close[last]/bars.close[first] - 1), daily_liquidity


def open_presence(store, keys, first, calendar):
    days, _, index = calendar
    rows = store.db.execute("""
        SELECT security_id,session
        FROM daily_prices WHERE provider=? AND security_id IN (SELECT unnest(?::VARCHAR[]))
          AND session>=? AND session<? AND adjustment=? AND currency='USD'
          AND open>0 AND isfinite(open) AND volume>0 AND isfinite(volume)
    """, [MARKET_PROVIDER, list(keys), first, HOLDOUT_START, RAW_BASIS]).fetchall()
    observed = defaultdict(lambda: np.zeros(len(days), dtype=bool))
    for symbol, day in rows:
        if day in index:
            observed[symbol][index[day]] = True
    return observed


def presence(available, decision):
    entry, exit_ = decision["entry"], decision["exit"]
    has_entry = entry is not None and bool(available[entry])
    if exit_ is None:
        return "censored_before_holdout", has_entry, False, False
    has_exit = bool(available[exit_])
    endpoints = has_entry and has_exit
    full = endpoints and bool(np.all(available[entry:exit_+1]))
    return "complete_presence" if full else "missing_open_presence", has_entry, endpoints, full


def signal_rows(inputs, target, calendar, schedule, policy):
    dates = [row["decision_at"] for row in schedule]
    cuts = {0, len(dates)}
    cuts.update(bisect_right(dates, row["detected_at"]) for row in inputs.revisions[target])
    cuts.update(bisect_right(dates, row["ingested_at"]) for row in inputs.actions[target])
    cuts = sorted(cuts)
    for low, high in zip(cuts, cuts[1:]):
        data = align_market(inputs, target, calendar, dates[low])
        series = data.series
        prepared = (series, *historical_slices(series))
        for i in range(low, high):
            result = predictor(schedule[i]["anchor"], prepared, policy["long_lookback_sessions"], policy["skip_sessions"])
            yield i, result, data


def nonoverlap_bound(schedule, after):
    usable = [r for r in schedule if r["decision"] >= after and r["maturity"] is not None
              and r["eligible_exploratory"] > 0]
    count, last = 0, -1
    for item in usable:
        if item["entry"] >= last:
            count += 1
            last = item["exit"]+1
    return count


def run_readiness(store, data_dir, spec_file, output):
    if not store.read_only:
        raise ValueError("Momentum readiness requires a read-only store")
    started = perf_counter()
    policy, digest = load_registration(spec_file)
    prefix = Path(output)
    prefix.mkdir(parents=True)
    cohort, peaks = resolve_targets(store, data_dir)
    equities = [s for s in cohort if not s.benchmark]
    first = date.fromisoformat(policy["source_start"])
    development = date.fromisoformat(policy["reported_development_start"])
    calendar = grid(first, HOLDOUT_START)
    days, opens, _ = calendar
    schedule = monthly_schedule(days, opens, policy["entry_delay_sessions"], policy["holding_sessions"])
    available_to = days[schedule[-1]["anchor"]+1]
    ids = {ticker: s.security_id for ticker, s in peaks.items()}
    benchmarks = open_presence(store, ids.values(), first, calendar)
    report_by_date = []
    for row in schedule:
        report = dict(row, eligible_exploratory=0)
        report.update({f"{b.lower()}_full_path_presence": presence(benchmarks[key], row)[3] for b, key in ids.items()})
        report_by_date.append(report)
    eligible_issuers = set()
    written = 0
    writer = None
    presence_source_rows = 0
    predictor_source_rows = 0
    try:
        for batch in batched(equities, max(1, min(32, store.batch_size // 160))):
            keys = [s.security_id for s in batch]
            inputs = market_inputs(store, keys, first, available_to, daily_fields=("close", "volume"))
            opens_present = open_presence(store, keys, first, calendar)
            predictor_source_rows += sum(len(rows) for rows in inputs.bars.values())
            presence_source_rows += sum(int(rows.sum()) for rows in opens_present.values())
            data = []
            for s in batch:
                for i, (reason, score, liquidity), aligned in signal_rows(inputs, s.security_id, calendar, schedule, policy):
                    month = report_by_date[i]
                    month[reason] = month.get(reason, 0) + 1
                    if score is None:
                        continue
                    eligible_issuers.add(s.security_id)
                    status, entry, endpoints, full = presence(opens_present[s.security_id], month)
                    month[status] = month.get(status, 0) + 1
                    for label, available in (("entry_open_present", entry), ("both_endpoint_opens_present", endpoints),
                                             ("full_path_and_spy_presence", full and month.get("spy_full_path_presence")),
                                             ("full_path_and_iwm_presence", full and month.get("iwm_full_path_presence")),
                                             ("liquidity_proxy_available", liquidity is not None)):
                        month[label] = month.get(label, 0) + bool(available)
                    t = month["anchor"]
                    begin = days[t-policy["long_lookback_sessions"]]
                    end = days[t-policy["skip_sessions"]]
                    data.append({
                        "security_id": s.security_id, "ticker_label_current": s.ticker, "cik": s.cik,
                        "decision_session": month["decision"], "decision_at": month["decision_at"],
                        "market_observation_session": days[t], "availability_proxy_at": opens[t],
                        "start_session": begin, "end_session": end, "raw_price_momentum": score,
                        "vendor_daily_median_dollar_volume_20": liquidity,
                        "start_payload_sha256": aligned.rows[begin].get("payload_sha256"),
                        "end_payload_sha256": aligned.rows[end].get("payload_sha256"),
                        "ticker_label_basis": "Phase 1D surviving cohort",
                        "feature_version": policy["version"], "strict_eligibility": False,
                    })
            if data:
                # The stable explicit schema also covers batches of issuers without mapped CIKs.
                table = pa.Table.from_pylist(data, schema=pa.schema([
                    ("security_id", pa.string()), ("ticker_label_current", pa.string()), ("cik", pa.int64()),
                    ("decision_session", pa.date32()), ("decision_at", pa.timestamp("us", tz="UTC")),
                    ("market_observation_session", pa.date32()), ("availability_proxy_at", pa.timestamp("us", tz="UTC")),
                    ("start_session", pa.date32()), ("end_session", pa.date32()), ("raw_price_momentum", pa.float64()),
                    ("vendor_daily_median_dollar_volume_20", pa.float64()), ("start_payload_sha256", pa.string()),
                    ("end_payload_sha256", pa.string()), ("ticker_label_basis", pa.string()),
                    ("feature_version", pa.string()), ("strict_eligibility", pa.bool_()),
                ]))
                if writer is None:
                    writer = pq.ParquetWriter(prefix / "predictors_only.parquet", table.schema, compression="zstd")
                writer.write_table(table, row_group_size=store.batch_size)
                written += len(data)
    finally:
        if writer:
            writer.close()

    labels = ("awaiting_calendar_warmup", "missing_or_ineligible_anchor", "missing_or_ineligible_ranking_history",
              "zero_vendor_volume_anchor", "zero_vendor_volume_in_ranking_history",
              "suspected_or_known_action_or_identity_break", "eligible_exploratory", "censored_before_holdout",
              "missing_open_presence", "complete_presence", "entry_open_present", "both_endpoint_opens_present",
              "full_path_and_spy_presence", "full_path_and_iwm_presence", "liquidity_proxy_available")
    for row in report_by_date:
        row.update({k: 0 for k in labels if k not in row})
        row["planned_entry_session"] = days[row["entry"]] if row["entry"] is not None else None
        row["planned_exit_session"] = days[row["exit"]] if row["exit"] is not None else None
    with (prefix / "monthly_readiness.csv").open("x", newline="") as handle:
        columns = ("decision", "decision_at", "planned_entry_session", "planned_exit_session",
                   "spy_full_path_presence", "iwm_full_path_presence", *labels)
        out = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        out.writeheader()
        out.writerows(report_by_date)
    development_rows = [r for r in report_by_date if r["decision"] >= development]
    eligible_ids = [s.security_id for s in equities]
    identity = store.db.execute("""
        SELECT count(DISTINCT security_id) FROM security_identifiers
        WHERE security_id IN (SELECT unnest(?::VARCHAR[])) AND scheme='ticker'
          AND (valid_from<? OR valid_to<?)
    """, [eligible_ids, HOLDOUT_START, HOLDOUT_START]).fetchone()[0]
    action_counts = store.db.execute("""
        SELECT count(*), count(DISTINCT security_id) FROM corporate_actions
        WHERE security_id IN (SELECT unnest(?::VARCHAR[])) AND session<?
    """, [eligible_ids, HOLDOUT_START]).fetchone()
    count_summary = lambda group: {k: sum(r[k] for r in group) for k in labels}
    supported = [r["eligible_exploratory"] for r in development_rows if r["eligible_exploratory"]]
    result = {
        "registration": policy, "registration_sha256": digest, "cohort_sha256": stable_hash(eligible_ids),
        "cohort_equities": len(equities), "benchmarks": sorted(ids), "predictor_rows": written,
        "distinct_securities_with_predictors": len(eligible_issuers), "strict_rows": 0,
        "date_counts": {"all":len(schedule), "signal_ready":sum(r["eligible_exploratory"]>0 for r in report_by_date),
                        "development":len(development_rows),
                        "development_maturity_before_holdout":sum(r["maturity"] is not None for r in development_rows),
                        "development_complete_presence":sum(r["complete_presence"]>0 for r in development_rows)},
        "development_monthly_candidate_min_median_max": [min(supported), median(supported), max(supported)] if supported else [],
        "development_nonoverlapping_calendar_holdings_bound": nonoverlap_bound(report_by_date, development),
        "pre_holdout_nonoverlapping_calendar_holdings_bound": nonoverlap_bound(report_by_date, first),
        "all_counts": count_summary(report_by_date), "development_counts": count_summary(development_rows),
        "dated_ticker_evidence_security_count": identity, "verified_historical_universe_membership_count": 0,
        "authoritative_corporate_action_rows": action_counts[0], "authoritative_corporate_action_securities": action_counts[1],
        "predictor_market_rows_loaded": predictor_source_rows, "market_rows_with_positive_open_presence": presence_source_rows,
        "latest_predictor_source_session": days[schedule[-1]["anchor"]],
        "latest_open_presence_source_session_bound": days[-1],
        "numeric_open_values_projected": False, "forward_outcome_exported": False,
        "provider_requests": 0, "cost_usd": 0, "runtime_seconds": round(perf_counter()-started,4),
        "peak_rss_bytes": peak_rss_bytes(),
    }
    (prefix / "report.json").write_text(json.dumps(result, default=str, indent=2)+"\n")
    return {k: result[k] for k in ("predictor_rows", "strict_rows", "runtime_seconds", "peak_rss_bytes")}
