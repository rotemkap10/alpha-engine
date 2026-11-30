"""Frozen, development-only earnings research and a typed event dataset."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import date, datetime
from hashlib import sha256
from importlib.resources import files
from itertools import batched, groupby
from pathlib import Path
from statistics import stdev
from tempfile import TemporaryDirectory
from time import perf_counter
import csv
import json
import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import stable_hash
from alpha_engine.features.fundamentals import fiscal_sequence, observations
from alpha_engine.features.regimes import (
    BENCHMARK_FEATURES, CLOCK_STEP, HOLDOUT_START, causal_fields, holdout_clock, market_path,
)
from alpha_engine.features.source import FUND_SOURCE, grid, market_inputs, resolve_targets, table_exists

FUNDAMENTAL_COLUMNS = ("sue", "revenue_yoy_growth", "earnings_acceleration", "operating_margin_yoy_change",
                       "net_margin_yoy_change")
MARKET_COLUMNS = ("simple_return_20", "simple_return_60", "relative_return_iwm_20",
                  "vendor_relative_volume_20", "return_zscore_20", "realized_volatility_20", "beta_iwm_60")
COMPANY_FEATURES = (*FUNDAMENTAL_COLUMNS, "revenue_surprise", *MARKET_COLUMNS)
CONTEXT_FEATURES = (*(f"{ticker}_{name}" for ticker in ("iwm", "spy") for name in BENCHMARK_FEATURES),
                    "survivor_cohort_advancing_share", "survivor_cohort_return_dispersion")
NAME = "phase3a_protocol_v1.json"


def load_protocol():
    raw = files("alpha_engine.features").joinpath(NAME).read_bytes()
    protocol = json.loads(raw)
    end = date.fromisoformat(protocol["holdout_start"])
    if end != HOLDOUT_START or protocol["holdout_locked"] is not True:
        raise ValueError("Phase 3A requires the locked January 2023 holdout")
    return protocol, sha256(raw).hexdigest()


def build_folds(protocol, days):
    bounds = [date.fromisoformat(day) for day in protocol["fold_edges"]]
    folds = []
    for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
        j = bisect_left(days, start)
        embargo = protocol["embargo_sessions"]
        if j < embargo or end > HOLDOUT_START:
            raise ValueError("Fold lacks its embargo or crosses the locked holdout")
        folds.append({"fold_id": i, "train_start": days[0], "train_before": days[j - embargo],
                      "validation_start": start, "validation_before": end,
                      "embargo_sessions": embargo})
    return folds


def fold_masks(decision, maturity, folds):
    if maturity is None:
        return 0, 0
    if not decision < maturity < HOLDOUT_START:
        raise ValueError("Label maturity violates the development boundary")
    train = validation = 0
    for fold in folds:
        bit = 1 << fold["fold_id"]
        if fold["train_start"] <= decision < fold["train_before"] and maturity < fold["train_before"]:
            train |= bit
        if fold["validation_start"] <= decision < fold["validation_before"] and maturity < fold["validation_before"]:
            validation |= bit
    return train, validation


def load_context(data_dir, protocol):
    path = Path(data_dir) / "reports" / protocol["context_file"]
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != protocol["context_sha256"]:
        raise ValueError("The market-context CSV differs from the frozen Phase 3A input")
    rows = {}
    for row in csv.DictReader(raw.decode().splitlines()):
        decision = date.fromisoformat(row["decision_session"])
        at = datetime.fromisoformat(row["decision_at"])
        available = datetime.fromisoformat(row["available_at"])
        if (decision >= HOLDOUT_START or available >= at or row["clock_basis"] != protocol["context_clock_basis"]
                or decision in rows):
            raise ValueError("Market context violates Phase 3A source timing")
        rows[decision] = {"context_available_at": available, "context_regime": row["regime"],
                          "survivor_cohort_eligible_count": int(row["survivor_cohort_eligible_count"]),
                          **{name: float(row[name]) if row[name] else None for name in CONTEXT_FEATURES}}
    return rows


def issuer_events(store, ciks, protocol, calendar, counts):
    days, opens, _ = calendar
    cutoff = holdout_clock(HOLDOUT_START)
    names = ",".join(FUNDAMENTAL_COLUMNS)
    rows = store.query(f"""
        SELECT cik, fiscal_year, fiscal_quarter, period_end, available_at, snapshot_id, changed, {names},
               json_extract_string(event,'$.vintage') AS vintage,
               json_extract_string(event,'$.clock_basis') AS event_basis,
               json_extract_string(event,'$.accession') AS accession
        FROM fundamental_feature_snapshots
        WHERE mode='exploratory' AND feature_version=? AND available_at>=? AND available_at<?
          AND cik IN (SELECT unnest(?::BIGINT[])) AND period_end<?
        ORDER BY cik,available_at,snapshot_id
    """, [protocol["sue_feature_version"], holdout_clock(date.fromisoformat(protocol["source_start"])),
          cutoff, list(ciks), HOLDOUT_START])
    grouped = defaultdict(list)
    for cik, issuer in groupby(rows, key=lambda r: r["cik"]):
        slot_state = defaultdict(dict)
        mapped = {}
        for timestamp, group in groupby(issuer, key=lambda r: r["available_at"]):
            simultaneous = list(group)
            for row in simultaneous:
                slot = row["fiscal_year"], row["fiscal_quarter"], row["period_end"]
                for name in FUNDAMENTAL_COLUMNS:
                    if name in row["changed"]:
                        slot_state[slot][name] = (row[name], row["snapshot_id"])
            for row in simultaneous:
                if row["vintage"] != "initial_report" or row["event_basis"] != "sec_acceptance_proxy":
                    continue
                counts["initial_sec_proxy_events"] += 1
                pos = bisect_right(opens, timestamp)
                if pos >= len(days) - 1:
                    counts["no_pre_holdout_decision"] += 1
                    continue
                slot = row["fiscal_year"], row["fiscal_quarter"], row["period_end"]
                state = slot_state[slot]
                counts["duplicate_issuer_decision_replaced"] += int(pos in mapped)
                mapped[pos] = {
                    "event_id": row["snapshot_id"], "cik": cik, "event_accession": row["accession"],
                    "fiscal_year": slot[0], "fiscal_quarter": slot[1], "period_end": slot[2],
                    "sec_acceptance_proxy_at": timestamp, "fundamental_clock_basis": row["event_basis"],
                    **{name: state.get(name, (None, None))[0] for name in FUNDAMENTAL_COLUMNS},
                    "fundamental_snapshot_ids": [state[name][1] for name in FUNDAMENTAL_COLUMNS if name in state],
                }
        grouped[cik] = list(mapped.items())
    return grouped


def revenue_histories(store, ciks):
    if not ciks:
        return {}
    rows = store.query(f"""
        SELECT cik, version_id,metric,fiscal_year,fiscal_quarter,period_kind,period_start,period_end,
               unit,value,accession,calendar_accession,method,vintage,verified_available_at,
               acceptance_proxy_at,input_concepts
        FROM {FUND_SOURCE} WHERE period_kind='quarter' AND metric='revenue'
          AND cik IN (SELECT unnest(?::BIGINT[])) AND period_end<?
          AND coalesce(verified_available_at,acceptance_proxy_at)<?
        ORDER BY cik
    """, [list(ciks), HOLDOUT_START, holdout_clock(HOLDOUT_START)])
    result = {}
    for cik, group in groupby(rows, key=lambda r: r["cik"]):
        history = defaultdict(list)
        for obs in observations(group, "exploratory", {"revenue"}):
            history[obs.position].append(obs)
        result[cik] = history
    return result


def revenue_surprise(history, event):
    pos = event["fiscal_year"] * 4 + event["fiscal_quarter"] - 1
    event_time = event["sec_acceptance_proxy_at"]
    current = [obs for obs in history.get(pos, ())
               if obs.original and obs.accession == event["event_accession"]
               and obs.end == event["period_end"] and obs.clock <= event_time]
    if len(current) != 1:
        return None, [], "original_same_filing_revenue_unavailable"
    series = current.copy()
    for previous in range(pos - 1, pos - 13, -1):
        options = history.get(previous, ())
        i = bisect_left(options, event_time, key=lambda obs: obs.clock) - 1
        if i < 0:
            return None, [], "insufficient_pre_event_revenue_quarters"
        series.append(options[i])
    if not fiscal_sequence(tuple(reversed(series))) or len({obs.comparable_basis for obs in series}) != 1:
        return None, [], "incompatible_revenue_quarter_or_concept"
    scale = stdev(series[i].value - series[i+4].value for i in range(1, 9))
    if scale <= 1e-9:
        return None, [], "unstable_revenue_surprise_scale"
    return (series[0].value - series[4].value) / scale, [obs.version_id for obs in series], "eligible"


def path_value(path, entry, exit_):
    opens, edges = path
    if not np.all(np.isfinite(opens[entry:exit_ + 1])):
        return None, "missing_or_ineligible_open"
    if not np.all(edges[entry+1:exit_+1]):
        return None, "flagged_discontinuity_or_missing_close"
    return float(opens[exit_] / opens[entry] - 1), "eligible"


def horizon_outcomes(pos, protocol, calendar, folds, read_path):
    days, opens, _ = calendar
    decision = days[pos+1]
    entry = pos + 1 + protocol["entry_delay_sessions"]
    output = {}
    for h in protocol["horizons"]:
        exit_ = entry + h
        status = "censored_holdout_boundary"
        outcome = {"entry_session": days[entry] if entry < len(days) else None, "exit_session": None,
                   "label_available_at": None, "stock_return": None, "iwm_excess_return": None,
                   "spy_excess_return": None, "iwm_status": status, "spy_status": status,
                   "train_fold_mask": 0, "validation_fold_mask": 0}
        if exit_ < len(days)-1:
            maturity = opens[exit_]
            if maturity >= holdout_clock(HOLDOUT_START):
                raise ValueError("Outcome maturity crossed the locked holdout")
            outcome.update(exit_session=days[exit_], label_available_at=maturity)
            stock, stock_status = path_value(read_path("stock", maturity), entry, exit_)
            outcome["stock_return"] = stock
            for label in ("iwm", "spy"):
                if stock is None:
                    outcome[f"{label}_status"] = f"stock_{stock_status}"
                    continue
                peer, peer_status = path_value(read_path(label, maturity), entry, exit_)
                outcome[f"{label}_status"] = "eligible" if peer is not None else f"benchmark_{peer_status}"
                if peer is not None:
                    outcome[f"{label}_excess_return"] = stock - peer
            if outcome["iwm_excess_return"] is not None:
                outcome["train_fold_mask"], outcome["validation_fold_mask"] = fold_masks(
                    decision, days[exit_+1], folds)
        output.update({f"{name}_{h}": value for name, value in outcome.items()})
    return output


def paths_at_maturity(source, key, calendar):
    cutoff = holdout_clock(HOLDOUT_START)
    baseline = market_path(source, key, calendar, cutoff)
    has_evidence = bool(source.revisions[key] or source.actions[key])
    cache = {}

    def path(maturity):
        if not has_evidence:
            return baseline
        if maturity not in cache:
            if len(cache) >= 8:
                cache.clear()
            cache[maturity] = market_path(source, key, calendar, maturity + CLOCK_STEP)
        return cache[maturity]
    return path


def build_events(store, data_dir, protocol, calendar, folds, context):
    cohort, benchmarks = resolve_targets(store, data_dir)
    if not table_exists(store, "fundamental_feature_snapshots") or set(benchmarks) != {"IWM", "SPY"}:
        raise ValueError("The frozen Phase 2 fundamental and benchmark inputs are required")
    version_exists = store.db.execute(
        "SELECT count(*) FROM feature_definitions WHERE feature_version=? AND name='sue'",
        [protocol["sue_feature_version"]]).fetchone()[0]
    if not version_exists:
        raise ValueError("The frozen SUE feature version is absent")
    days, opens, _ = calendar
    securities = [security for security in cohort if not security.benchmark]
    by_cik = Counter(security.cik for security in securities)
    counts = Counter({"cohort_equities": len(securities), "unambiguous_sec_link": sum(v == 1 for k, v in by_cik.items() if k)})
    candidates = [security for security in securities if security.cik and by_cik[security.cik] == 1]
    peer_data = market_inputs(store, [s.security_id for s in benchmarks.values()], days[0], HOLDOUT_START)
    peers = {ticker: (peer_data, s.security_id) for ticker, s in benchmarks.items()}
    peer_paths = {ticker.lower(): paths_at_maturity(*key_source, calendar) for ticker, key_source in peers.items()}
    data = []
    for chunk in batched(candidates, max(1, min(32, store.batch_size // 160))):
        found = issuer_events(store, [s.cik for s in chunk], protocol, calendar, counts)
        issuers = [s for s in chunk if found.get(s.cik)]
        if not issuers:
            continue
        inputs = market_inputs(store, [s.security_id for s in issuers], days[0], HOLDOUT_START)
        histories = revenue_histories(store, [s.cik for s in issuers])
        for security in issuers:
            market = causal_fields(inputs, security.security_id, calendar, ("returns", "anomalies", "volume", "risk"),
                                   MARKET_COLUMNS, benchmark_inputs=peers)
            stock = paths_at_maturity(inputs, security.security_id, calendar)

            def read_path(label, maturity):
                return (stock if label == "stock" else peer_paths[label])(maturity)

            for pos, event in found[security.cik]:
                decision, decision_at = days[pos+1], opens[pos] + CLOCK_STEP
                if decision not in context or context[decision]["context_available_at"] >= decision_at:
                    raise ValueError("A decision lacks frozen point-in-time market context")
                value, lineage, revenue_status = revenue_surprise(histories.get(security.cik, {}), event)
                data.append({**event, "security_id": security.security_id, "ticker": security.ticker,
                             "decision_session": decision, "decision_at": decision_at,
                             "market_observation_session": days[pos], "market_available_at": opens[pos],
                             "market_clock_basis": protocol["context_clock_basis"], "mode": protocol["mode"],
                             "protocol_version": protocol["version"], "revenue_surprise": value,
                             "revenue_surprise_status": revenue_status, "revenue_surprise_version_ids": lineage,
                             **{name: float(market[name][pos]) if np.isfinite(market[name][pos]) else None
                                for name in MARKET_COLUMNS},
                             **context[decision], **horizon_outcomes(pos, protocol, calendar, folds, read_path)})
    data.sort(key=lambda row: (row["decision_at"], row["security_id"], row["event_id"]))
    if not data:
        raise ValueError("No eligible earnings decision rows for the frozen protocol")
    fingerprint = stable_hash([security.security_id for security in securities])
    return pa.Table.from_pylist(data), dict(counts), fingerprint


def run_study(store, data_dir, output):
    from alpha_engine.features.study_stats import analyze

    if not store.read_only:
        raise ValueError("Phase 3A research requires a read-only store")
    started = perf_counter()
    protocol, digest = load_protocol()
    prefix = Path(output)
    targets = {suffix: Path(f"{prefix}.{suffix}") for suffix in ("parquet", "manifest.json", "json")}
    if any(path.exists() for path in targets.values()):
        raise ValueError("Choose a new Phase 3A output prefix")
    context = load_context(data_dir, protocol)
    calendar = grid(date.fromisoformat(protocol["source_start"]), HOLDOUT_START)
    folds = build_folds(protocol, calendar[0])
    table, event_counts, fingerprint = build_events(store, data_dir, protocol, calendar, folds, context)
    analysis = analyze(table, protocol, calendar[0], folds, COMPANY_FEATURES, CONTEXT_FEATURES)
    maturities = {str(h): max(at for at in table[f"label_available_at_{h}"].to_pylist() if at is not None)
                  for h in protocol["horizons"]}
    if any(at >= holdout_clock(HOLDOUT_START) for at in maturities.values()):
        raise ValueError("Exported label availability touched the holdout")
    manifest = {"protocol": protocol, "protocol_sha256": digest, "folds": folds, "cohort_sha256": fingerprint,
                "events": table.num_rows, "holdout_labels_enabled": False, "max_source_session": calendar[0][-1],
                "latest_label_availability_by_horizon": maturities, "context_sha256": protocol["context_sha256"],
                "predictor_columns": [*COMPANY_FEATURES, *CONTEXT_FEATURES], "schema": str(table.schema)}
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phase3a-", dir=prefix.parent) as tmp:
        staging = {suffix: Path(tmp) / suffix for suffix in targets}
        pq.write_table(table, staging["parquet"], compression="zstd", row_group_size=store.batch_size)
        manifest["dataset_sha256"] = sha256(staging["parquet"].read_bytes()).hexdigest()
        staging["manifest.json"].write_text(json.dumps(manifest, default=str, indent=2, allow_nan=False) + "\n")
        summary = {"protocol_sha256": digest, "protocol_version": protocol["version"], "data_mode": protocol["mode"],
                   "holdout_start": HOLDOUT_START, "holdout_oos_evaluation": False,
                   "event_count": table.num_rows, "event_counts": event_counts, **analysis,
                   "data_requests": 0, "cost_usd": 0, "runtime_llm_calls": 0,
                   "runtime_seconds": round(perf_counter() - started, 4), "peak_rss_bytes": peak_rss_bytes(),
                   "database_bytes": store.path.stat().st_size, "available_disk_bytes": shutil.disk_usage(store.path).free,
                   "dataset_bytes": staging["parquet"].stat().st_size}
        staging["json"].write_text(json.dumps(summary, default=str, indent=2, allow_nan=False) + "\n")
        for suffix, target in targets.items():
            os.link(staging[suffix], target)
    return {key: summary[key] for key in ("protocol_version", "event_count", "holdout_start",
                                        "runtime_seconds", "peak_rss_bytes", "dataset_bytes", "cost_usd")} | {
        "artifacts": [str(p) for p in targets.values()]}
