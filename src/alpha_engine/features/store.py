"""Feature table catalog, atomic checkpoints, and bounded materialization."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import batched
import json
from pathlib import Path
import re
import shutil
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4

import numpy as np
import pyarrow as pa

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import encode, stable_hash
from alpha_engine.features.fundamentals import FUNDAMENTAL, compute_fundamentals
from alpha_engine.features.market import REASONS, MarketSettings, compute_market, market_definitions
from alpha_engine.features.source import (
    FUND_SOURCE, MARKET_CLOCK, MARKET_PROVIDER, align_market, fundamental_inputs, grid,
    market_inputs, market_signatures,
)

ENGINE_VERSION = "phase2-v1"
VALUATION_REASON = "historical_valuation_unavailable_no_verified_share_counts_or_price_clock"
DDL = """
CREATE TABLE IF NOT EXISTS feature_definitions (
  feature_version VARCHAR NOT NULL, name VARCHAR NOT NULL, configuration JSON NOT NULL, definition JSON NOT NULL,
  PRIMARY KEY (feature_version,name)
);
CREATE TABLE IF NOT EXISTS feature_computation_runs (
  run_id VARCHAR PRIMARY KEY, mode VARCHAR NOT NULL, started_at TIMESTAMPTZ NOT NULL, finished_at TIMESTAMPTZ,
  status VARCHAR NOT NULL, scope JSON NOT NULL, metrics JSON, detail VARCHAR
);
CREATE TABLE IF NOT EXISTS feature_checkpoints (
  mode VARCHAR NOT NULL, feature_version VARCHAR NOT NULL, family VARCHAR NOT NULL, target VARCHAR NOT NULL,
  start_on DATE NOT NULL, end_before DATE NOT NULL, source_hash VARCHAR NOT NULL,
  source_rows BIGINT NOT NULL, written_rows BIGINT NOT NULL, run_id VARCHAR NOT NULL,
  PRIMARY KEY (mode,feature_version,family,target,start_on)
);
CREATE TABLE IF NOT EXISTS feature_quality_issues (
  mode VARCHAR NOT NULL, feature_version VARCHAR NOT NULL, family VARCHAR NOT NULL, target VARCHAR NOT NULL,
  start_on DATE NOT NULL, counts JSON NOT NULL,
  PRIMARY KEY (mode,feature_version,family,target,start_on)
);
CREATE TABLE IF NOT EXISTS daily_market_features (
  mode VARCHAR NOT NULL, feature_version VARCHAR NOT NULL, security_id VARCHAR NOT NULL, session DATE NOT NULL,
  observation_at DATE NOT NULL, available_at TIMESTAMPTZ NOT NULL, clock_basis VARCHAR NOT NULL,
  computed_at TIMESTAMPTZ NOT NULL, source_hash VARCHAR NOT NULL,
  reasons UTINYINT[] NOT NULL, flags VARCHAR[] NOT NULL, atr_state DOUBLE, historical_high_state DOUBLE
);
CREATE TABLE IF NOT EXISTS fundamental_feature_snapshots (
  mode VARCHAR NOT NULL, feature_version VARCHAR NOT NULL, cik BIGINT NOT NULL,
  fiscal_year INTEGER NOT NULL, fiscal_quarter INTEGER NOT NULL, period_end DATE NOT NULL,
  available_at TIMESTAMPTZ NOT NULL, clock_basis VARCHAR NOT NULL, computed_at TIMESTAMPTZ NOT NULL,
  snapshot_id VARCHAR NOT NULL, changed VARCHAR[] NOT NULL, provenance JSON NOT NULL, flags JSON NOT NULL,
  feature_clocks JSON NOT NULL, event JSON
);
"""


@dataclass(frozen=True)
class FeatureSpec:
    mode: str
    groups: tuple[str, ...]
    market: MarketSettings
    sue_lookback: int = 8
    numerical_floor: float = 1e-9

    @property
    def market_definitions(self):
        return {key: value for key, value in market_definitions(self.market).items() if value["group"] in self.groups}

    @property
    def fundamental_definitions(self):
        return {key: value for key, value in FUNDAMENTAL.items() if value["group"] in self.groups}

    def config(self, family):
        if family == "market":
            groups = sorted({value["group"] for value in self.market_definitions.values()})
            return {"engine": ENGINE_VERSION, "family": family, "groups": groups, "settings": asdict(self.market)}
        groups = sorted({value["group"] for value in self.fundamental_definitions.values()})
        return {"engine": ENGINE_VERSION, "family": family, "groups": groups, "normalization": FUND_SOURCE,
                "sue_lookback": self.sue_lookback, "numerical_floor": self.numerical_floor}

    def version(self, family):
        return stable_hash(self.config(family))[:24]

    def catalog(self, family):
        definitions = self.market_definitions if family == "market" else self.fundamental_definitions
        for ordinal, (key, metadata) in enumerate(definitions.items()):
            if key == "sue":
                metadata = {**metadata, "lookback": self.sue_lookback + 5, "minimum": self.sue_lookback + 5,
                            "formula": f"(EPS[t] - EPS[t-4]) / stdev_sample(prior {self.sue_lookback} seasonal changes)"}
            yield {"name": key, "version": self.version(family), "ordinal": ordinal,
                   "availability_policy": ("Verified source clock required in strict. Next XNYS open proxy for "
                                           "exploratory daily bars." if family == "market" else
                                           "Verified input clocks in strict. SEC acceptance proxy allowed in exploratory."),
                   "corporate_action_requirements": (
                       "Verified comparable adjustment and identity for strict. Raw exploratory windows reject known "
                       "or flagged discontinuities." if family == "market" else
                       "Comparable EPS adjustment evidence required for strict per-share comparisons."),
                   "missing_data_policy": "NULL with an explicit reason. No filling or extrapolation.",
                   "numerical_policy": ("Finite values and stable denominators are required. No clipping."
                                        if family == "market" else
                                        f"Finite inputs and denominator magnitude above {self.numerical_floor:g}."),
                   **metadata}


def install(store, spec):
    store.db.execute(DDL)
    for family, table in (("market", "daily_market_features"), ("fundamental", "fundamental_feature_snapshots")):
        columns = {row[0] for row in store.db.execute(f"DESCRIBE {table}").fetchall()}
        version = spec.version(family)
        for definition in spec.catalog(family):
            name = sql_name(definition["name"])
            if name not in columns:
                store.db.execute(f"ALTER TABLE {table} ADD COLUMN {name} DOUBLE")
            store.db.execute("INSERT OR REPLACE INTO feature_definitions VALUES (?, ?, ?, ?)",
                             [version, name, encode(spec.config(family)), encode(definition)])


def sql_name(name):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(f"Invalid feature name {name!r}")
    return name


def insert_arrow(store, table, columns):
    relation = pa.table(columns)
    store.db.register("feature_batch", relation)
    try:
        store.db.execute(f"INSERT INTO {table} BY NAME SELECT * FROM feature_batch")
    finally:
        store.db.unregister("feature_batch")


@dataclass
class Measurements:
    path: Path
    started: float
    size_before: int
    max_spill: int = 0
    max_wal: int = 0

    def sample(self):
        spill = Path(str(self.path) + ".tmp")
        try:
            size = sum(file.stat().st_size for file in spill.iterdir() if file.is_file())
            self.max_spill = max(self.max_spill, size)
        except FileNotFoundError:
            pass
        try:
            self.max_wal = max(self.max_wal, Path(str(self.path) + ".wal").stat().st_size)
        except FileNotFoundError:
            pass

    def summary(self):
        self.sample()
        return {"runtime_seconds": round(perf_counter() - self.started, 4), "peak_rss_bytes": peak_rss_bytes(),
                "sampled_peak_spill_bytes": self.max_spill, "sampled_peak_wal_bytes": self.max_wal,
                "database_before_bytes": self.size_before, "database_bytes": self.path.stat().st_size,
                "disk_free_bytes": shutil.disk_usage(self.path).free}


@contextmanager
def measure(path):
    measurements = Measurements(path, perf_counter(), path.stat().st_size)
    stop = Event()

    def sample():
        while not stop.wait(0.1):
            measurements.sample()

    monitor = Thread(target=sample, daemon=True)
    monitor.start()
    try:
        yield measurements
    finally:
        stop.set()
        monitor.join()


def disk_guard(store, floor_mib, estimated_growth=0):
    required = (floor_mib + store.resources.temp_limit_mib) * 1024**2 + estimated_growth
    free = shutil.disk_usage(store.path).free
    if free < required:
        raise ValueError(f"Insufficient free disk space for feature writes: {free:,} bytes available, {required:,} required")


def checkpoints(store, spec, family, start):
    return {r["target"]: r for r in store.query("""
        SELECT * FROM feature_checkpoints WHERE mode=? AND feature_version=? AND family=? AND start_on=?
    """, [spec.mode, spec.version(family), family, start])}


def finish_target(store, spec, family, target, start, end, digest, source_rows, written, run_id, issues):
    key = [spec.mode, spec.version(family), family, str(target), start]
    store.db.execute("INSERT OR REPLACE INTO feature_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     [*key, end, digest, source_rows, written, run_id])
    store.db.execute("INSERT OR REPLACE INTO feature_quality_issues VALUES (?, ?, ?, ?, ?, ?)", [*key, encode(issues)])


def drop_market_scope(store, spec, target, start, end):
    store.db.execute("""
        DELETE FROM daily_market_features WHERE mode=? AND feature_version=? AND security_id=?
          AND session>=? AND session<?
    """, [spec.mode, spec.version("market"), target, start, end])


def market_bounds(store, end):
    return store.db.execute("SELECT min(session) FROM daily_prices WHERE provider=? AND session<?",
                            [MARKET_PROVIDER, end]).fetchone()[0]


def market_result(spec, aligned, benchmark_series, **anchors):
    return compute_market(aligned.series, benchmark_series, settings=spec.market, mode=spec.mode,
                          groups=tuple({meta["group"] for meta in spec.market_definitions.values()}), **anchors)


def market_positions(aligned, calendar, start, end):
    days, _, index = calendar
    observed = [index[day] for day in aligned.rows if day in index]
    if not observed:
        return np.array([], dtype=np.intp)
    lo = max(min(observed), np.searchsorted(days, start))
    hi = min(max(observed) + 1, np.searchsorted(days, end))
    return np.arange(lo, hi, dtype=np.intp)


def market_clocks(aligned, benchmarks, calendar):
    days, opens, _ = calendar
    known_since = {}
    for source in (aligned, *benchmarks.values()):
        for day, clock in source.known_since.items():
            known_since[day] = max(known_since.get(day, clock), clock)
    # A corrected prior bar can change recursive state for the rest of a contiguous
    # segment. This upper bound applies conservatively to the entire stored vector.
    correction = datetime.min.replace(tzinfo=UTC)
    available = []
    for day, next_open in zip(days, opens):
        correction = max(correction, known_since.get(day, correction))
        available.append(max(next_open, correction))
    return available


def write_market(store, spec, target, digest, computed, dates, clocks, result, positions):
    names = tuple(spec.market_definitions)
    for offset in range(0, len(positions), store.batch_size):
        indices = positions[offset:offset + store.batch_size]
        n = len(indices)
        selected_days = [dates[i] for i in indices]
        arrays = {name: pa.array(result.values[name][indices], type=pa.float64(), from_pandas=True) for name in names}
        for state in ("atr_state", "historical_high_state"):
            feature = {"atr_state": f"wilder_atr_{spec.market.atr_period}", "historical_high_state": "historical_high"}[state]
            values = result.values.get(feature)
            arrays[state] = (pa.array(values[indices], type=pa.float64(), from_pandas=True)
                             if values is not None else pa.nulls(n, pa.float64()))
        # Include flag names only where the source or the calculation reported the condition.
        flag_names = [(name, flags[indices]) for name, flags in sorted(result.flags.items())]
        insert_arrow(store, "daily_market_features", {
            "mode": [spec.mode] * n, "feature_version": [spec.version("market")] * n,
            "security_id": [target] * n, "session": selected_days, "observation_at": selected_days,
            "available_at": [clocks[i] for i in indices], "clock_basis": [MARKET_CLOCK] * n,
            "computed_at": [computed] * n, "source_hash": [digest] * n,
            "reasons": pa.FixedSizeListArray.from_arrays(
                pa.array(np.column_stack([result.reasons[name][indices] for name in names]).ravel(), type=pa.uint8()), len(names)),
            "flags": pa.array([[name for name, mask in flag_names if mask[j]] for j in range(n)],
                              type=pa.list_(pa.string())), **arrays,
        })


def market_anchors(store, spec, target, calendar, old_end, warm_sessions):
    days, _, index = calendar
    boundary = np.searchsorted(days, old_end)
    left = max(0, boundary - warm_sessions - 1)
    if not left or left >= len(days):
        return calendar, {}
    required = {}
    if "risk" in spec.groups:
        required["atr_state"] = "atr_anchor"
    if "trend" in spec.groups:
        required["historical_high_state"] = "historical_high_anchor"
    anchors = {}
    if required:
        anchor = store.db.execute(f"""
            SELECT {','.join(required)} FROM daily_market_features
            WHERE mode=? AND feature_version=? AND security_id=? AND session=?
        """, [spec.mode, spec.version("market"), target, days[left]]).fetchone()
        # A gap can make the stored recursive state unavailable. Replay the prefix
        # in that case to avoid inventing an initialization.
        if not anchor or any(value is None for value in anchor):
            return calendar, {}
        anchors = {name: (0, value) for name, value in zip(required.values(), anchor)}
    return (days[left:], calendar[1][left:], {day: i - left for day, i in index.items() if i >= left}), anchors


def quality_market(result, positions, aligned):
    counts = Counter({code: len(positions) for code in aligned.exclusions})
    if aligned.off_calendar:
        counts["off_exchange_calendar"] = aligned.off_calendar
    for name, flags in result.flags.items():
        count = int(np.count_nonzero(flags[positions]))
        if count:
            counts[name] += count
    return counts


def snapshot_record(snapshot, names):
    values = {name: value for name, value in snapshot.values.items() if name in names}
    if not values:
        return None
    return {"fiscal_year": snapshot.fiscal_year, "fiscal_quarter": snapshot.fiscal_quarter,
            "period_end": snapshot.period_end, "available_at": snapshot.available_at,
            "clock_basis": snapshot.availability_classification, "changed": list(values),
            "provenance": encode({n: snapshot.provenance.get(n, ()) for n in values}),
            "flags": encode({n: snapshot.flags.get(n, ()) for n in values}),
            "feature_clocks": encode({n: snapshot.feature_clocks[n] for n in values}),
            "event": encode(snapshot.event) if snapshot.event and "sue" in values else None, **values}


def fundamental_records(spec, rows, events, actions, start, end, cutoff):
    names = spec.fundamental_definitions
    for snapshot in compute_fundamentals(rows, mode=spec.mode, events=events,
                                         split_events=((a["session"], a["ingested_at"]) for a in actions),
                                         sue_lookback=spec.sue_lookback, numerical_floor=spec.numerical_floor, features=names):
        if not start <= snapshot.period_end < end or snapshot.available_at >= cutoff:
            continue
        if record := snapshot_record(snapshot, names):
            yield record


def write_fundamentals(store, spec, cik, computed, records):
    names = tuple(spec.fundamental_definitions)
    for chunk in batched(records, store.batch_size):
        columns = {key: [row[key] for row in chunk] for key in
                   ("fiscal_year", "fiscal_quarter", "period_end", "available_at", "clock_basis",
                    "snapshot_id", "changed", "provenance", "flags", "feature_clocks", "event")}
        columns.update({name: pa.array([row.get(name) for row in chunk], type=pa.float64()) for name in names})
        insert_arrow(store, "fundamental_feature_snapshots", {
            "mode": [spec.mode] * len(chunk), "feature_version": [spec.version("fundamental")] * len(chunk),
            "cik": [cik] * len(chunk), "computed_at": [computed] * len(chunk), **columns,
        })


def build_market(store, spec, securities, benchmarks, start, end, cutoff, run_id, *, resume, disk_floor):
    totals = Counter()
    selected = {s.security_id for s in securities}
    version = spec.version("market")
    previous = {}
    for row in store.query("""
        SELECT * FROM feature_checkpoints WHERE mode=? AND feature_version=? AND family='market'
        ORDER BY target,start_on
    """, [spec.mode, version]):
        previous.setdefault(row["target"], []).append(row)
    targets = sorted(selected | previous.keys())
    max_end = max([end, *(row["end_before"] for group in previous.values() for row in group)])
    first = market_bounds(store, max_end)
    if first is None:
        # Still report changes when an upstream correction removed an entire source series.
        first = min([start, *(row["start_on"] for group in previous.values() for row in group)])
    calendar = grid(first, end)
    benchmark_ids = {name: s.security_id for name, s in benchmarks.items()}
    benchmark_data = market_inputs(store, benchmark_ids.values(), first, end)
    benchmark_full = {name: align_market(benchmark_data, key, calendar, cutoff, start=first, end=end)
                      for name, key in benchmark_ids.items()}
    benchmark_hashes = {}
    benchmark_has_delayed_changes = any(source.known_since for source in benchmark_full.values())

    def fingerprint(components, key, through):
        if through not in benchmark_hashes:
            signatures = market_signatures(store, benchmark_ids.values(), first, through)
            benchmark_hashes[through] = {name: signatures[bench] for name, bench in sorted(benchmark_ids.items())}
        return "m2:" + stable_hash((components[key], benchmark_hashes[through]))

    definitions = spec.market_definitions
    warm = max(505, *(int(meta["lookback"] or 1) + 5 for meta in definitions.values()
                      if isinstance(meta["lookback"], (int, float))))
    for chunk in batched(targets, max(1, min(32, store.batch_size // 160))):
        disk_guard(store, disk_floor)
        endpoints = {end} | {r["end_before"] for key in chunk for r in previous.get(key, ())}
        signatures = {through: market_signatures(store, chunk, first, through) for through in sorted(endpoints)}
        work = {}
        for target in chunk:
            prior = previous.get(target, ())
            dirty = [r for r in prior if fingerprint(signatures[r["end_before"]], target, r["end_before"]) != r["source_hash"]]
            if dirty:
                # Wider overlapping scopes might also depend on a revised bar or benchmark.
                # Clear this target's current cache and all its scopes atomically.
                with store.transaction():
                    store.db.execute("""
                        DELETE FROM daily_market_features WHERE mode=? AND feature_version=? AND security_id=?
                    """, [spec.mode, version, target])
                    for table in ("feature_checkpoints", "feature_quality_issues"):
                        store.db.execute(f"""
                            DELETE FROM {table} WHERE mode=? AND feature_version=? AND family='market' AND target=?
                        """, [spec.mode, version, target])
                totals["invalidated_targets"] += 1
                prior = ()
            if target not in selected:
                continue
            old = next((row for row in prior if row["start_on"] == start), None)
            digest = fingerprint(signatures[end], target, end)
            if old and old["end_before"] == end and resume:
                totals["skipped_unchanged"] += 1
                continue
            append = bool(resume and old and old["end_before"] < end)
            replace_from = old["end_before"] if append else start
            source_has_delayed_changes = any(part[0] in ("actions", "revisions") for part in signatures[end][target])
            target_calendar, anchors = calendar, {}
            if append and spec.mode == "exploratory" and not (source_has_delayed_changes or benchmark_has_delayed_changes):
                target_calendar, anchors = market_anchors(store, spec, target, calendar, replace_from, warm)
            if not target_calendar[0] or replace_from >= end:
                read_from = first
            else:
                read_from = min(target_calendar[0][0], replace_from)
            work[target] = (digest, old, append, replace_from, target_calendar, anchors, read_from)

        if not work:
            continue
        data = market_inputs(store, work, min(parameters[-1] for parameters in work.values()), end)
        for target, (digest, old, append, replace_from, target_calendar, anchors, read_from) in work.items():
            aligned = align_market(data, target, target_calendar, cutoff, start=read_from, end=end)
            relative = benchmark_full
            if target_calendar is not calendar:
                relative = {name: align_market(benchmark_data, key, target_calendar, cutoff, start=read_from, end=end)
                            for name, key in benchmark_ids.items()}
            positions = market_positions(aligned, target_calendar, replace_from, end)
            clocks = market_clocks(aligned, relative, target_calendar)
            computed = datetime.now(UTC)
            result = None
            quality = Counter()
            if spec.mode == "strict":
                quality["market_availability_and_adjustment_unverified"] = len(positions)
            elif len(positions):
                result = market_result(spec, aligned, {name: value.series for name, value in relative.items()}, **anchors)
                quality = quality_market(result, positions, aligned)
            old_count = old["written_rows"] if append else 0
            if append:
                q = store.db.execute("""
                    SELECT counts FROM feature_quality_issues WHERE mode=? AND feature_version=?
                      AND family='market' AND target=? AND start_on=?
                """, [spec.mode, version, target, start]).fetchone()
                if q:
                    quality.update(json.loads(q[0]))
            with store.transaction():
                drop_market_scope(store, spec, target, replace_from, end)
                if result is not None:
                    write_market(store, spec, target, digest, computed, target_calendar[0], clocks, result, positions)
                written = len(positions) if result is not None else 0
                count = sum(part[1] for part in signatures[end][target] if part[0] == "bars")
                finish_target(store, spec, "market", target, start, end, digest, count,
                              old_count + written, run_id, quality)
            totals["processed"] += 1
            totals["written_rows"] += written
            totals["append_targets"] += bool(append)
            totals["recursive_state_reused"] += bool(anchors)
            totals["source_bars"] += count
            totals["source_detail_rows_loaded"] += len(data.bars[target])
    return totals


def build_fundamentals(store, spec, ciks, start, end, cutoff, run_id, *, resume, disk_floor):
    totals = Counter()
    existing = checkpoints(store, spec, "fundamental", start)
    for chunk in batched(ciks, max(1, min(48, store.batch_size // 100))):
        disk_guard(store, disk_floor)
        rows, events, actions = fundamental_inputs(store, chunk, mode=spec.mode, cutoff=cutoff)
        for cik in chunk:
            digest = stable_hash(([r["version_id"] for r in rows[cik]], events[cik], actions[cik]))
            checkpoint = existing.get(str(cik))
            if resume and checkpoint and checkpoint["end_before"] == end and checkpoint["source_hash"] == digest:
                totals["skipped_unchanged"] += 1
                continue
            computed = datetime.now(UTC)
            records = list(fundamental_records(spec, rows[cik], events[cik], actions[cik], start, end, cutoff))
            quality = Counter()
            for record in records:
                record["snapshot_id"] = stable_hash((cik, spec.mode, spec.version("fundamental"), record))
                for flags in json.loads(record["flags"]).values():
                    quality.update(flags)
            if not rows[cik]:
                quality["no_verified_fundamental_inputs" if spec.mode == "strict" else "no_eligible_fundamental_inputs"] += 1
            params = [spec.mode, spec.version("fundamental"), cik, start, end]
            condition = "mode=? AND feature_version=? AND cik=? AND period_end>=? AND period_end<?"
            old_ids = {r[0] for r in store.db.execute(
                f"SELECT snapshot_id FROM fundamental_feature_snapshots WHERE {condition}", params).fetchall()}
            current_ids = {r["snapshot_id"] for r in records}
            new_records = [r for r in records if r["snapshot_id"] not in old_ids]
            with store.transaction():
                if old_ids - current_ids:
                    store.db.execute(f"""
                        DELETE FROM fundamental_feature_snapshots WHERE {condition}
                          AND snapshot_id IN (SELECT unnest(?::VARCHAR[]))
                    """, [*params, sorted(old_ids - current_ids)])
                write_fundamentals(store, spec, cik, computed, new_records)
                finish_target(store, spec, "fundamental", cik, start, end, digest, len(rows[cik]),
                              len(records), run_id, quality)
            totals["processed"] += 1
            totals["observation_versions"] += len(rows[cik])
            totals["valid_snapshots"] += sum(any(r[name] is not None for name in r["changed"]) for r in records)
            totals["written_rows"] += len(new_records)
            totals["replaced_snapshots"] += len(old_ids - current_ids)
    return totals


def build(store, spec, securities, benchmarks, start, end, *, disk_floor, resume, operation, issuer_targets=None):
    issuer_targets = securities if issuer_targets is None else issuer_targets
    reserve_estimate = (len(securities) * (end - start).days * 5 // 7
                        * (8 * len(spec.market_definitions) + 24) if spec.mode == "exploratory" else 0)
    if spec.mode == "exploratory" and spec.fundamental_definitions:
        reserve_estimate += len(issuer_targets) * 200_000
    disk_guard(store, disk_floor, reserve_estimate)
    run_id = str(uuid4())
    cutoff = datetime.now(UTC)
    scope = {"operation": operation, "start": start, "end": end, "security_count": len(securities),
             "benchmarks": list(benchmarks), "cohort_sha256": stable_hash([s.security_id for s in securities]),
             "groups": spec.groups, "resume": resume, "issuer_targets": len(issuer_targets)}
    with measure(store.path) as measurements:
        with store.transaction():
            install(store, spec)
            store.db.execute("""
                UPDATE feature_computation_runs SET status='interrupted',finished_at=current_timestamp
                WHERE status='running'
            """)
            store.db.execute("INSERT INTO feature_computation_runs VALUES (?, ?, ?, NULL, 'running', ?, NULL, NULL)",
                             [run_id, spec.mode, cutoff, encode(scope)])
        try:
            totals = {}
            if spec.market_definitions:
                totals["market"] = build_market(store, spec, securities, benchmarks, start, end, cutoff, run_id,
                                               resume=resume, disk_floor=disk_floor)
            if spec.fundamental_definitions:
                ciks = sorted({s.cik for s in issuer_targets if s.cik is not None and not s.benchmark})
                totals["fundamental"] = build_fundamentals(store, spec, ciks, start, end, cutoff, run_id,
                                                           resume=resume, disk_floor=disk_floor)
            store.db.execute("CHECKPOINT")
            summary = {"run_id": run_id, "mode": spec.mode, "versions": {k: spec.version(k) for k in totals},
                       **scope, **totals, **measurements.summary(), "provider_requests": 0, "cost_usd": 0,
                       "valuation": VALUATION_REASON}
        except BaseException as error:
            store.db.execute("""
                UPDATE feature_computation_runs SET finished_at=current_timestamp,status='failed',detail=?
                WHERE run_id=?
            """, [str(error), run_id])
            raise
        store.db.execute("""
            UPDATE feature_computation_runs SET finished_at=current_timestamp,status='complete',metrics=?
            WHERE run_id=?
        """, [encode(summary), run_id])
    return summary
