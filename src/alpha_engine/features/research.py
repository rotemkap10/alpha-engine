"""Historical feature inspection and bounded coverage measurement."""

from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from itertools import batched
from pathlib import Path
from time import perf_counter
import csv
import gzip
import json

import numpy as np

from alpha_engine.features.market import REASONS
from alpha_engine.features.source import FUND_SOURCE, MARKET_CLOCK, MARKET_PROVIDER, RAW_BASIS, align_market, fundamental_inputs, grid, market_inputs, table_exists
from alpha_engine.features.store import (
    VALUATION_REASON, fundamental_records, market_bounds, market_clocks, market_positions, market_result,
    measure, quality_market,
)
from alpha_engine.features.valuation import VALUATION_NAMES


def feature_status(store):
    if not table_exists(store, "feature_definitions"):
        return {"initialized": False, "valuation": VALUATION_REASON}
    queries = {
        "definitions": "SELECT feature_version,count(*) AS features,any_value(configuration) AS configuration FROM feature_definitions GROUP BY 1 ORDER BY 1",
        "market": "SELECT mode,feature_version,count(*) AS rows,count(DISTINCT security_id) AS instruments,min(session) AS first,max(session) AS last FROM daily_market_features GROUP BY 1,2 ORDER BY 1,2",
        "fundamental": "SELECT mode,feature_version,count(*) AS snapshots,count(DISTINCT cik) AS issuers,min(period_end) AS first,max(period_end) AS last FROM fundamental_feature_snapshots GROUP BY 1,2 ORDER BY 1,2",
        "checkpoints": "SELECT mode,feature_version,family,count(*) AS targets,sum(source_rows) AS source_rows,sum(written_rows) AS written_rows FROM feature_checkpoints GROUP BY 1,2,3 ORDER BY 1,2,3",
        "recent_runs": "SELECT * FROM feature_computation_runs ORDER BY started_at DESC LIMIT 12",
    }
    return {"initialized": True, "database_bytes": store.path.stat().st_size,
            **{name: store.query(sql) for name, sql in queries.items()}, "valuation": VALUATION_REASON}


def inspect(store, spec, security, benchmarks, session, cutoff, period_end):
    started = perf_counter()
    dates = grid(session, session + timedelta(days=1))
    now = datetime.now(UTC)
    if cutoff is None:
        cutoff = min(dates[1][0] + timedelta(microseconds=1), now) if dates[0] else min(
            datetime.combine(session + timedelta(days=1), datetime.min.time(), tzinfo=UTC), now)
    elif cutoff > now:
        raise ValueError("A decision timestamp cannot be in the future")
    context = {"ticker": security.ticker, "security_id": security.security_id, "cik": security.cik,
               "benchmark": security.benchmark, "session": session, "decision_cutoff": cutoff, "mode": spec.mode,
               "computed_at": now, "market": {}, "fundamental": {},
               "research_limitations": ["current_cohort_survivorship_bias", "unverified_historical_listing_eligibility"]}
    if spec.market_definitions:
        context["market"] = inspect_market(store, spec, security, benchmarks, session, cutoff, dates)
    if spec.fundamental_definitions:
        context["fundamental"] = inspect_fundamentals(store, spec, security.cik, cutoff, period_end)
    if "valuation" in spec.groups:
        context["valuation"] = {name: {"value": None, "missing_reason": VALUATION_REASON} for name in VALUATION_NAMES}
    context["runtime_seconds"] = round(perf_counter() - started, 4)
    return context


def inspect_market(store, spec, security, benchmarks, session, cutoff, date_only_grid):
    end = session + timedelta(days=1)
    first = market_bounds(store, end)
    available = date_only_grid[1][0] if date_only_grid[0] else None
    sources = {}
    used_revision_cutoffs = {}
    reasons = {}
    values = {}
    flags = ()
    if available is None:
        missing = "not_an_xnys_session"
    elif available >= cutoff:
        missing = "bar_availability_proxy_at_or_after_cutoff"
    elif spec.mode == "strict":
        available = None
        missing = "market_availability_and_adjustment_unverified"
    elif first is None:
        missing = "no_market_history"
    else:
        missing = None
        calendar = grid(first, end)
        ids = {"security": security.security_id, **{ticker: s.security_id for ticker, s in benchmarks.items()}}
        inputs = market_inputs(store, set(ids.values()), first, end)
        aligned = {name: align_market(inputs, key, calendar, cutoff) for name, key in ids.items()}
        own = aligned.pop("security")
        available = market_clocks(own, aligned, calendar)[-1]
        result = market_result(spec, own, {ticker: source.series for ticker, source in aligned.items()})
        index = calendar[2][session]
        values = {name: float(arr[index]) if np.isfinite(arr[index]) else None for name, arr in result.values.items()}
        reasons = {name: REASONS[int(arr[index])] for name, arr in result.reasons.items()}
        flags = tuple(sorted({name for name, mask in result.flags.items() if mask[index]} | set(own.exclusions)))
        for label, source in {"security": own, **aligned}.items():
            source_rows = list(source.rows.values())
            if source_rows:
                sources[label] = {
                    "security_id": ids[label], "provider": MARKET_PROVIDER, "price_basis": RAW_BASIS,
                    "window_start": min(source.rows), "window_end": max(source.rows),
                    "session_observation": source.rows.get(session),
                    "source_payload_count": len({(r.get("source_url"), r.get("payload_sha256")) for r in source_rows}),
                }
            if source.known_since:
                used_revision_cutoffs[label] = max(source.known_since.values())
    vector = {}
    for name in spec.market_definitions:
        value = values.get(name)
        vector[name] = {"value": value, "feature_version": spec.version("market"),
                        "missing_reason": None if value is not None else missing or reasons.get(name, "unsupported")}
    return {"observation_session": session, "available_at": available, "earliest_decision_is_strictly_after": available,
            "clock_basis": MARKET_CLOCK if available is not None else None, "source_provenance": sources,
            "latest_dependency_revision": used_revision_cutoffs, "flags": flags, "features": vector}


def inspect_fundamentals(store, spec, cik, cutoff, period_end):
    if cik is None:
        records = []
    else:
        rows, events, actions = fundamental_inputs(store, [cik], mode=spec.mode, cutoff=cutoff)
        records = list(fundamental_records(spec, rows[cik], events[cik], actions[cik], datetime.min.date(),
                                           cutoff.date() + timedelta(days=1), cutoff))
    if period_end is None and records:
        period_end = max(r["period_end"] for r in records)
    chosen = {}
    for row in records:
        if row["period_end"] != period_end or row["available_at"] >= cutoff:
            continue
        flags, version_ids, clocks = map(json.loads, (row["flags"], row["provenance"], row["feature_clocks"]))
        for name in row["changed"]:
            if name in chosen and chosen[name]["available_at"] > row["available_at"]:
                continue
            chosen[name] = {"value": row[name], "available_at": row["available_at"],
                            "clock_basis": clocks[name], "flags": flags[name], "normalized_version_ids": version_ids[name],
                            "missing_reason": None if row[name] is not None else ", ".join(flags[name]) or "unsupported",
                            "event": json.loads(row["event"]) if name == "sue" and row["event"] else None}
    ids = sorted({version_id for value in chosen.values() for version_id in value["normalized_version_ids"]})
    provenance = [] if not ids else store.query(f"""
        SELECT version_id,metric,accession,calendar_accession,calendar_dependency_accessions,
               input_observation_ids,input_concepts,method,vintage,acceptance_proxy_at,verified_available_at
        FROM {FUND_SOURCE} WHERE version_id IN (SELECT unnest(?::VARCHAR[])) ORDER BY version_id
    """, [ids])
    missing = ("no_linked_issuer" if cik is None else "no_verified_fundamental_inputs" if spec.mode == "strict"
               else "no_eligible_quarter_feature_at_cutoff")
    result = {}
    for name in spec.fundamental_definitions:
        result[name] = {"feature_version": spec.version("fundamental"), **chosen.get(name, {
            "value": None, "available_at": None, "clock_basis": None, "flags": [], "missing_reason": missing,
            "normalized_version_ids": [], "event": None})}
    return {"period_end": period_end, "features": result, "source_provenance": provenance}


class Coverage:
    """Aggregate coverage while retaining one security/issuer-year in memory at a time."""

    def __init__(self, writer, definitions):
        self.writer = writer
        self.definitions = definitions
        self.summary = defaultdict(Counter)
        self.yearly = defaultdict(Counter)
        self.feature_targets = Counter()
        self.feature_year_targets = Counter()
        self.reason_counts = defaultdict(Counter)
        self.quality = defaultdict(Counter)
        self.roles = defaultdict(Counter)

    def push(self, family, role, target, ticker, years, valid, *, rows, valid_rows, reasons=None, quality=None):
        group = self.summary[family]
        group["targets"] += 1
        group["snapshot_or_daily_rows"] += rows
        group["valid_snapshot_or_daily_rows"] += valid_rows
        group["targets_with_values"] += bool(valid_rows)
        self.roles[family, role]["targets"] += 1
        self.roles[family, role]["valid_snapshot_or_daily_rows"] += valid_rows
        if quality:
            self.quality[family].update(quality)
        if reasons:
            self.reason_counts[family].update(reasons)
        if self.writer:
            self.writer.writerow((family, role, target, ticker, "", "*", valid_rows))
        touched = set()
        for year, feature_counts in zip(years, valid):
            for feature, count in feature_counts.items():
                if not count:
                    continue
                self.yearly[family, role, year][feature] += count
                self.feature_year_targets[family, role, year, feature] += 1
                touched.add(feature)
                if self.writer:
                    self.writer.writerow((family, role, target, ticker, year, feature, count))
        for feature in touched:
            self.feature_targets[family, role, feature] += 1

    def result(self):
        for family, role in self.roles:
            for name, definition in self.definitions.items():
                if (definition["group"] in ("sue", "fundamental")) == (family == "fundamental"):
                    self.feature_targets.setdefault((family, role, name), 0)
        return {
            "totals": dict(self.summary), "roles": {".".join(key): value for key, value in sorted(self.roles.items())},
            "by_year": [{"family": family, "role": role, "year": year, "feature": name, "values": count,
                         "targets": self.feature_year_targets[family, role, year, name]}
                        for (family, role, year), counts in sorted(self.yearly.items()) for name, count in sorted(counts.items())],
            "coverage_by_feature": [{"family": family, "role": role, "feature": name,
                                     "group": self.definitions[name]["group"], "targets": targets,
                                     "values": sum(counts[name] for (current, kind, _), counts in self.yearly.items()
                                                   if current == family and kind == role)}
                                    for (family, role, name), targets in sorted(self.feature_targets.items())],
            "missing_value_reasons": dict(self.reason_counts), "quality_flags": dict(self.quality),
            "catalog": self.definitions,
        }


def market_audit(store, spec, securities, benchmarks, start, end, cutoff, coverage, calculate):
    definitions = spec.market_definitions
    if not calculate:
        return cached_market_audit(store, spec, securities, start, end, cutoff, coverage)
    first = market_bounds(store, end)
    if first is None:
        return
    calendar = grid(first, end)
    dates = calendar[0]
    years = np.array([day.year for day in dates])
    benchmark_data = market_inputs(store, [s.security_id for s in benchmarks.values()], first, end)
    peers = {name: align_market(benchmark_data, s.security_id, calendar, cutoff) for name, s in benchmarks.items()}
    series = {name: source.series for name, source in peers.items()}
    for chunk in batched(securities, max(1, min(32, store.batch_size // 160))):
        data = market_inputs(store, [s.security_id for s in chunk], first, end)
        for security in chunk:
            target = security.security_id
            aligned = align_market(data, target, calendar, cutoff)
            positions = market_positions(aligned, calendar, start, end)
            clocks = market_clocks(aligned, peers, calendar)
            positions = positions[np.array([clocks[i] < cutoff for i in positions], dtype=bool)]
            role = "benchmark" if security.benchmark else "equity"
            if not len(positions) or spec.mode == "strict":
                reason = "market_availability_and_adjustment_unverified" if len(positions) else "no_eligible_bar"
                quality = {reason: len(positions) or 1}
                coverage.push("market", role, target, security.ticker, (), (), rows=len(positions), valid_rows=0,
                              reasons={reason: len(positions) * len(definitions)}, quality=quality)
                continue
            result = market_result(spec, aligned, series)
            valid = np.column_stack([np.isfinite(result.values[name][positions]) for name in definitions])
            selected_years = years[positions]
            all_years = np.unique(selected_years)
            counts = [dict(zip(definitions, np.count_nonzero(valid[selected_years == year], axis=0).tolist())) for year in all_years]
            reasons = np.bincount(np.concatenate([result.reasons[name][positions] for name in definitions]))
            coverage.push("market", role, target, security.ticker, (int(y) for y in all_years), counts,
                          rows=len(positions), valid_rows=int(np.count_nonzero(np.any(valid, axis=1))),
                          reasons={REASONS[i]: int(count) for i, count in enumerate(reasons) if i and count},
                          quality=quality_market(result, positions, aligned))


def cached_market_audit(store, spec, securities, start, end, cutoff, coverage):
    definitions = spec.market_definitions
    table = "daily_market_features"
    if not table_exists(store, table):
        return
    columns = {r[0] for r in store.db.execute(f"DESCRIBE {table}").fetchall()}
    if set(definitions) - columns:
        return
    names = ",".join(definitions)
    for chunk in batched(securities, max(1, min(16, store.batch_size // 200))):
        data = store.query(f"""
            SELECT security_id,session,reasons,flags,{names} FROM {table}
            WHERE mode=? AND feature_version=? AND security_id IN (SELECT unnest(?::VARCHAR[]))
                AND session>=? AND session<? AND available_at<?
            ORDER BY security_id,session
        """, [spec.mode, spec.version("market"), [s.security_id for s in chunk], start, end, cutoff])
        grouped = defaultdict(list)
        for row in data:
            grouped[row["security_id"]].append(row)
        for security in chunk:
            target = security.security_id
            rows = grouped[target]
            by_year = defaultdict(Counter)
            quality, reasons = Counter(), Counter()
            valid_rows = 0
            for row in rows:
                names_valid = [name for name in definitions if row[name] is not None]
                valid_rows += bool(names_valid)
                by_year[row["session"].year].update(names_valid)
                quality.update(row["flags"])
                reasons.update(REASONS[code] for code in row["reasons"] if code)
            if not rows:
                reasons["no_materialized_rows"] += 1
            coverage.push("market", "benchmark" if security.benchmark else "equity", target, security.ticker,
                          by_year, by_year.values(), rows=len(rows), valid_rows=valid_rows, reasons=reasons, quality=quality)


def fundamental_audit(store, spec, securities, start, end, cutoff, coverage, calculate):
    tickers = {s.cik: s.ticker for s in securities if not s.benchmark and s.cik is not None}
    definitions = spec.fundamental_definitions
    if not calculate and not table_exists(store, "fundamental_feature_snapshots"):
        return
    for chunk in batched(sorted(tickers), max(1, min(48, store.batch_size // 100))):
        if calculate:
            rows, events, actions = fundamental_inputs(store, chunk, mode=spec.mode, cutoff=cutoff)
        for cik in chunk:
            if calculate:
                records = fundamental_records(spec, rows[cik], events[cik], actions[cik], start, end, cutoff)
            else:
                records = store.query("""
                    SELECT * FROM fundamental_feature_snapshots
                    WHERE mode=? AND feature_version=? AND cik=? AND period_end>=? AND period_end<? AND available_at<?
                """, [spec.mode, spec.version("fundamental"), cik, start, end, cutoff])
            by_year = defaultdict(Counter)
            availability = Counter()
            reasons, quality = Counter(), Counter()
            total_rows = valid_rows = 0
            for row in records:
                total_rows += 1
                flags_by_feature = json.loads(row["flags"])
                clocks = json.loads(row["feature_clocks"])
                valid = [name for name in row["changed"] if row[name] is not None]
                valid_rows += bool(valid)
                by_year[row["fiscal_year"]].update(valid)
                for name in row["changed"]:
                    flags = flags_by_feature[name]
                    if row[name] is None:
                        reasons.update(flags or ["missing_input"])
                    else:
                        quality.update(flags)
                        availability[clocks[name]] += 1
                if "sue" in valid and row["event"]:
                    quality["sue_" + str(json.loads(row["event"]).get("vintage", "event"))] += 1
            if not total_rows:
                reasons["no_verified_fundamental_inputs" if spec.mode == "strict" else "no_eligible_fundamental_snapshot"] += 1
            coverage.push("fundamental", "issuer", cik, tickers[cik], by_year, by_year.values(),
                          rows=total_rows, valid_rows=valid_rows, reasons=reasons, quality=quality + availability)


def audit_features(store, spec, securities, benchmarks, start, end, calculate, output, *, issuer_targets=None):
    issuer_targets = securities if issuer_targets is None else issuer_targets
    cutoff = datetime.now(UTC)
    definitions = {d["name"]: d for family in ("market", "fundamental") for d in spec.catalog(family)}
    with measure(store.path) as measurements:
        if output:
            files = tuple(Path(str(output) + suffix) for suffix in (".json", ".md", ".csv.gz"))
            if any(file.exists() for file in files):
                raise ValueError("Choose a new coverage report prefix")
            files[0].parent.mkdir(parents=True, exist_ok=True)
            stream = gzip.open(files[2], "xt", newline="", encoding="utf-8", compresslevel=3)
        else:
            files = ()
            stream = None
        try:
            writer = csv.writer(stream) if stream else None
            if writer:
                writer.writerow(("family", "role", "target", "ticker", "year", "feature", "valid_values"))
            coverage = Coverage(writer, definitions)
            if spec.market_definitions:
                market_audit(store, spec, securities, benchmarks, start, end, cutoff, coverage, calculate)
            if spec.fundamental_definitions:
                fundamental_audit(store, spec, issuer_targets, start, end, cutoff, coverage, calculate)
        finally:
            if stream:
                stream.close()
        output_data = {"mode": spec.mode, "calculated_from_source": calculate, "start": start, "end": end,
                       "cutoff": cutoff, "selected_targets": len(securities), "selected_issuer_ids": len({
                           s.cik for s in issuer_targets if not s.benchmark and s.cik is not None}),
                       "benchmarks": list(benchmarks), **coverage.result(),
                       "valuation": {name: {"valid_values": 0, "reason": VALUATION_REASON} for name in VALUATION_NAMES},
                       "no_sector_features": "historical_point_in_time_sector_membership_unavailable",
                       **measurements.summary(), "provider_requests": 0, "cost_usd": 0}
        if output:
            with files[0].open("x", encoding="utf-8") as report:
                json.dump(output_data, report, indent=2, default=str)
            with files[1].open("x", encoding="utf-8") as report:
                report.write(render_report(output_data))
            return {k: v for k, v in output_data.items() if k not in ("by_year", "catalog")} | {
                "reports": [str(file) for file in files]}
        return output_data


def render_report(data):
    basis = "From authoritative sources" if data["calculated_from_source"] else "From materialized cache"
    lines = ["# Feature coverage", "", f"{basis}, {data['mode']} mode, {data['start']} through "
             f"{data['end']} exclusive.", "", "| Family | Targets | Rows | Rows with numeric features |",
             "| --- | ---: | ---: | ---: |"]
    for name, counts in data["totals"].items():
        lines.append(f"| {name} | {counts['targets']:,} | {counts['snapshot_or_daily_rows']:,} | "
                     f"{counts['valid_snapshot_or_daily_rows']:,} |")
    lines += ["", "| Role | Feature | Targets with values | Values |", "| --- | --- | ---: | ---: |"]
    for row in data["coverage_by_feature"]:
        lines.append(f"| {row['role']} | `{row['feature']}` | {row['targets']:,} | {row['values']:,} |")
    lines += ["", "Historical valuation and sector-relative measurements are unavailable with the current evidence.",
              "See the JSON for year and reason counts and the gzip CSV for security totals and nonzero security-year coverage.", ""]
    return "\n".join(lines)
