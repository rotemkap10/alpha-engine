"""Recover conditional historical paths in fixed, progressively larger archive cohorts."""
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date
from hashlib import sha256
from itertools import batched
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, ProviderError, RequestBudget
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import identity_ledger, save_json
from alpha_engine.features.pead_evidence import digest
from alpha_engine.features.research_benchmark import (
    base_months, classify_stage, date_support, held_window_flags, predictor_rows, registration, summary,
)
from alpha_engine.features.research_universe import (
    BENCHMARKS, DEVELOPMENT, LOCK, Universe, grid, intervals_for, load, market_presence,
    read_action_windows, retained_evidence,
)
from alpha_engine.features.return_labels import plan_window
from alpha_engine.features.sec_cover_archive import PERIODS, source_covers
from alpha_engine.insider.prospective_market import ACTIONS, MarketHTTP
from alpha_engine.insider.shadow import retain

STAGES = (100, 500, 1000, 3000)
MAX_COVER_GAP_DAYS = 420
FUNDAMENTALS = ("revenue_yoy_growth", "revenue_acceleration", "operating_margin", "operating_margin_yoy_change",
                "free_cash_flow_margin", "debt_to_equity", "diluted_eps_yoy_growth")
MARKET = ("simple_return_20", "relative_return_iwm_20", "realized_volatility_20", "beta_spy_20")


def seeded_order(rows):
    """Interleave archive-depth and venue strata with no future return input."""
    bins = defaultdict(list)
    for row in rows:
        first = row["first_session"]
        depth = "unobserved" if first is None else "long" if first.year <= 2017 else "mid" if first.year < 2020 else "short"
        venue = row["exchange"] if row["exchange"] in ("XNAS", "XNYS") else "other"
        bins[(depth, venue, bool(row["cik"]))].append(row)
    # Sequential round robin across strata preserves one fixed nested cohort.
    groups = []
    for key, group in sorted(bins.items()):
        group.sort(key=lambda r: sha256(f'phase5d.cover.1:{r["security_id"]}'.encode()).digest(), reverse=True)
        groups.append(group)
    ordering = []
    while groups:
        for group in groups:
            ordering.append(group.pop())
        groups = [group for group in groups if group]
    return ordering


def cohort(store, reports, output, size):
    manifest = reports/"phase1d_alpaca_cohort.json"
    ids = [sid for sid in load(manifest) if sid not in BENCHMARKS.values()]
    path = output/"cohort.json"
    if not path.exists():
        rows = store.query("""
            WITH firsts AS (
                SELECT security_id,min(session) AS first_session FROM daily_prices
                WHERE provider='alpaca' AND session<DATE '2023-01-01'
                  AND security_id IN (SELECT unnest(?::VARCHAR[]))
                GROUP BY 1
            )
            SELECT m.security_id,m.cik,m.ticker,m.exchange,m.security_type,f.first_session
            FROM securities_master m LEFT JOIN firsts f USING(security_id)
            WHERE m.security_id IN (SELECT unnest(?::VARCHAR[])) AND NOT m.benchmark
        """, [ids, ids])
        if len(rows) != len(ids):
            raise ValueError("Archive cohort does not match the frozen equity manifest")
        save_json(path, {"manifest_sha256": digest(manifest), "rows": seeded_order(rows),
                         "selection": "full manifest; nested venue, depth and CIK strata; hashed issue ID order"})
    frozen = load(path)
    if digest(manifest) != frozen["manifest_sha256"]:
        raise ValueError("Archived equity cohort changed after cohort selection")
    return frozen["rows"][:size]


def divide_long_gaps(spans, points):
    """Even the conditional tier will not bridge two cover points more than 420 days apart."""
    from dataclasses import replace

    result = []
    for span in spans:
        points_by_day = {}
        for claim in sorted(points, key=lambda p: (p.day, p.accession, p.sha256)):
            if (span.brackets(claim.day, claim.day) and claim.symbol == span.symbol
                    and claim.share_class == span.first.share_class and claim.venue == span.first.venue):
                points_by_day.setdefault(claim.day, claim)
        first = last = None
        for point in points_by_day.values():
            if last and (point.day-last.day).days > MAX_COVER_GAP_DAYS:
                if first.day < last.day:
                    result.append(replace(span, first=first, last=last))
                first = None
            first, last = first or point, point
        if first and first.day < last.day:
            result.append(replace(span, first=first, last=last))
    return result


def evidence(settings, output, store, size):
    reports = settings.data_dir/"reports"
    selected = cohort(store, reports, output, size)
    refs = {r["security_id"]: r for r in selected if r["cik"] and r["security_type"] == "common_stock"}
    _, legacy, actions, _ = retained_evidence(settings, refs)
    periods = (load(output/f"sec_notes_{p}.json") for p in PERIODS)
    by_cik = source_covers(periods, {r["cik"] for r in refs.values()})
    intervals = {}
    conflicts = set()
    for sid, ref in refs.items():
        points = set(by_cik[ref["cik"]])
        previous = legacy.get(sid, ())
        for span in previous:
            points.update((span.first, span.last))
        spans = divide_long_gaps(intervals_for(ref, points), points)
        if any(not any(s.brackets(old.first.day, old.last.day) for s in spans) for old in previous):
            conflicts.add(sid)
        if spans:
            intervals[sid] = spans
    return selected, refs, by_cik, intervals, actions, conflicts


def action_checkpoint(settings, output, intervals, previous, size):
    receipt = output/"scale_actions.json"
    raw = settings.data_dir/"raw/phase5d_alpaca"
    raw.mkdir(parents=True, exist_ok=True)
    recorded = load(receipt) if receipt.is_file() else {"groups": [], "runs": []}
    if recorded["runs"] and recorded["runs"][-1]["stop"] in {"throttled", "access_restricted", "provider_backoff"}:
        raise ValueError("The saved provider restriction must be resolved before continuing collection")
    done = {sym for g in recorded["groups"] if g["status"] == "complete_response" for sym in g["symbols"]}
    symbols = sorted({span.symbol for spans in intervals.values() for span in spans
                      if not any(w.first <= span.first.day and min(span.last.day, LOCK) <= w.last
                                 for w in previous.get(span.symbol, ()))} - done)
    timer = perf_counter()
    budget = RequestBudget(2, (len(symbols)+23)//24*5 + 1)
    market = MarketHTTP("alpaca", "alpha-engine/0.1 (private research)", HttpSettings(timeout=20, attempts=1),
                        budget, DiskCache(raw, 0, budget), max_bytes=4*1024**2)
    for group in batched(symbols, 24):
        params = {"symbols": ",".join(group), "start": "2018-10-01", "end": "2023-04-30", "limit": 1000,
                  "data_quality": "all"}
        entry = {"symbols": list(group), "receipts": []}
        token = None
        status = "incomplete_pagination"
        try:
            for _ in range(5):
                body, source = market.get(ACTIONS+"?"+urlencode(params))
                packet = json.loads(body)
                contents = packet.get("corporate_actions")
                if not isinstance(contents, dict) or not all(isinstance(v, list) for v in contents.values()):
                    raise ValueError("Unrecognized corporate-action response")
                if any(not any((k == "symbol" or k.endswith("_symbol")) and isinstance(v, str)
                               for k, v in action.items()) for group_events in contents.values() for action in group_events):
                    status = "missing_action_symbol"
                    break
                entry["receipts"].append({"file": retain(raw,body,source.payload_sha256).name,
                                          "url": source.source_url, "sha256": source.payload_sha256,
                                          "retrieved_at": source.retrieved_at})
                token = packet.get("next_page_token")
                if not token:
                    status = "complete_response"
                    break
                params["page_token"] = token
        except ProviderError as error:
            status = error.code
        recorded["groups"].append({**entry, "status": status})
        save_json(receipt, recorded)
        if budget.halted:
            break
    measured = {"stage_size": size, "requested_uncached_symbols": len(symbols), "network": asdict(budget.counters),
                "runtime_seconds": round(perf_counter()-timer, 3), "peak_rss_bytes": peak_rss_bytes(),
                "stop": budget.halted.code if budget.halted else None}
    recorded["runs"].append(measured)
    save_json(receipt, recorded)
    return measured


def compatibility(values, universe, calendar, presences, cfg):
    counts = {str(h): {"rows": [], "exclusions": Counter()} for h in cfg["standard_horizons"]}
    for row in values:
        flags = held_window_flags(calendar, row, universe, presences, cfg)
        row["flags"] = flags
        for h, views in flags.items():
            reasons = set(views["SPY"]) | set(views["IWM"])
            if not reasons:
                counts[h]["rows"].append(row)
            counts[h]["exclusions"].update(reasons)
    return {h: {**summary(x["rows"]), "overlapping_exclusions": dict(x["exclusions"])} for h,x in counts.items()}


def matrix(store, records, momentum, output, size):
    file = output/f"development_features_{size}.parquet"
    temp = file.with_suffix(".tmp")
    current_market = ",".join(f"m.{name}" for name in MARKET)
    current_financial = ",".join(f"f.{name}" for name in FUNDAMENTALS)
    rank_rows = {(r["security_id"], r["decision_session"]): r for r in momentum}
    data_dir = store.path.parent.parent
    source = data_dir/"reports/phase3c_momentum/predictors_only.parquet"
    keys = []
    for r in sorted(records, key=lambda r:(r["decision_session"],r["security_id"])):
        momentum_row = rank_rows.get((r["security_id"], r["decision_session"]))
        keys.append({"security_id":r["security_id"], "cik":r["cik"], "decision_session":r["decision_session"],
                     "decision_at":r["decision_at"], "anchor_session":r["market_observation_session"],
                     "identity_accessions":[r["interval"].first.accession,r["interval"].last.accession],
                     "identity_sha256":[r["interval"].first.sha256,r["interval"].last.sha256],
                     "momentum_formation_supported":momentum_row is not None,
                     "path_63":bool(momentum_row and momentum_row["window"].mature and
                                    not any(momentum_row["path_reasons"].values())),
                     "standard_path_flags_json":json.dumps(r["flags"],sort_keys=True),
                     "momentum_path_flags_json":json.dumps(momentum_row["path_reasons"],sort_keys=True)
                                                if momentum_row else None,
                     "path_5":not r["flags"]["5"]["SPY"] and not r["flags"]["5"]["IWM"],
                     "path_20":not r["flags"]["20"]["SPY"] and not r["flags"]["20"]["IWM"],
                     "path_60":not r["flags"]["60"]["SPY"] and not r["flags"]["60"]["IWM"],
                     "path_90":not r["flags"]["90"]["SPY"] and not r["flags"]["90"]["IWM"]})
    # One projected key relation and a bounded Arrow result. No endpoint price or forward returns.
    store.db.register("recovered_formation",pa.Table.from_pylist(keys))
    try:
        result = store.db.execute(f"""
            SELECT d.*,p.raw_price_momentum AS raw_252_21_price_momentum,
                   p.vendor_daily_median_dollar_volume_20,
                   m.source_hash AS market_feature_provenance, {current_market},
                   f.snapshot_id,f.available_at AS fundamental_availability_proxy_at,
                   f.period_end AS fundamental_period_end,{current_financial}
            FROM recovered_formation d
            LEFT JOIN read_parquet(?) p ON p.security_id=d.security_id AND p.decision_session=d.decision_session
                 AND p.decision_at=d.decision_at AND p.decision_session<DATE '2023-01-01'
                 AND d.momentum_formation_supported
            LEFT JOIN LATERAL (
                SELECT * FROM daily_market_features m WHERE m.security_id=d.security_id AND m.session=d.anchor_session
                  AND m.session<d.decision_session AND m.available_at<d.decision_at AND m.mode='exploratory'
                  AND d.momentum_formation_supported
                ORDER BY m.feature_version DESC LIMIT 1
            ) m ON true
            LEFT JOIN LATERAL (
                SELECT * FROM fundamental_feature_snapshots f
                WHERE f.cik=d.cik AND f.mode='exploratory' AND f.clock_basis='sec_acceptance_proxy'
                  AND f.available_at<d.decision_at AND f.period_end<d.decision_session
                  AND f.period_end>=d.decision_session-INTERVAL 190 DAY
                ORDER BY f.period_end DESC,f.available_at DESC,f.snapshot_id DESC LIMIT 1
            ) f ON true
            WHERE d.decision_session >= DATE '2020-01-01' AND d.decision_session<DATE '2023-01-01'
            ORDER BY d.decision_session,d.security_id
        """,[str(source)]).fetch_arrow_table()
    finally:
        store.db.unregister("recovered_formation")
    pq.write_table(result,temp,compression="zstd",row_group_size=4096)
    os.replace(temp,file)
    all_features = ("raw_252_21_price_momentum","vendor_daily_median_dollar_volume_20",*MARKET,*FUNDAMENTALS)
    complete = [r for r in result.select(["cik","decision_session","path_60","raw_252_21_price_momentum",
                                         "revenue_yoy_growth","operating_margin"]).to_pylist()
                if r["path_60"] and all(r[k] is not None for k in
                   ("raw_252_21_price_momentum","revenue_yoy_growth","operating_margin"))]
    return {"file":str(file.relative_to(data_dir)), "sha256":digest(file), "rows":result.num_rows,
            "present_by_predictor":{name:result.num_rows-result[name].null_count for name in all_features},
            "joint_momentum_revenue_margin_and_60_session_path":{
                "rows":len(complete),"issuers":len({r["cik"] for r in complete}),
                "decision_months":len({r["decision_session"] for r in complete}),
                "counts_by_year":dict(Counter(str(r["decision_session"].year) for r in complete))},
            "historical_numeric_outcomes_in_matrix": False}


def certify(settings, store, output, selected, refs, points, intervals, actions, conflicts, size):
    timer = perf_counter()
    stage_policy = registration()
    cal = grid(date(2016, 11, 25), LOCK)
    days, _, offset = cal
    equity_ids = set(refs)
    official, halts = identity_ledger(settings)
    universe = Universe(intervals, actions, official, halts)
    source = settings.data_dir/"reports/phase3c_momentum/predictors_only.parquet"
    predictors = defaultdict(list)
    dates = set()
    for row in predictor_rows(source):
        dates.add(row["decision_session"])
        if row["security_id"] in equity_ids:
            predictors[row["security_id"]].append(row)
    windows = {day: plan_window(cal, day, stage_policy["benchmark_horizon"], momentum=True) for day in dates}
    benchmark_presence = market_presence(store, set(BENCHMARKS.values()), "open", DEVELOPMENT)
    paired, formed, base = [], [], []
    exclusion = Counter()
    stage_counts = {str(h): Counter() for h in stage_policy["standard_horizons"]}
    for subset in batched(sorted(intervals), 96):
        sub = Universe({sid: intervals[sid] for sid in subset}, actions, official, halts)
        prior = stage_policy["universe_minimum_previous_sessions"]
        short_bars = market_presence(store, set(subset), "close", days[min(offset[day] for day in dates)-prior])
        opens = market_presence(store, set(subset), "open", DEVELOPMENT)
        opens.update(benchmark_presence)
        batch_base, missing = base_months(dates, sub, cal, short_bars, prior)
        exclusion.update(missing)
        coverage = compatibility(batch_base, sub, cal, opens, stage_policy)
        for horizon, stats in coverage.items():
            stage_counts[horizon].update(stats["overlapping_exclusions"])
        batch_rank, _ = classify_stage([r for sid in subset for r in predictors[sid]], sub, cal, windows,
                                        opens, stage_policy)
        paired.extend(r for r in batch_rank if r["window"].mature and not any(r["path_reasons"].values()))
        formed.extend(batch_rank)
        base.extend(batch_base)

    marker = settings.data_dir/"reports/phase5a/issuer_months.parquet"
    prior_rows = pq.read_table(marker, columns=["security_id","decision_session","path_flags_json"]).to_pylist()
    old = {(r["security_id"],r["decision_session"]) for r in prior_rows}
    now = {(r["security_id"],r["decision_session"]) for r in base}
    old_issues, now_issues = ({sid for sid, _ in keys} for keys in (old, now))
    base60 = {(r["security_id"],r["decision_session"]) for r in base if not (r["flags"]["60"]["SPY"] or r["flags"]["60"]["IWM"])}
    old60 = {(r["security_id"],r["decision_session"]) for r in prior_rows
             if all(not json.loads(r["path_flags_json"])["60"][b] for b in BENCHMARKS)}
    summary_by_horizon = {}
    for h, excluded in stage_counts.items():
        supported = [r for r in base if not (r["flags"][h]["SPY"] or r["flags"][h]["IWM"])]
        summary_by_horizon[h] = {**summary(supported), "overlapping_exclusions":dict(excluded)}
    coverage_result = {"version":"phase5d.recovery.v1", "stage_target":size, "examined":len(selected),
                       "current_common_stock_with_cik":len(refs),
                       "issues_with_one_matching_notes_point":sum(
                           any(claim.symbol==r["ticker"] and claim.venue==r["exchange"] and claim.share_class!="other"
                               for claim in points.get(r["cik"],())) for r in refs.values()),
                       "corroborated_issue_intervals":sum(map(len,intervals.values())),
                       "issues_with_bookends":len(intervals),
                       "previous_bookend_span_not_wholly_reproduced":len(conflicts),
                       "issues_with_bookends_and_action_reply":sum(spans[0].symbol in actions for spans in intervals.values()),
                       "current_conditional_formation":summary(base), "formation_exclusions":dict(exclusion),
                       "new_vs_5a_issues":len(now_issues-old_issues), "new_vs_5a_issuer_months":len(now-old),
                       "old_5a_issues_outside_this_result":len(old_issues-now_issues),
                       "old_5a_months_not_in_this_result":len(old-now),
                       "new_60_session_paths_vs_5a":len(base60-old60),
                       "old_60_session_paths_not_in_this_result":len(old60-base60),
                       "paired_5_20_60_90_paths":summary_by_horizon,
                       "momentum_formation":summary(formed),
                       "momentum_paired_63_session_paths":summary(paired),
                       "momentum_readiness":date_support(paired,windows,stage_policy["momentum"]),
                       "strict_admissions":0,"vendor_supported_total_return_admissions":0,
                       "historical_numeric_outcomes_accessed":False}
    if base and size >= 100:
        coverage_result["matrix"] = matrix(store,base,formed,output,size)
    coverage_result.update(runtime_seconds=round(perf_counter()-timer,3),peak_rss_bytes=peak_rss_bytes(),cost_usd=0)
    return coverage_result


def execute(settings, output, operation, size):
    from fcntl import LOCK_EX, LOCK_NB, flock

    timer = perf_counter()
    with (output/"recovery.lock").open("a") as lock:
        flock(lock, LOCK_EX|LOCK_NB)
        if operation == "verify":
            from alpha_engine.insider.readiness import verify
            checked = verify(settings, settings.data_dir/"event_intelligence/insider.duckdb")
            raw = settings.data_dir/"raw/phase5d_sec_notes"
            for period in PERIODS:
                receipt = load(raw/f"{period}_receipt.json")
                if digest(raw/f"{period}_notes.zip") != receipt["sha256"]:
                    raise ValueError("Retained SEC archive failed identity evidence verification")
            verified = []
            for file in sorted(output.glob("coverage_*.json")):
                record = load(file)
                expected = record.get("matrix")
                if not expected:
                    continue
                source = settings.data_dir/expected["file"]
                if (digest(source) != expected["sha256"] or
                        any(digest(output/f"sec_notes_{p}.json") != sha for p,sha in record["interval_sources_sha256"].items())):
                    raise ValueError("Recovered matrix or source claims changed")
                parquet = pq.ParquetFile(source)
                if (parquet.metadata.num_rows != expected["rows"] or
                        any(name.startswith(("outcome", "forward_return")) for name in parquet.schema.names)):
                    raise ValueError("Unexpected recovered feature matrix")
                keys = set()
                for batch in parquet.iter_batches(columns=["security_id", "decision_session", "anchor_session",
                        "decision_at", "fundamental_availability_proxy_at"], batch_size=4096, use_threads=False):
                    for row in batch.to_pylist():
                        key = row["security_id"],row["decision_session"]
                        fundamental = row["fundamental_availability_proxy_at"]
                        if (key in keys or not row["anchor_session"] < key[1] < LOCK or
                                (fundamental is not None and not fundamental < row["decision_at"])):
                            raise ValueError("Unexpected duplicate or timing in recovered feature matrix")
                        keys.add(key)
                verified.append({"stage":record["stage_target"],"unique_clocked_rows":len(keys)})
            checked["recovered_matrices_verified"] = verified
            checked["cover_archive_checksums_verified"] = len(PERIODS)
            checked["total_verification_runtime_seconds"] = round(perf_counter()-timer,3)
            checked["total_verification_peak_rss_bytes"] = peak_rss_bytes()
            save_json(output/"frozen_verification.json", checked)
            return
        if size not in STAGES:
            raise ValueError("Unregistered cohort size")
        steps = {b:a for a,b in zip(STAGES,STAGES[1:])}
        predecessor = steps.get(size)
        if predecessor:
            old = load(output/f"coverage_{predecessor}.json")
            if old["new_60_session_paths_vs_5a"] == 0:
                raise ValueError("Prior cohort did not recover any newly supported label paths")
        with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
            selected, refs, points, intervals, actions, conflicts = evidence(settings, output, store, size)
            if operation == "actions":
                result = action_checkpoint(settings,output,intervals,actions,size)
            elif operation == "certify":
                path = output/"scale_actions.json"
                if path.is_file():
                    for symbol, windows in read_action_windows(path, settings.data_dir/"raw/phase5d_alpaca").items():
                        actions[symbol].extend(windows)
                result = certify(settings,store,output,selected,refs,points,intervals,actions,conflicts,size)
                result["total_command_runtime_seconds"] = round(perf_counter()-timer,3)
                result["interval_sources_sha256"] = {p: digest(output/f"sec_notes_{p}.json") for p in PERIODS}
                result["cohort_sha256"] = digest(output/"cohort.json")
                save_json(output/f"coverage_{size}.json", result)
                if size == 3000:
                    save_json(output/"recovered_bookends.json", {"tier":"conditional_survivor",
                              "intervals":[asdict(s) for sid in sorted(intervals) for s in intervals[sid]],
                              "continuous_historical_membership_verified":False})
            else:
                raise ValueError("Unrecognized recovery operation")
        print(json.dumps({k:v for k,v in result.items() if k not in ("formation_exclusions",)},default=str),flush=True)
