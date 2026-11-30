"""Observed broad-universe SIP inputs and fixed prospective monthly price cohorts."""
from collections import Counter
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from itertools import batched
from math import isclose, isfinite
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode
import gzip
import json
import os
import re

import exchange_calendars
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.alpaca import ADJUSTMENT, URL, parse_bar
from alpha_engine.data.providers.transport import DiskCache, ProviderError, RequestBudget
from alpha_engine.features.market import compute_market
from alpha_engine.features.momentum_readiness import historical_slices, predictor
from alpha_engine.features.research_benchmark import rank_quintiles
from alpha_engine.features.research_universe import action_terms, load, read_action_windows
from alpha_engine.features.source import align_market, grid, market_inputs, resolve_targets
from alpha_engine.insider.operations import publish
from alpha_engine.insider.prospective_market import ACTIONS, MarketHTTP, previous_session
from alpha_engine.insider.rules import NY
from alpha_engine.insider.shadow import retain

POLICY = Path("config/phase6b_prospective_v1.json")
FEATURES = ("relative_return_iwm_20","realized_volatility_20","rolling_max_drawdown_20","vendor_relative_volume_20",
            "simple_return_20","distance_trailing_high_252","distance_moving_average_200")
CONTROL = {"AAPL","IBM","MSFT","SPY","IWM","XOM","GME","NVDA"}


def json_write(path, value):
    publish(path, json.dumps(value, indent=2, default=str)+"\n")


def parquet_write(path, rows):
    tmp = path.with_suffix(".partial")
    try:
        pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def clock_session(now):
    c = exchange_calendars.get_calendar("XNYS")
    day = now.astimezone(NY).date()
    return c, day, c.is_session(str(day))


def monthly_window(now):
    c, day, session = clock_session(now)
    if not session or c.previous_session(str(day)).month == day.month:
        return None
    opened = c.session_open(str(day)).to_pydatetime()
    if not opened <= now < opened + timedelta(minutes=15):
        return None
    rules = load(POLICY)
    pos = c.sessions.searchsorted(str(day))+rules["entry_delay_sessions"]
    exit_index = pos+rules["holding_sessions"]
    return day, tuple(c.sessions[n].date() for n in (pos,exit_index,exit_index+1))


def first_input_session(cal):
    activation = load(POLICY)["activation_date"]
    day = cal.date_to_session(activation,direction="next")
    return cal.previous_session(day).date()


def latest_recoverable_session(now):
    calendar, day, is_session = clock_session(now)
    # Historical SIP access must allow the provider's 15-minute delay after the actual exchange close.
    if is_session and now >= calendar.session_close(str(day)).to_pydatetime()+timedelta(minutes=15):
        return day
    return previous_session(now)


def missing_sessions(root, now, *, since=None, through=None):
    calendar, _, _ = clock_session(now)
    first = first_input_session(calendar)
    last = latest_recoverable_session(now)
    lower, upper = since or first, through or last
    if not first<=lower<=upper<=last:
        raise ValueError("Recovery range must fall within completed operational sessions")
    gap = []
    for session in calendar.sessions_in_range(str(lower),str(upper)):
        day = session.date()
        root_day = root/str(day)
        summary = root_day/"daily_summary.json"
        if not (summary.is_file() and (root_day/"daily_bars.parquet").is_file() and load(summary)["bar_collection_complete"]):
            gap.append(day)
    return gap


def market_groups(targets):
    counts = Counter(s.ticker for s in targets)
    eligible = [s for s in targets if counts[s.ticker] == 1 and re.fullmatch(r"[A-Z0-9.\-]{1,20}",s.ticker)]
    return list(batched(sorted(eligible,key=lambda s:s.ticker),100)), len(targets)-len(eligible)


def fetch_bars(raw_dir, work, targets, day, now, *, client=None):
    calendar, _, _ = clock_session(now)
    if not first_input_session(calendar)<=day<=latest_recoverable_session(now) or not calendar.is_session(str(day)):
        raise ValueError("Only completed sessions in the prospective operations period are supported")
    groups, excluded = market_groups(targets)
    budget = client.budget if client else RequestBudget(2,len(groups)*3)
    client = client or MarketHTTP("alpaca", "alpha-engine/0.1 (private research)", HttpSettings(timeout=12,attempts=1),
                                  budget,DiskCache(raw_dir,0,budget),max_bytes=4*1024**2)
    raw_dir.mkdir(parents=True, exist_ok=True)
    results, rows = [], []
    for i, group in enumerate(groups):
        by_symbol = {s.ticker:s for s in group}
        checkpoint = work / f"bars_{i:03}.json"
        value = load(checkpoint) if checkpoint.is_file() else {"symbols":list(by_symbol),"rows":[],"sources":[]}
        if value["symbols"] != list(by_symbol):
            raise ValueError("Prospective input manifest changed during capture")
        if value.get("status") == "observed":
            for receipt in value["sources"]:
                if not (raw_dir/(receipt["sha256"]+".gz")).is_file():
                    raise ValueError("Prospective source archive is missing")
            rows.extend(value["rows"])
            results.append(value["status"])
            continue
        query = {"symbols":",".join(by_symbol),"feed":"sip","timeframe":"1Day","adjustment":"raw","start":str(day),
                 "end":str(day),"asof":str(day),"limit":10000}
        values, tokens, receipts = {}, set(), []
        try:
            for _ in range(3):
                blob, source = client.get(URL+"?"+urlencode(query))
                retain(raw_dir,blob,source.payload_sha256)
                receipts.append({"url":source.source_url,"retrieved_at":source.retrieved_at,"sha256":source.payload_sha256})
                payload = json.loads(blob)
                bars, cursor = payload["bars"], payload["next_page_token"]
                if not isinstance(bars,dict) or bars.keys()-by_symbol.keys():
                    raise ValueError("Unexpected SIP response coverage")
                for symbol, series in bars.items():
                    if not isinstance(series,list) or len(series)>1 or symbol in values:
                        raise ValueError("Invalid one-session SIP response")
                    if not series:
                        continue
                    target = by_symbol[symbol]
                    bar = parse_bar(series[0], day, day+timedelta(days=1))
                    values[symbol] = {**asdict(bar), "ticker": symbol,"security_id":target.security_id,
                                      "cik":target.cik,"benchmark":target.benchmark,
                                      "payload_sha256":source.payload_sha256,"source_url":source.source_url,
                                      "retrieved_at":source.retrieved_at}
                if cursor is None:
                    break
                if not isinstance(cursor,str) or not cursor or cursor in tokens:
                    raise ValueError("Invalid SIP cursor")
                tokens.add(cursor)
                query["page_token"]=cursor
            else:
                raise ValueError("SIP page budget exceeded")
        except (ProviderError,TypeError,ValueError,KeyError) as error:
            value.update(status=getattr(error,"code","invalid_payload"),sources=receipts)
            json_write(checkpoint,value)
            results.append(value["status"])
            if budget.halted or value["status"] in {"connection","http_transient"}:
                break
            continue
        value.update(status="observed",rows=list(values.values()),sources=receipts)
        json_write(checkpoint,value)
        rows.extend(value["rows"])
        results.append(value["status"])
    for r in rows:
        r["session"] = date.fromisoformat(str(r["session"]))
        r["retrieved_at"] = datetime.fromisoformat(str(r["retrieved_at"]))
    summary = {"target_names":len(targets),"excluded_identifiers":excluded,"requested_groups":len(groups),
               "observed_group_count":results.count("observed"),"observed_bars":len(rows),"status_counts":dict(Counter(results)),
               "positive_volume_bars":sum(r["volume"]>0 for r in rows),"observed_benchmarks":sorted(r["ticker"] for r in rows if r["benchmark"]),
               "missing_security_ids":sorted({s.security_id for s in targets}-{r["security_id"] for r in rows}),
               "network":asdict(budget.counters),"provider_stop":budget.halted.code if budget.halted else None}
    return rows, summary


def calculate(sid, inputs, calendar, peers, cutoff, settings):
    aligned = align_market(inputs,sid,calendar,cutoff)
    series = aligned.series
    final = len(series.close)-1
    reason, momentum, dollars = predictor(final,(series,*historical_slices(series)),settings["ranking_lookback"],settings["ranking_skip"])
    market = compute_market(series,peers,groups=("returns","risk","volume","trend"))
    fields = {k:float(market.values[k][final]) if isfinite(market.values[k][final]) else None for k in FEATURES}
    return {"rank_reason":reason,"raw_252_21_price_momentum":momentum,"vendor_daily_median_dollar_volume_20":dollars,
            **fields,"feature_reason_codes":{k:int(market.reasons[k][final]) for k in FEATURES}}


def observed_dataset(root, start, day):
    paths = [p for p in sorted(root.glob("*/daily_bars.parquet"))
             if start<=date.fromisoformat(p.parent.name)<=day]
    return ds.dataset(paths,format="parquet") if paths else None


def read_observed(dataset, ids, cutoff):
    result = {}
    if dataset is not None:
        mask = ds.field("security_id").isin(list(ids)) & (ds.field("retrieved_at")<cutoff)
        for batch in dataset.to_batches(filter=mask,batch_size=4096,batch_readahead=1,fragment_readahead=1,use_threads=False):
            for row in batch.to_pylist():
                result.setdefault(row["security_id"],[]).append(row)
    return result


def attach_market_observations(inputs, ids, observed):
    for sid in ids:
        incoming = observed.get(sid)
        if incoming:
            # The archive supplies the earlier vintage. Same-session later provider
            # observations remain separately retained and cannot replace that vintage.
            have = {r["session"] for r in inputs.bars[sid]}
            inputs.bars[sid].extend(r for r in incoming if r["session"] not in have)


def snapshots(store, root, targets, day, cutoff, *, verify):
    rules = load(POLICY)
    end = day + timedelta(days=1)
    broad = grid(day-timedelta(days=400),end)
    start = broad[0][-253]
    calendar = grid(start,end)
    observed = observed_dataset(root,start,day)
    controls = [s for s in targets if s.ticker in CONTROL]
    bench_ids = {s.ticker:s.security_id for s in targets if s.benchmark}
    bench_inputs = market_inputs(store,bench_ids.values(),start,end)
    attach_market_observations(bench_inputs,bench_ids.values(),read_observed(observed,bench_ids.values(),cutoff))
    peers = {ticker:align_market(bench_inputs,sid,calendar,cutoff).series for ticker,sid in bench_ids.items()}
    policy_hash = sha256(POLICY.read_bytes()).hexdigest()
    rows = []
    for group in batched(targets,96):
        ids = [s.security_id for s in group]
        data = market_inputs(store,ids,start,end)
        recent = read_observed(observed,ids,cutoff)
        attach_market_observations(data,ids,recent)
        for s in group:
            evidence = recent.get(s.security_id,[])
            today = next((r for r in evidence if r["session"]==day),None)
            rows.append({"security_id":s.security_id,"ticker":s.ticker,"cik":s.cik,"benchmark":s.benchmark,
                         "reference_observed_at":s.observed_at,"listing_status":s.listing_status,
                         "anchor_session":day,"information_cutoff":cutoff,"computed_at":datetime.now(UTC),"version":rules["version"],
                         "policy_sha256":policy_hash,"market_basis":ADJUSTMENT,"prior_session_observed":today is not None,
                         "prior_bar_sha256":today["payload_sha256"] if today else None,
                         **calculate(s.security_id,data,calendar,peers,cutoff,rules)})
    verification = []
    if verify:
        long_start = date(2016,1,1)
        extended = grid(long_start,end)
        ids = list({*(s.security_id for s in controls),*bench_ids.values()})
        data = market_inputs(store,ids,long_start,end)
        attach_market_observations(data,ids,read_observed(observed_dataset(root,long_start,day),ids,cutoff))
        longer_peers = {t:align_market(data,sid,extended,cutoff).series for t,sid in bench_ids.items()}
        indexed = {r["security_id"]:r for r in rows}
        for s in controls:
            a,b = indexed[s.security_id],calculate(s.security_id,data,extended,longer_peers,cutoff,rules)
            keys = ["raw_252_21_price_momentum","vendor_daily_median_dollar_volume_20",*FEATURES]
            matched = all((a[k] is b[k] is None) or (a[k] is not None and b[k] is not None and isclose(a[k],b[k],rel_tol=1e-10,abs_tol=1e-12)) for k in keys)
            if not matched or a["rank_reason"]!=b["rank_reason"] or a["feature_reason_codes"]!=b["feature_reason_codes"]:
                raise ValueError(f"Incremental market feature disagrees with full history for {s.ticker}")
            verification.append({"ticker":s.ticker,"values_compared":len(keys),"finite_values":sum(a[k] is not None for k in keys)})
    return rows, verification


def fetch_actions(raw_dir, work, targets, first, last):
    groups, _ = market_groups(targets)
    budget = RequestBudget(2,len(groups)*3)
    client = MarketHTTP("alpaca", "alpha-engine/0.1 (private research)", HttpSettings(timeout=12,attempts=1),
                        budget,DiskCache(raw_dir,0,budget),max_bytes=4*1024**2)
    result = {"first":first,"last":last,"groups":[]}
    path = work/"action_evidence.json"
    for group in groups:
        symbols = [s.ticker for s in group]
        query = {"symbols":",".join(symbols),"start":str(first),"end":str(last),"data_quality":"all","limit":1000}
        receipts, tokens, status = [], set(), "incomplete_pagination"
        try:
            for _ in range(3):
                blob, source = client.get(ACTIONS+"?"+urlencode(query))
                data = json.loads(blob)
                if not isinstance(data["corporate_actions"],dict):
                    raise ValueError("Unexpected action response")
                if not all(isinstance(ls,list) and all(isinstance(event,dict) and any(
                        (k=="symbol" or k.endswith("_symbol")) and isinstance(v,str) for k,v in event.items())
                        for event in ls) for ls in data["corporate_actions"].values()):
                    raise ValueError("Unattributed action response")
                payload = retain(raw_dir,blob,source.payload_sha256)
                receipts.append({"file":payload.name,"url":source.source_url,"sha256":source.payload_sha256,
                                 "retrieved_at":source.retrieved_at})
                page = data.get("next_page_token")
                if page is None:
                    status="complete_response"
                    break
                if not isinstance(page,str) or page in tokens:
                    raise ValueError("Invalid action page")
                tokens.add(page)
                query["page_token"]=page
        except (ProviderError,ValueError,TypeError,KeyError) as error:
            status=getattr(error,"code","invalid_action_payload")
        result["groups"].append({"symbols":symbols,"status":status,"receipts":receipts})
        if budget.halted:
            break
    result.update(network=asdict(budget.counters),provider_stop=budget.halted.code if budget.halted else None)
    json_write(path,result)
    return {"complete_groups":sum(x["status"]=="complete_response" for x in result["groups"]),
            "network":result["network"],"provider_stop":result["provider_stop"]}


def finalize_bar_receipts(directory, raw):
    checkpoints = sorted(directory.glob("bars_*.json"))
    if not checkpoints:
        return
    receipts = [{k:v for k,v in load(p).items() if k!="rows"} for p in checkpoints]
    final = directory/"bar_receipts.json"
    if final.is_file():
        existing = load(final)
        if any(group not in existing for group in receipts):
            raise ValueError("Finalized bar source receipts differ from their checkpoints")
    else:
        for group in receipts:
            for receipt in group["sources"]:
                with gzip.open(raw/(receipt["sha256"]+".gz"),"rb") as body:
                    if sha256(body.read(4*1024**2+1)).hexdigest()!=receipt["sha256"]:
                        raise ValueError("Observed bar source digest does not match")
        json_write(final,receipts)
    for p in checkpoints:
        p.unlink()


def capture_day(settings, store, root, *, verify=False, recover_day=None):
    started = perf_counter()
    now = datetime.now(UTC)
    calendar, today, is_session = clock_session(now)
    day = recover_day or previous_session(now)
    directory = root/str(day)
    directory.mkdir(parents=True, exist_ok=True)
    raw = root/"payloads"
    targets, _ = resolve_targets(store, settings.data_dir)
    final = directory/"daily_summary.json"
    joined = directory/"daily_bars.parquet"
    original = load(final) if final.is_file() else {}
    recorded = original.get("bar_collection_complete",False) and joined.is_file()
    if recorded:
        finalize_bar_receipts(directory,raw)
        if verify:
            _, checks = snapshots(store,root,targets,day,datetime.fromisoformat(original["observed_at"]),verify=True)
            result = {"session":day,"controls":checks,"runtime_seconds":round(perf_counter()-started,3),
                      "peak_rss_bytes":peak_rss_bytes(),"network_requests":0,"cost_usd":0}
            json_write(directory/"recomputation.json",result)
            return {**original,"replayed_recomputation":result}
    # Recovery observes past bars at their actual retrieval time. It cannot run
    # the decision or materialize a decision-time predictor snapshot.
    actions_now = recover_day is None and is_session and calendar.previous_session(str(today)).month != today.month
    pending = [load(p) for p in root.glob("decisions/*/decision.json") if not p.with_name("outcomes.json").is_file()]
    waiting = recover_day is None and any(p["status"]=="recorded" and p["maturity_session"]<=str(today) for p in pending)
    if recorded and not (actions_now or waiting):
        return {**original,"already_recorded":True}
    summary = dict(original)
    if not recorded:
        rows, summary = fetch_bars(raw,directory,targets,day,now)
        if rows:
            parquet_write(joined,rows)
    cutoff = datetime.now(UTC)
    if not recorded:
        summary.update(session=day,observed_at=cutoff,bar_collection_complete=
                       summary["requested_groups"]==summary["observed_group_count"],cost_usd=0,
                       collection_kind="catchup" if recover_day is not None else "regular_input")
    if summary["bar_collection_complete"] and (actions_now or waiting):
        first = grid(day-timedelta(days=400),day+timedelta(days=1))[0][-253]
        action_path = directory/"action_evidence.json"
        if not action_path.is_file():
            summary["action_collection"] = fetch_actions(raw,directory,targets,first,today)
    needs_snapshot = (verify or actions_now) and recover_day is None and not (directory/"feature_snapshot.parquet").is_file()
    if summary["bar_collection_complete"] and joined.is_file() and needs_snapshot:
        snap, checks = snapshots(store,root,targets,day,cutoff,verify=verify)
        parquet_write(directory/"feature_snapshot.parquet",snap)
        summary["snapshots_written"] = len(snap)
        summary["momentum_and_liquidity_present"] = sum(r["raw_252_21_price_momentum"] is not None and
                                                       r["vendor_daily_median_dollar_volume_20"] is not None for r in snap)
        summary["recomputation_checks"] = checks
    elif not recorded:
        summary["snapshots_written"] = 0
    if not recorded:
        summary.update(runtime_seconds=round(perf_counter()-started,3),peak_rss_bytes=peak_rss_bytes())
    elif (actions_now or waiting) and summary==original:
        return {**original,"already_recorded":True}
    json_write(final,summary)
    if summary["bar_collection_complete"] and joined.is_file():
        finalize_bar_receipts(directory,raw)
    return summary


def freeze_decision(root):
    now = datetime.now(UTC)
    schedule = monthly_window(now)
    if not schedule or now.astimezone(NY).date() < date.fromisoformat(load(POLICY)["activation_date"]):
        return {"status":"outside_monthly_decision_window"}
    session, (entry, exit_, maturity) = schedule
    target = root/"decisions"/str(session)
    target.mkdir(parents=True,exist_ok=True)
    final = target/"decision.json"
    if final.is_file():
        return load(final)
    rules = load(POLICY)
    prior = previous_session(now)
    source = root/str(prior)
    snapshot = source/"feature_snapshot.parquet"
    actions = source/"action_evidence.json"
    latest = grid(prior-timedelta(days=400),prior+timedelta(days=1))[0]
    first = latest[-253]
    rows, eligible, reasons = [], [], Counter()
    if snapshot.is_file() and actions.is_file():
        action_receipt = load(actions)
        known = all(datetime.fromisoformat(r["retrieved_at"])<now for g in action_receipt["groups"] for r in g["receipts"])
        windows = read_action_windows(actions,root/"payloads") if known else {}
        captured = pq.ParquetFile(snapshot).read(use_threads=False).to_pylist()
        iwm = next((r for r in captured if r["ticker"]==rules["benchmark"] and r["benchmark"]),None)
        benchmark_ready = bool(iwm and iwm["anchor_session"]==prior and iwm["computed_at"]<now
                               and iwm["prior_session_observed"] and iwm["ticker"] in windows)
        if not benchmark_ready:
            reasons["benchmark_predecision_coverage_missing"] += 1
        for row in captured:
            safe = next((w for w in windows.get(row["ticker"],()) if w.first<=first and w.last>=session),None)
            _, flags = action_terms(safe,(),first,session,formation=True)
            valid = bool(not row["benchmark"] and row["cik"] and row["listing_status"]=="listed_observed"
                     and row["reference_observed_at"]<now
                     and row["anchor_session"]==prior and row["computed_at"]<now and row["prior_session_observed"]
                     and row["raw_252_21_price_momentum"] is not None and row["vendor_daily_median_dollar_volume_20"] is not None)
            if valid and not flags:
                eligible.append({**row,"decision_session":session,"signal":row["raw_252_21_price_momentum"]})
            elif not row["benchmark"]:
                reasons.update(flags or ("insufficient_predecision_inputs",))
        if benchmark_ready and len(eligible)>=rules["minimum_names"]:
            ranked = rank_quintiles(eligible)
            num = sum(r["quintile"]==5 for r in ranked)
            rows = [{**r,"rank_from_low":i+1,"momentum_weight":1/num if r["quintile"]==5 else 0.,
                     "equal_weight":1/len(eligible)} for i,r in enumerate(ranked)]
    frozen_at = datetime.now(UTC)
    if monthly_window(frozen_at) != schedule:
        return {"status":"decision_clock_missed_during_validation"}
    if rows:
        parquet_write(target/"cohorts.parquet",rows)
    result = {"status":"recorded" if rows else "incomplete_formation_evidence","decision_at":frozen_at,
              "available_information_cutoff":now,"session":session,
              "version":rules["version"],"policy_sha256":sha256(POLICY.read_bytes()).hexdigest(),"entry_session":entry,
              "exit_session":exit_,"maturity_session":maturity,"target":"60_session_iwm_relative_open_price",
              "round_trip_bps":rules["round_trip_bps_per_basket"],"eligible_names":len(eligible),"frozen_names":len(rows),
              "exclusions":dict(reasons),"feature_sha256":sha256(snapshot.read_bytes()).hexdigest() if snapshot.is_file() else None,
              "action_scope_sha256":sha256(actions.read_bytes()).hexdigest() if actions.is_file() else None}
    json_write(final,result)
    return result


def mature_outcomes(root):
    """Price only prospective frozen decisions using subsequently observed sidecar legs."""
    current = datetime.now(UTC)
    today = current.astimezone(NY).date()
    previous = previous_session(current)
    action_file = root/str(previous)/"action_evidence.json"
    if not action_file.is_file():
        return []
    windows = read_action_windows(action_file,root/"payloads")
    decisions = []
    calendar = exchange_calendars.get_calendar("XNYS")
    for p in sorted(root.glob("decisions/*/decision.json")):
        meta = load(p)
        final = p.with_name("outcomes.json")
        if final.is_file() or meta["status"]!="recorded" or today<date.fromisoformat(meta["maturity_session"]) \
           or current<calendar.session_open(meta["maturity_session"]).to_pydatetime():
            continue
        first,last = (date.fromisoformat(meta[k]) for k in ("entry_session","exit_session"))
        legs = []
        for day in (first,last):
            source = root/str(day)/"daily_bars.parquet"
            values = pq.ParquetFile(source).read(use_threads=False).to_pylist() if source.is_file() else []
            legs.append({r["security_id"]:r for r in values if r["volume"]>0 and r["open"]>0})
        results = []
        def compute(sid, ticker):
            safe = next((w for w in windows.get(ticker,()) if w.first<=first and w.last>=last),None)
            adjusted, flags = action_terms(safe,(),first,last,formation=False)
            before, after = (refs.get(sid) for refs in legs)
            if not before or not after:
                return None, ["missing_observed_open_or_volume"],None
            marks = [{"open":r["open"],"sha256":r["payload_sha256"],"retrieved_at":r["retrieved_at"]} for r in (before,after)]
            if before["ticker"]!=ticker or after["ticker"]!=ticker:
                return None,["unresolved_frozen_ticker_continuity"],marks
            if flags or adjusted:
                return None,list(flags) or ["unverified_ratio"],marks
            return after["open"]/before["open"]-1,[],marks
        base, why_base, base_marks = compute("seed-iwm","IWM")
        for row in pq.ParquetFile(p.with_name("cohorts.parquet")).read(use_threads=False).to_pylist():
            val, why, marks = compute(row["security_id"],row["ticker"])
            results.append({"security_id":row["security_id"],"momentum_weight":row["momentum_weight"],
                            "equal_weight":row["equal_weight"],"price_return":val,"iwm_relative":val-base if val is not None and base is not None else None,
                            "censors":why+why_base,"entry_exit_marks":marks})
        fully_priced = all(r["iwm_relative"] is not None for r in results)
        gross = {name:sum(r[name+"_weight"]*r["iwm_relative"] for r in results) for name in ("momentum","equal")} if fully_priced else None
        cost = meta["round_trip_bps"]/10_000
        report = {"decision":meta["session"],"observed_at":current,"chosen_name_count":len(results),"iwm_marks":base_marks,
                  "priced":sum(r["iwm_relative"] is not None for r in results),"gross_baskets_vs_iwm":gross,
                  "net_baskets_vs_iwm":{k:v-cost for k,v in gross.items()} if gross else None,"outcomes":results}
        json_write(final,report)
        decisions.append(report["decision"])
    return decisions
