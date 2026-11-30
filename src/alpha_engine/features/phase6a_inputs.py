"""Outcome-blind registration, feature catalogue audit, and fixed label requests."""
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date
from hashlib import sha256
from itertools import batched
from math import isfinite, log
from pathlib import Path
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.features.conditional_paths import identity_ledger
from alpha_engine.features.pead_evidence import digest
from alpha_engine.features.regimes import BENCHMARK_FEATURES, CLOCK_STEP, MIN_BREADTH
from alpha_engine.features.research_benchmark import disjoint_count, rank_quintiles, request_for
from alpha_engine.features.research_universe import (
    BENCHMARKS, LOCK, Cover, Interval, Universe, grid, load, read_action_windows,
)
from alpha_engine.features.return_labels import evaluate, path_reasons, plan_window
from alpha_engine.features.study import CONTEXT_FEATURES, load_context

POLICY = Path("config/phase6a_v1.json")
FAMILY_MARKET = {"returns", "volume", "anomalies", "trend", "risk"}
BASE = ("security_id", "cik", "decision_session", "decision_at", "anchor_session", "snapshot_id",
        "fundamental_availability_proxy_at", "fundamental_period_end", "market_feature_provenance",
        "path_60", "path_63", "momentum_formation_supported", "raw_252_21_price_momentum",
        "vendor_daily_median_dollar_volume_20", "revenue_yoy_growth", "operating_margin")


def policy_for(settings):
    p = load(POLICY)
    if (p["lock"] != str(LOCK) or p["ml_horizon"] != 60 or p["momentum_horizon"] != 63
            or p["ml_benchmark"] != "IWM" or digest("config/phase5a_research_v1.json") != p["phase5a_policy_sha256"]):
        raise ValueError("Historical study registration changed")
    reports = settings.data_dir/"reports"
    if any(digest(reports/name) != expected for name, expected in p["input_sha256"].items()):
        raise ValueError("Phase 5D or market context input changed")
    return p


def cited_universe(settings):
    reports, raw = (settings.data_dir/part for part in ("reports", "raw"))
    covers = load(reports/"phase5d/recovered_bookends.json")["intervals"]
    intervals = defaultdict(list)
    for span in covers:
        points = {key: Cover(**{**span[key], "day": date.fromisoformat(span[key]["day"])}) for key in ("first", "last")}
        intervals[span["security_id"]].append(Interval(**{**span, **points}))
    actions = defaultdict(list)
    files = (("phase4f/action_receipts.json","phase4f_evidence"), ("phase5a/benchmark_actions.json","phase5a_evidence"),
             ("phase5d/scale_actions.json","phase5d_alpaca"))
    for name, origin in files:
        for symbol, windows in read_action_windows(reports/name, raw/origin).items():
            actions[symbol].extend(windows)
    official, halts = identity_ledger(settings)
    return Universe(intervals, actions, official, halts)


def context_file(settings):
    p = load(Path("src/alpha_engine/features/phase3a_protocol_v1.json"))
    return load_context(settings.data_dir, p)


def read_rows(settings, calendar):
    path = settings.data_dir/"reports/phase5d/development_features_3000.parquet"
    days, next_opens, index = calendar
    rows = pq.read_table(path, columns=list(BASE), use_threads=False).to_pylist()
    keys = set()
    for row in rows:
        day = row["decision_session"]
        key = row["security_id"], day
        at, f = row["decision_at"], row["fundamental_availability_proxy_at"]
        if (not day < LOCK or day not in index or index[day] == 0 or row["anchor_session"] != days[index[day]-1]
                or at != next_opens[index[day]-1]+CLOCK_STEP or (f is not None and not f < at) or key in keys):
            raise ValueError("Recovered feature matrix has a duplicate or violates an availability clock")
        keys.add(key)
    return rows


def external_definitions(catalogue):
    definitions = {
        f"{ticker}_{name}": {**catalogue[base], "name": f"{ticker}_{name}", "benchmark": ticker.upper()}
        for ticker in ("iwm", "spy") for name, base in BENCHMARK_FEATURES.items()
    }
    shares = {"survivor_cohort_advancing_share": "Fraction of eligible stocks with positive one-session returns",
              "survivor_cohort_return_dispersion": "Sample standard deviation of eligible one-session simple returns"}
    for name, description in shares.items():
        definitions[name] = {"description": description, "minimum": MIN_BREADTH,
                             "availability_policy": "Last completed session with next-open proxy",
                             "limitations": "Historical returns for a fixed surviving cohort"}
    definitions["raw_252_21_price_momentum"] = {
        "description": "252-session trailing price momentum with a 21-session skip",
        "availability_policy": "Completed vendor closes and Phase 5D formation screen",
        "limitations": "Raw price change omits dividends. Formation rejects unresolved split windows.",
    }
    definitions["log_vendor_dollar_volume_20"] = {
        "description": "Natural log of trailing 20-session median vendor daily close times volume",
        "availability_policy": "Completed vendor sessions through the predecision anchor",
        "limitations": "Liquidity proxy uses vendor bar semantics and may include extended-hours volume.",
    }
    return definitions


def feature_audit(store, rows, context, policy):
    catalogue = {r["name"]: json.loads(r["definition"]) for r in store.query(
        "SELECT name,definition FROM feature_definitions ORDER BY name")}
    market = [name for name, entry in catalogue.items() if entry["group"] in FAMILY_MARKET]
    financial = sorted(set(catalogue)-set(market))
    if len(catalogue)+len(CONTEXT_FEATURES) != 131 or not all(k.isidentifier() for k in catalogue):
        raise ValueError("Unexpected feature catalogue coverage")
    keys = ["security_id", "cik", "decision_at", "anchor_session", "snapshot_id",
            "fundamental_availability_proxy_at", "market_feature_provenance"]
    index = {"row_id":list(range(len(rows))), **{k:[r[k] for r in rows] for k in keys}}
    names = ",".join([*(f'm."{k}" AS "{k}"' for k in market), *(f'f."{k}" AS "{k}"' for k in financial)])
    store.db.register("phase6a_feature_keys", pa.Table.from_pydict(index))
    try:
        data = store.db.execute(f"""
            SELECT k.row_id,{names}
            FROM phase6a_feature_keys k
            LEFT JOIN daily_market_features m ON m.security_id=k.security_id AND m.session=k.anchor_session
              AND m.session<DATE '2023-01-01' AND m.available_at<k.decision_at AND m.mode='exploratory'
              AND m.source_hash=k.market_feature_provenance
            LEFT JOIN fundamental_feature_snapshots f ON f.cik=k.cik AND f.snapshot_id=k.snapshot_id
              AND f.clock_basis='sec_acceptance_proxy' AND f.available_at=k.fundamental_availability_proxy_at
              AND f.available_at<k.decision_at AND f.period_end<CAST(k.decision_at AS DATE)
              AND f.mode='exploratory'
            ORDER BY k.row_id
        """).fetch_arrow_table()
    finally:
        store.db.unregister("phase6a_feature_keys")
    if data.num_rows != len(rows) or data["row_id"].to_pylist() != list(range(len(rows))):
        raise ValueError("Feature source join duplicated or removed a registered key")
    for r in rows:
        control = context.get(r["decision_session"])
        if control is None or not control["context_available_at"] < r["decision_at"]:
            raise ValueError("Market context arrived after a recovered decision")
    arrays = {k:np.asarray(data[k],dtype=float) for k in catalogue}
    arrays.update({k:np.array([context[r["decision_session"]][k] for r in rows],dtype=float) for k in CONTEXT_FEATURES})
    for name in ("revenue_yoy_growth","operating_margin"):
        original = np.array([r[name] for r in rows],dtype=float)
        if not np.allclose(arrays[name],original,rtol=0,atol=0,equal_nan=True):
            raise ValueError("Core financial value differs from its recorded snapshot")
    arrays["raw_252_21_price_momentum"] = np.array([r["raw_252_21_price_momentum"] for r in rows],dtype=float)
    dollars = np.array([r["vendor_daily_median_dollar_volume_20"] for r in rows],dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        arrays["log_vendor_dollar_volume_20"] = np.where(dollars>0,np.log(dollars),np.nan)
    registered = policy["market"]+policy["context"]+policy["fundamentals"]
    core = np.array([r["path_60"] and all(r[k] is not None and isfinite(r[k]) for k in policy["ml_core"]) for r in rows])
    years = np.array([r["decision_session"].year for r in rows])
    definitions = {**catalogue, **external_definitions(catalogue)}
    summaries={}
    for k, arr in arrays.items():
        finite = np.isfinite(arr)
        strongest=None
        for candidate in registered:
            if candidate==k:
                continue
            other=arrays[candidate]
            pair = finite & np.isfinite(other)
            if pair.sum()<30:
                continue
            x,y=arr[pair],other[pair]
            x=x-x.mean()
            y=y-y.mean()
            den=np.linalg.norm(x)*np.linalg.norm(y)
            if den>1e-12:
                corr=float(np.clip(x@y/den,-1,1))
                if strongest is None or abs(corr)>abs(strongest["pearson"]):
                    strongest={"feature":candidate,"pearson":corr,"pair_rows":int(pair.sum())}
        group = catalogue.get(k,{}).get("group","context" if k in CONTEXT_FEATURES else "recovered_market")
        reason = ("registered" if k in registered else "absolute_price_scale" if k.startswith(("moving_average_","historical_high"))
                  else "event_definition_outside_monthly_scope" if k=="sue"
                  else "limited_history_or_alternate_representation")
        summaries[k]={"group":group,"usable_rows":int(finite.sum()),"missing_rows":int(len(rows)-finite.sum()),
                      "by_year":{str(y):int((finite & (years==y)).sum()) for y in (2020,2021,2022)},
                      "core_rows_present":int((finite & core).sum()),"largest_pair_correlation_with_registered":strongest,
                      "disposition":reason,"definition":definitions[k]}
    return arrays, core, {"catalogue_count":len(catalogue)+len(CONTEXT_FEATURES),
                          "recovered_market_fields":2,"matrix_rows":len(rows),"audit":summaries,
                          "post_cutoff_values_projected":False}


def folds_for(rows, windows, calendar, policy):
    days, _, index = calendar
    bounds = [date.fromisoformat(v) for v in policy["date_bounds"]]
    decisions = np.array([r["decision_session"].toordinal() for r in rows])
    maturities = np.array([w.maturity.toordinal() for w in windows])
    result=[]
    for lower,upper in zip(bounds,bounds[1:]):
        start = next(day for day in days if day>=lower)
        embargo = days[index[start]-policy["embargo_sessions"]]
        train=(decisions<embargo.toordinal())&(maturities<embargo.toordinal())
        valid=(decisions>=start.toordinal())&(decisions<upper.toordinal())
        result.append({"name":str(start),"start":start,"before":upper,"train_maturity_before":embargo,
                       "train":train,"validation":valid,
                       "purged":int(((decisions<start.toordinal()) & ~train).sum())})
    return result


def support(rows, mask):
    values=[r for r,keep in zip(rows,mask,strict=True) if keep]
    return {"rows":len(values),"issuers":len({r["cik"] for r in values}),
            "months":len({r["decision_session"] for r in values})}


def readiness(rows, windows, folds, policy, observed=None):
    active = observed if observed is not None else np.ones(len(rows),bool)
    seen = np.zeros(len(rows),bool)
    details=[]
    for fold in folds:
        train = fold["train"] & active
        valid = fold["validation"] & active
        if np.any(seen & valid):
            raise ValueError("Validation folds overlap")
        seen |= valid
        train_sizes, validation_sizes=(support(rows,m) for m in (train,valid))
        passed = all(train_sizes[k]>=v for k,v in policy["minimum_training"].items()) and all(
                     validation_sizes[k]>=v for k,v in policy["minimum_validation"].items())
        details.append({k:v for k,v in fold.items() if k not in ("train","validation")} |
                       {"train":train_sizes,"validation":validation_sizes,"passed":passed,
                        "last_train_maturity":max((w.maturity for w,b in zip(windows,train,strict=True) if b),default=None),
                        "first_validation_entry":min((w.entry for w,b in zip(windows,valid,strict=True) if b),default=None)})
    valid_months = {w.decision:w for w,v in zip(windows,seen,strict=True) if v}
    disjoint = disjoint_count(valid_months.values())
    return {"folds":details,"oos":support(rows,seen),"disjoint_holds":disjoint,
            "passed":all(x["passed"] for x in details) and len(valid_months)>=policy["minimum_oos_months"]
                     and disjoint>=policy["minimum_oos_disjoint_holds"]}


def request_digest(rows, requests):
    hashes=sha256()
    for row, jobs in zip(rows,requests,strict=True):
        line=json.dumps((row["security_id"],row["decision_session"],[asdict(v) for v in jobs]),
                        sort_keys=True,default=str,separators=(",",":"))
        hashes.update(line.encode()+b"\n")
    return hashes.hexdigest()


def prepare(settings, store, policy):
    calendar = grid(date(2016,11,25),LOCK)
    days, _, grid_index = calendar
    rows = read_rows(settings,calendar)
    indexed = {(r["security_id"],r["decision_session"]):i for i,r in enumerate(rows)}
    context = context_file(settings)
    arrays, core, audit = feature_audit(store, rows, context, policy)
    reference=cited_universe(settings)
    normal = {"cost_bps":policy["cost_bps"]}
    ml, ml_requests, ml_index = [],[],[]
    for i, row in enumerate(rows):
        if not core[i]:
            continue
        decision=row["decision_session"]
        window=plan_window(calendar,decision,60)
        interval=reference.identity(row["security_id"],days[grid_index[decision]-20],decision)
        if interval is None:
            raise ValueError("Recovered 60-session candidate has no matching bookends")
        job=request_for(reference,row,interval,window,"IWM",normal)
        if path_reasons(job):
            raise ValueError("Recovered ML reasons differ from frozen eligibility")
        ml.append(row)
        ml_requests.append((job,))
        ml_index.append(i)
    windows=[r[0].window for r in ml_requests]
    folds=folds_for(ml,windows,calendar,policy)
    ready=readiness(ml,windows,folds,policy)
    phase5d = load(settings.data_dir/"reports/phase5d/coverage_3000.json")
    valid_days = {date.fromisoformat(day) for day in phase5d["momentum_readiness"]["qualifying_dates"]}
    if not phase5d["momentum_readiness"]["passed"]:
        raise ValueError("Frozen 63-session Phase 5D readiness failed")
    wanted = [dict(r,signal=r["raw_252_21_price_momentum"])
              for r in rows if r["momentum_formation_supported"] and r["decision_session"] in valid_days]
    ranked = rank_quintiles(wanted)
    per_day=defaultdict(list)
    for r in ranked:
        per_day[r["decision_session"]].append(r)
    for group in per_day.values():
        group.sort(key=lambda r:(r["vendor_daily_median_dollar_volume_20"],r["security_id"]))
        for n,row in enumerate(group):
            row["liquidity_bin"]=1+5*n//len(group)
    momentum, momentum_requests = [],[]
    for row in ranked:
        if not row["path_63"]:
            continue
        day=row["decision_session"]
        ix=grid_index[day]
        window=plan_window(calendar,day,63,momentum=True)
        interval=reference.identity(row["security_id"],days[ix-253],day)
        if interval is None:
            raise ValueError("Recovered momentum lookback lacks bookends")
        jobs=tuple(request_for(reference,row,interval,window,b,normal) for b in BENCHMARKS)
        if any(path_reasons(j) for j in jobs):
            raise ValueError("Recovered momentum reasons differ from frozen eligibility")
        momentum.append(row)
        momentum_requests.append(jobs)
    censors=Counter()
    all_flags=pq.read_table(settings.data_dir/"reports/phase5d/development_features_3000.parquet",
                           columns=["momentum_path_flags_json"],use_threads=False)[0].to_pylist()
    for r in ranked:
        if not r["path_63"]:
            flags=json.loads(all_flags[indexed[r["security_id"],r["decision_session"]]])
            censors.update(set(x for leg in flags.values() for x in leg))
    manifest={"version":policy["version"],"policy_sha256":digest(POLICY),"registered_input_sha256":policy["input_sha256"],
              "momentum":{"formed_ranked":len(ranked),"registered_outcomes":len(momentum),
                          "eligible_months":sorted(valid_days),"censored":len(ranked)-len(momentum),
                          "overlapping_censor_reasons":dict(censors),"request_sha256":request_digest(momentum,momentum_requests)},
              "ml":{"core_rows":len(ml),"registered_cohort_sha256":request_digest(ml,ml_requests),
                    "readiness":ready},
              "portfolio_or_model_outcomes_accessed_in_preparation":False}
    return {"manifest":manifest,"audit":audit,"rows":rows,"calendar":calendar,"context":context,
            "ml":ml,"ml_arrays":{k:v[ml_index] for k,v in arrays.items() if k in policy["market"]+policy["context"]+policy["fundamentals"]},
            "ml_requests":ml_requests,"folds":folds,"momentum":momentum,"momentum_requests":momentum_requests}


def prices(store, records, request_rows):
    """Use only the caller-verified frozen requests. The existing SQL also filters all marks by lock."""
    result=[]
    for batch in batched(request_rows,640):
        demand=tuple(req for jobs in batch for req in jobs)
        valued=iter(evaluate(store,demand,registered_windows=demand))
        for jobs in batch:
            group=[next(valued) for _ in jobs]
            if any(r["status"]=="censored" for r in group):
                raise ValueError("Outcome request unexpectedly crossed an evidence gate")
            if not all(r["status"]=="observed" for r in group):
                result.append(None)
                continue
            asset=group[0]["asset"]
            if any(r["asset"]!=asset for r in group):
                raise ValueError("Asset outcome differs across benchmark legs")
            result.append({"asset":asset,**{b:r["benchmark"] for req,r in zip(jobs,group,strict=True)
                            for b,sid in BENCHMARKS.items() if sid==req.benchmark.security_id}})
    if len(result)!=len(records):
        raise ValueError("Outcome resolution changed registration rows")
    return result
