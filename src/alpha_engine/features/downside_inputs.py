"""Register outcome-blind, source-screened trailing risk panels."""
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from itertools import batched
import json

import numpy as np
import pyarrow as pa

from alpha_engine.features.pead_evidence import digest
from alpha_engine.features.phase6a_inputs import cited_universe, folds_for, policy_for, prepare, readiness, request_digest, support
from alpha_engine.features.research_benchmark import request_for
from alpha_engine.features.research_universe import (BENCHMARKS, LOCK, action_terms, covering_action_window, load)
from alpha_engine.features.return_labels import path_reasons, plan_window
from alpha_engine.features.source import MARKET_PROVIDER, RAW_BASIS
from alpha_engine.features.study_stats import day_groups

MARKET = ("volatility", "downside_volatility", "drawdown", "negative_frequency", "iwm_weakness", "beta_iwm",
          "log_dollar_liquidity", "relative_volume")


def trailing_risk(close, volume, benchmark):
    """Calculate the fixed short risk definitions on already screened adjacent windows."""
    stock = np.diff(np.log(close), axis=-1)
    peer = np.diff(np.log(benchmark), axis=-1)
    centered_peer = peer - peer.mean(axis=-1, keepdims=True)
    beta = (stock * centered_peer).sum(axis=-1) / np.square(centered_peer).sum(axis=-1)
    dd = np.max(1 - close / np.maximum.accumulate(close, axis=-1), axis=-1)
    return np.column_stack((stock.std(axis=-1, ddof=1) * np.sqrt(252),
                            np.sqrt(np.mean(np.minimum(stock, 0)**2, axis=-1) * 252), dd,
                            (stock < 0).mean(axis=-1), benchmark[:,-1]/benchmark[:,0] - close[:,-1]/close[:,0],
                            beta, np.log(np.median(close[:,1:] * volume[:,1:], axis=-1)),
                            volume[:,-1] / volume[:,:-1].mean(axis=-1)))


def price_vectors(store, identifiers, calendar, first, last):
    positions = calendar[2]
    by_id = {sid: i for i, sid in enumerate(identifiers)}
    shape = len(identifiers), positions[last] - positions[first] + 1
    close, volume = np.full(shape, np.nan), np.full(shape, np.nan)
    sql = """SELECT security_id,session,close,volume,payload_sha256 FROM daily_prices
             WHERE security_id IN (SELECT unnest(?::VARCHAR[])) AND session BETWEEN ? AND ? AND session<?
             AND provider=? AND adjustment=? AND currency='USD' AND close>0 AND volume>0
             AND isfinite(close) AND isfinite(volume) AND payload_sha256 IS NOT NULL
             ORDER BY security_id,session"""
    table = store.db.execute(sql, [list(identifiers), first, last, LOCK, MARKET_PROVIDER, RAW_BASIS]).fetch_arrow_table()
    hashes = sha256()
    for sid, session, cp, vl, source in zip(*(col.to_pylist() for col in table.columns), strict=True):
        if session not in positions:
            continue
        i, j = by_id[sid], positions[session] - positions[first]
        close[i,j], volume[i,j] = cp, vl
        hashes.update(f"{sid}|{session}|{cp!r}|{vl!r}|{source}\n".encode())
    return close, volume, by_id, hashes.hexdigest()


def finance_inputs(store, rows):
    keys = [{"i":i,"snapshot_id":r["snapshot_id"],"cik":r["cik"],"cutoff":r["decision_at"],
             "clock":r["fundamental_availability_proxy_at"]} for i,r in enumerate(rows) if r["snapshot_id"]]
    names = ("operating_margin", "debt_to_equity", "cash_share_cash_plus_debt", "free_cash_flow_margin")
    result = {name:np.full(len(rows), np.nan) for name in names}
    store.db.register("risk_snapshot_keys", pa.Table.from_pylist(keys))
    try:
        output = store.query("""SELECT k.i,operating_margin,debt_to_equity,cash,debt,free_cash_flow_margin
              FROM risk_snapshot_keys k JOIN fundamental_feature_snapshots f
                ON f.snapshot_id=k.snapshot_id AND f.cik=k.cik AND f.available_at=k.clock
              WHERE f.mode='exploratory' AND f.clock_basis='sec_acceptance_proxy' AND k.clock<k.cutoff
                    AND f.period_end<CAST(k.cutoff AS DATE) ORDER BY k.i""")
    finally:
        store.db.unregister("risk_snapshot_keys")
    if len(output)!=len(keys) or len({x["i"] for x in output})!=len(keys):
        raise ValueError("A frozen SEC snapshot could not be reconstructed")
    for x in output:
        cash, debt = x["cash"], x["debt"]
        liquidity = (cash/(cash+debt) if cash is not None and debt is not None and np.isfinite(cash) and np.isfinite(debt)
                     and min(cash,debt)>=0 and cash+debt>0 else None)
        for name in names:
            value = liquidity if name=="cash_share_cash_plus_debt" else x[name]
            if value is not None and np.isfinite(value):
                result[name][x["i"]] = value
    return result


def selection_readiness(rows, windows, dates, folds, policy, formation, observed):
    """Selections reuse broad fitted scores, so only evaluation support is needed here."""
    status = readiness(rows, windows, folds, policy, formation & observed)
    for fold, report in zip(folds, status["folds"], strict=True):
        valid = formation & fold["validation"]
        counts = Counter(dates[valid & observed])
        formed_dates = set(dates[valid])
        smallest = min((counts[d] for d in formed_dates), default=0)
        report["smallest_marked_validation_month"] = smallest
        report["passed"] = (smallest >= policy["minimum_names_per_month"] and
                            all(report["validation"][k] >= v for k,v in policy["minimum_validation"].items()))
        for key in ("train", "last_train_maturity", "purged", "train_maturity_before"):
            report.pop(key)
    status["passed"] = (all(f["passed"] for f in status["folds"]) and
                        status["oos"]["months"] >= policy["minimum_oos_months"] and
                        status["disjoint_holds"] >= policy["minimum_oos_disjoint_holds"])
    return status


def build_panel(settings, store, policy):
    if not store.read_only or policy["lock"] != str(LOCK) or policy["horizon"] != 60 or policy["cutoff_wealth"] != .90 \
       or policy["trailing_returns"]!=20 or policy["warmup_prices"]!=21:
        raise ValueError("The downside experiment escaped the registered clock or scope")
    parent = prepare(settings, store, policy_for(settings))
    parent_path = settings.data_dir/"reports/phase6a/registration.json"
    if json.loads(json.dumps(parent["manifest"],default=str)) != load(parent_path):
        raise ValueError("Phase 6A source receipt changed")
    calendar = parent["calendar"]
    days, _, pos = calendar
    candidates = defaultdict(list)
    reasons = Counter()
    windows_by_date = {r["decision_session"]: plan_window(calendar,r["decision_session"],60) for r in parent["rows"]}
    for r in parent["rows"]:
        if windows_by_date[r["decision_session"]].mature:
            candidates[r["security_id"]].append(r)
        else:
            reasons["planned_maturity_at_or_after_lock"] += 1
    bar_first = min(days[pos[r["decision_session"]]-21] for rs in candidates.values() for r in rs)
    bar_last = max(r["anchor_session"] for rs in candidates.values() for r in rs)
    if store.db.execute("SELECT count(*) FROM market_revisions WHERE provider=? AND session BETWEEN ? AND ? AND session<?",
                        [MARKET_PROVIDER,bar_first,bar_last,LOCK]).fetchone()[0]:
        raise ValueError("Trailing study requires explicit as-of resolution of changed market vintages")
    iwm_id = BENCHMARKS["IWM"]
    peer, peer_volume, _, peer_hash = price_vectors(store,[iwm_id],calendar,bar_first,bar_last)
    universe = cited_universe(settings)
    benchmark_actions = {}
    for day, window in windows_by_date.items():
        if not window.mature:
            continue
        i = pos[day]
        scope = covering_action_window(universe.actions.get("IWM",()),days[i-21],days[i-1])
        _, flags = action_terms(scope,(),days[i-21],days[i-1],formation=True)
        benchmark_actions[day] = not flags
    included, sources = [], {iwm_id:peer_hash}
    for group in batched(sorted(candidates),64):
        close, volume, by_id, source_hash = price_vectors(store,group,calendar,bar_first,bar_last)
        sources[group[0]] = source_hash
        screened, selected, offsets = [], [], []
        for sid in group:
            for r in candidates[sid]:
                day = r["decision_session"]
                right = pos[day] - pos[bar_first]
                start, anchor = days[pos[day]-21],r["anchor_session"]
                span = universe.identity(sid,start,day)
                if span is None:
                    reasons["21_close_identity_bookends"] += 1
                    continue
                scope = covering_action_window(universe.actions.get(span.symbol,()),start,anchor)
                _, flags = action_terms(scope,universe.official.get(span.cik,()),start,anchor,formation=True)
                if flags or not benchmark_actions[day]:
                    reasons["trailing_asset_or_benchmark_action"] += 1
                    continue
                screened.append((r,span))
                selected.append(by_id[sid])
                offsets.append(right)
        if not screened:
            continue
        grid_ix = np.array(offsets)[:,None] + np.arange(-21,0)
        p, v, b = close[np.array(selected)[:,None],grid_ix], volume[np.array(selected)[:,None],grid_ix], peer[0,grid_ix]
        usable = np.isfinite(p).all(axis=1) & np.isfinite(v).all(axis=1) & np.isfinite(b).all(axis=1) & np.isfinite(peer_volume[0,grid_ix]).all(axis=1)
        reasons["incomplete_21_closes_or_volume"] += int((~usable).sum())
        with np.errstate(invalid="ignore"):
            jump = (np.abs(np.diff(np.log(p),axis=1)) >= np.log(1.5) - 1e-12).any(axis=1)
            peer_jump = (np.abs(np.diff(np.log(b),axis=1)) >= np.log(1.5) - 1e-12).any(axis=1)
        reasons["suspicious_trailing_raw_jump"] += int((usable & (jump | peer_jump)).sum())
        good = usable & ~(jump | peer_jump)
        risks = trailing_risk(p[good],v[good],b[good])
        for k, vector in zip(np.flatnonzero(good),risks,strict=True):
            base, span = screened[k]
            context = parent["context"][base["decision_session"]]
            if (not context["context_available_at"]<base["decision_at"] or not np.isfinite(vector).all()
                or any(context[name] is None or not np.isfinite(context[name])
                       for name in ("iwm_realized_volatility_20","spy_distance_to_sma_200"))):
                reasons["context_or_variance_incomplete"] += 1
                continue
            row = {**base, **dict(zip(MARKET,map(float,vector),strict=True)),
                   "iwm_volatility":context["iwm_realized_volatility_20"],"spy_trend":context["spy_distance_to_sma_200"]}
            included.append((row,span))
    included.sort(key=lambda x:(x[0]["decision_session"],x[0]["security_id"]))
    rows, windows, indices, requests = [], [], [], []
    for row, span in included:
        window = windows_by_date[row["decision_session"]]
        if row["path_60"]:
            req = request_for(universe,row,span,window,"IWM",{"cost_bps":policy["costs"]})
            if path_reasons(req):
                raise ValueError("Recovered path differs from the frozen request semantics")
            indices.append(len(rows))
            requests.append((req,))
        rows.append(row)
        windows.append(window)
    structural = np.zeros(len(rows),bool)
    structural[indices] = True
    finance = finance_inputs(store,rows)
    fundamental_rows = np.isfinite(finance["operating_margin"]) & np.logical_or.reduce(
        [np.isfinite(finance[k]) for k in policy["fundamentals"] if k!="operating_margin"])
    momenta = np.array([r["raw_252_21_price_momentum"] if r["momentum_formation_supported"] else np.nan for r in rows],float)
    selection = np.isfinite(momenta)
    arrays = {k:np.array([r[k] for r in rows],float) for k in policy["market_features"]} | finance
    dates = np.array([pos[r["decision_session"]] for r in rows])
    folds=folds_for(rows,windows,calendar,policy)
    val = np.logical_or.reduce([f["validation"] for f in folds])
    matched = fundamental_rows.copy()
    thin_matched_dates = {}
    for d, idx in day_groups(dates, val):
        supported = int((structural[idx] & matched[idx]).sum())
        if supported < policy["minimum_names_per_month"]:
            thin_matched_dates[str(days[d])] = supported
            matched[idx] = False
    panels={"broad":np.ones(len(rows),bool),"fundamental_matched":matched,"selection":selection}
    gates={name:readiness(rows,windows,folds,policy,panels[name] & structural) for name in ("broad","fundamental_matched")}
    gates["selection"] = selection_readiness(rows,windows,dates,folds,policy,selection,structural)
    digest_rows=sha256()
    for i,r in enumerate(rows):
        vals = [float(a[i]) if np.isfinite(a[i]) else None for a in arrays.values()]
        fields = [r["decision_session"], r["security_id"], r["cik"],r["decision_at"],r["snapshot_id"],asdict(windows[i]),vals,
                  float(momenta[i]) if selection[i] else None,bool(matched[i]),
                  [[bool(f[k][i]) for k in ("train","validation")] for f in folds]]
        digest_rows.update((json.dumps(fields,default=str,separators=(",",":"))+"\n").encode())
    manifest={"source_phase6a_receipt_sha256":digest(parent_path),"source_price_input_shards_sha256":sources,
              "formation_sha256":digest_rows.hexdigest(),"request_sha256":request_digest([rows[i] for i in indices],requests),
              "source_rows":len(parent["rows"]),"source_compatible_paths":sum(bool(r["path_60"]) for r in parent["rows"]),
              "source_excluded_preformation":dict(reasons),"readiness":gates,
              "matched_dates_below_structural_floor":thin_matched_dates,
              "fundamentals_before_date_floor":{"formation":support(rows,fundamental_rows),
                                               "compatible":support(rows,fundamental_rows & structural)},
              "panels":{name:{"formation":support(rows,mask),"compatible":support(rows,mask & structural),
                              "oos_formation":support(rows,mask & val),"oos_compatible":support(rows,mask & val & structural)}
                        for name,mask in panels.items()},"numerical_outcomes_accessed":False}
    audit={"available_by_feature":{k:{p:int((np.isfinite(a)&mask&structural).sum()) for p,mask in panels.items()}
                                   for k,a in arrays.items()},"formation_window_monthly_breadth":{
          str(days[d]):{k:{"formation":int(v[ix].sum()),"compatible":int((v[ix]&structural[ix]).sum())} for k,v in panels.items()}
          for d,ix in day_groups(dates, np.ones(len(rows),bool))},"prior_audit_count":parent["audit"]["catalogue_count"]}
    return manifest,audit,rows,windows,arrays,momenta,dates,folds,calendar,panels,indices,requests
