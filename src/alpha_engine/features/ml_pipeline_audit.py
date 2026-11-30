"""Independent source re-joins and read-only diagnostics of archived predictions."""
from collections import defaultdict
from datetime import date, timedelta
from itertools import combinations
from math import prod
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.features.classification import binary_scores
from alpha_engine.features.cross_sectional import exposures_at_anchor, key
from alpha_engine.features.downside_inputs import build_panel
from alpha_engine.features.linear_metrics import top_weights
from alpha_engine.features.phase6a_inputs import cited_universe, prices
from alpha_engine.features.phase6a_metrics import regime_for
from alpha_engine.features.research_benchmark import request_for
from alpha_engine.features.research_universe import LOCK, load
from alpha_engine.features.return_labels import path_reasons
from alpha_engine.features.source import MARKET_PROVIDER, RAW_BASIS
from alpha_engine.features.study_stats import day_groups, finite_correlation

BINARY_POLICY={"probability_threshold":.5,"probability_epsilon":1e-12,"calibration_bins":10}


def same(actual,expected):
    return (actual is None and expected is None) or (actual is not None and expected is not None
        and np.isclose(actual,expected,rtol=1e-12,atol=1e-12))


def prior_predictions(root):
    result={}
    for name in ("phase6a","phase7a","phase7b"):
        table=pq.read_table(root/name/"validation_predictions.parquet",use_threads=False).to_pylist()
        keys={(r["decision"],r["security_id"]):r for r in table}
        if len(keys)!=len(table) or any(r["maturity"]>=LOCK for r in table):
            raise ValueError("Archive has duplicate validation keys or a holdout read")
        result[name]=keys
    return result


def source_audit(settings,store,data,archives):
    rows,windows,calendar,selected=(data[k] for k in ("rows","windows","calendar","sample"))
    universe=cited_universe(settings)
    dates,opens,index=calendar
    checked=[]
    request_rows,requests=[],[]
    for i,stratum in sorted(selected.items()):
        r,w=rows[i],windows[i]
        day=r["decision_session"]
        d=index[day]
        interval=universe.identity(r["security_id"],dates[d-20],day)
        if interval is None or interval.cik!=r["cik"] or r["anchor_session"]!=dates[d-1]:
            raise ValueError("Source identity or predictor date differs")
        if not (index[w.entry]==d+1 and index[w.exit]==d+61 and index[w.maturity]==d+62 and w.maturity<LOCK
                and r["decision_at"]-opens[d-1]==timedelta(microseconds=1)):
            raise ValueError("Source audit found a decision or maturity offset")
        day_prices=store.query("""SELECT session,close,volume FROM daily_prices WHERE security_id=?
                 AND session IN (SELECT unnest(?::DATE[])) AND session<? AND provider=? AND adjustment=?
                 AND currency='USD' AND close>0 AND volume>0 AND payload_sha256 IS NOT NULL ORDER BY session""",
                 [r["security_id"],[dates[d-253],dates[d-22],*dates[d-20:d]],day,MARKET_PROVIDER,RAW_BASIS])
        if r["raw_252_21_price_momentum"] is not None:
            if len(day_prices)!=22:
                raise ValueError("A sampled source-backed momentum window skipped bars")
            expected=day_prices[1]["close"]/day_prices[0]["close"]-1
            liquidity=float(np.median([q["close"]*q["volume"] for q in day_prices[2:]]))
            if not same(expected,r["raw_252_21_price_momentum"]) or not same(liquidity,r["vendor_daily_median_dollar_volume_20"]):
                raise ValueError("Momentum or dollar-volume value differs from source bars")
        market=store.query("""SELECT source_hash,available_at,relative_return_iwm_20,realized_volatility_20,
                rolling_max_drawdown_20,vendor_relative_volume_20 FROM daily_market_features
                WHERE security_id=? AND session=? AND available_at<? AND mode='exploratory'
                ORDER BY feature_version DESC LIMIT 1""",[r["security_id"],r["anchor_session"],r["decision_at"]])
        if r["momentum_formation_supported"]:
            if (market[0]["source_hash"] if market else None)!=r["market_feature_provenance"]:
                raise ValueError("Market source hash or availability differs")
        if r["market_feature_provenance"]:
            for k in ("relative_return_iwm_20","realized_volatility_20","rolling_max_drawdown_20","vendor_relative_volume_20"):
                a=data["original_arrays"][k][i]
                if not same(float(a) if np.isfinite(a) else None,market[0][k]):
                    raise ValueError("Market predictor does not match the exact prior session")
        sec=store.query("""SELECT snapshot_id,available_at,period_end,revenue_yoy_growth,operating_margin,
                operating_margin_yoy_change,provenance FROM fundamental_feature_snapshots
                WHERE cik=? AND mode='exploratory' AND clock_basis='sec_acceptance_proxy'
                AND available_at<? AND period_end<? AND period_end>=?
                ORDER BY period_end DESC,available_at DESC,snapshot_id DESC LIMIT 1""",
                [r["cik"],r["decision_at"],day,day-timedelta(days=190)])
        if (sec[0]["snapshot_id"] if sec else None)!=r["snapshot_id"]:
            raise ValueError("Independent latest-known SEC snapshot differs")
        if sec and (sec[0]["available_at"]!=r["fundamental_availability_proxy_at"] or
                    sec[0]["period_end"]!=r["fundamental_period_end"] or
                    any(not same(r[name],sec[0][name]) for name in ("revenue_yoy_growth","operating_margin"))):
            raise ValueError("SEC source facts or availability period differs")
        req=request_for(universe,r,interval,w,"IWM",data["original_policy"])
        if path_reasons(req):
            raise ValueError("Compatible source audit sample has a censored path")
        def price_return(leg):
            bars=store.query("""SELECT session,open,payload_sha256 FROM daily_prices
                 WHERE security_id=? AND session IN (?,?) AND session<? AND provider=? AND adjustment=?
                 AND currency='USD' AND open>0 AND isfinite(open) AND volume>0 AND isfinite(volume)
                 AND payload_sha256 IS NOT NULL ORDER BY session""",
                 [leg.security_id,w.entry,w.exit,LOCK,MARKET_PROVIDER,RAW_BASIS])
            if [b["session"] for b in bars]!=[w.entry,w.exit]:
                raise ValueError("Missing or ambiguous source audit marks")
            wealth=(bars[1]["open"]/bars[0]["open"])*prod(a.new_shares_per_old_share for a in leg.adjustments)
            return wealth-1,wealth,[b["payload_sha256"] for b in bars]
        asset,wealth,stock_hashes=price_return(req.asset)
        iwm,_,iwm_hashes=price_return(req.benchmark)
        targets={"asset":asset,"iwm":iwm,"relative":asset-iwm,"outperformed":int(asset>iwm),"severe":int(wealth<=.90)}
        checked_in=[]
        for phase,(a,b,y) in {"phase6a":("stock_price_return","iwm_price_return","target_60_iwm_relative"),
                               "phase7a":("stock_price_return","iwm_price_return","class_label"),
                               "phase7b":("absolute_price","iwm_price","severe")}.items():
            saved=archives[phase].get(key(r))
            if not saved or saved[a] is None:
                continue
            outcome=targets[{"phase6a":"relative","phase7a":"outperformed","phase7b":"severe"}[phase]]
            if not (same(saved[a],asset) and same(saved[b],iwm) and same(saved[y],outcome)
                    and saved["cik"]==r["cik"] and saved["entry"]==w.entry and saved["exit"]==w.exit):
                raise ValueError(f"Source values disagree with {phase}")
            checked_in.append(phase)
        request_rows.append(r)
        requests.append((req,))
        checked.append({"decision":day,"security_id":r["security_id"],"cik":r["cik"],"stratum":stratum,"anchor":r["anchor_session"],
                        "latest_snapshot":r["snapshot_id"],"sec_proxy_at":r["fundamental_availability_proxy_at"],
                        "market_feature_hash":r["market_feature_provenance"],"prior_momentum_checked":r["raw_252_21_price_momentum"] is not None,
                        "stock_hashes":stock_hashes,"benchmark_hashes":iwm_hashes,"entry":w.entry,"exit":w.exit,
                        "maturity":w.maturity,"split_count":len(req.asset.adjustments),"targets":targets,"prior_matches":checked_in})
    resolved=prices(store,request_rows,requests)
    if any(not marks or not same(r["targets"]["asset"],marks["asset"]) or not same(r["targets"]["iwm"],marks["IWM"])
           for r,marks in zip(checked,resolved,strict=True)):
        raise ValueError("Production return resolver differs from independent source marks")
    return {"passed":True,"sample_size":len(checked),"sec_snapshots":sum(bool(q["latest_snapshot"]) for q in checked),
            "market_cache":sum(bool(q["market_feature_hash"]) for q in checked),
            "direct_momentum":sum(q["prior_momentum_checked"] for q in checked),
            "with_split":sum(q["split_count"]>0 for q in checked),
            "prior_matched":{phase:sum(phase in q["prior_matches"] for q in checked) for phase in archives},
            "cases":checked}


def group_indices(sorted_values):
    result=defaultdict(list)
    for i,k in enumerate(sorted_values):
        result[k].append(i)
    return {k:np.asarray(ix) for k,ix in result.items()}


def finite_summary(x):
    y=x[np.isfinite(x)]
    return {"n":len(y),"missing":len(x)-len(y),
            "quantiles_01_25_50_75_99":np.quantile(y,(.01,.25,.50,.75,.99)).tolist() if len(y) else None,
            "min_max":[float(y.min()),float(y.max())] if len(y) else None}


def distribution(arm_data, array_keys, fit_groups):
    results={}
    for f,train,val in fit_groups:
        report={}
        for name in array_keys:
            x,z=arm_data[name][train],arm_data[name][val]
            a,b=finite_summary(x),finite_summary(z)
            gx,gz=x[np.isfinite(x)],z[np.isfinite(z)]
            outlier=None
            if len(gx) and len(gz):
                lo,hi=np.quantile(gx,(.01,.99))
                outlier=float(np.mean((gz<lo)|(gz>hi)))
            report[name]={"train":a,"validation":b,"validation_outside_training_01_99":outlier}
        results[str(f)]=report
    return results


def redundancy(arrays, observed):
    result=[]
    for a,b in combinations(arrays,2):
        x,y=arrays[a],arrays[b]
        finite=observed & np.isfinite(x) & np.isfinite(y)
        if finite.sum()>=30:
            c=finite_correlation(x[finite],y[finite],rank=True)
            if c is not None:
                result.append({"a":a,"b":b,"paired":int(finite.sum()),"spearman":c})
    return sorted(result,key=lambda r:-abs(r["spearman"]))


def equal_date_vs_row(rows,mask):
    dates=group_indices([r["decision_session"] for r in rows])
    n=len(rows)
    valid={str(d):int(mask[ix].sum()) for d,ix in dates.items() if mask[ix].any()}
    weights=np.array(list(valid.values()))/max(mask.sum(),1)
    return {"training_rows":int(mask.sum()),"covered_dates":len(valid),
            "rows_by_date":valid,"largest_row_weight_date_share":float(weights.max()),
            "equal_date_weight_share":1/len(valid),"effective_row_weighted_dates":float(1/(weights@weights)),
            "largest_to_smallest_row_weight":float(weights.max()/weights.min()),"cohort_rows":n}


def coefficients(attempts):
    groups=defaultdict(list)
    for fold in attempts:
        mapping=fold.get("models",fold.get("arms",{}))
        for name,v in mapping.items():
            groups[name].append(v.get("coefficients",{}))
    result={}
    for name,values in groups.items():
        keys=sorted(set().union(*(v.keys() for v in values)))
        result[name]={k:{"by_fold":[v.get(k) for v in values],
                         "sign_flips":sum(a is not None and b is not None and a*b<0
                                          for a,b in zip([v.get(k) for v in values],[v.get(k) for v in values][1:]))} for k in keys}
    return result


def score_group(series, rank, value, probability, label, mask):
    x,z=series[mask],value[mask]
    result={"rows":int(mask.sum()),"rank_ic":finite_correlation(rank[mask],z,rank=True)}
    if label is None:
        result.update(mse=float(np.mean((x-z)**2)),mae=float(np.mean(np.abs(x-z))))
    else:
        result.update(binary_scores(label[mask],probability[mask],rank[mask],BINARY_POLICY))
        result["rank_ic_vs_primary_label"]=finite_correlation(rank[mask],label[mask],rank=True)
    return result


def archived_summary(archived, data, risk_data, phase, panel, attempts):
    registry={"phase6a":("stock_price_return","iwm_price_return","fold",None),
              "phase7a":("stock_price_return","iwm_price_return","fold","class_label"),
              "phase7b":("absolute_price","iwm_price",panel+"_fold","severe")}
    a,b,f,y=registry[phase]
    rows=[r for _,r in sorted(archived.items()) if r[f] is not None]
    if not rows:
        raise ValueError("Archived predictions unavailable")
    dates=np.array([r["decision"].toordinal() for r in rows])
    folded=np.array([r[f] for r in rows])
    absolute=np.array([r[a] for r in rows],float)
    ret=absolute-np.array([r[b] for r in rows],float)
    seen=np.isfinite(absolute)
    target=absolute if phase=="phase7b" else ret
    labels=np.array([r[y] if r[y] is not None else -1 for r in rows],int) if y else None
    if phase=="phase7b":
        assert np.array_equal(labels[seen],((1+absolute[seen])<=.90).astype(int))
    elif phase=="phase7a":
        assert np.array_equal(labels[seen],(ret[seen]>0).astype(int))
    ctx=data["context"]
    original_threshold={d["fold"]:d["train_session_volatility_median"] for d in attempts} if phase=="phase6a" else {}
    tags={}
    for day,ix in day_groups(dates,np.ones(len(rows),bool)):
        when=date.fromordinal(day)
        snapshot=ctx[when]
        label=regime_for(snapshot,original_threshold[folded[ix[0]]]) if phase=="phase6a" else (
              "spy_above_200" if snapshot["spy_distance_to_sma_200"]>=0 else "spy_below_200")
        period=("acute_covid" if date(2020,2,24)<=when<date(2020,5,1) else "covid_recovery" if
                date(2020,5,1)<=when<date(2021,1,1) else "inflation_tightening_2022" if when.year==2022 else "other_dates")
        tags[day]=(label,period)
    phase_names={"phase6a":[k.removeprefix("prediction_") for k in rows[0] if k.startswith("prediction_")],
                 "phase7a":[k.removeprefix("score_") for k in rows[0] if k.startswith("score_")],
                 "phase7b":[k.removeprefix(panel+"_").removesuffix("_rank") for k in rows[0]
                            if k.startswith(panel+"_") and k.endswith("_rank")]}
    indices={key(r):i for i,r in enumerate(data["rows"])}
    map_idx=np.array([indices[(r["decision"],r["security_id"])] for r in rows])
    original_arrays={k:v[map_idx] for k,v in data["original_arrays"].items()}
    features={k:v[map_idx] for k,v in data["exposure"].items()}
    if phase=="phase7b":
        risk_lookup={key(r):i for i,r in enumerate(risk_data["rows"])}
        risk_ix=np.array([risk_lookup[(r["decision"],r["security_id"])] for r in rows])
        risk_cols={k:v[risk_ix] for k,v in risk_data["arrays"].items()}
        original_arrays=risk_cols
        features.update({k:risk_cols[k] for k in ("volatility","downside_volatility","beta_iwm",
                                                   "log_dollar_liquidity","iwm_weakness")})
    diagnostics={}
    for arm in phase_names[phase]:
        pcol={"phase6a":f"prediction_{arm}","phase7a":f"probability_{arm}","phase7b":f"{panel}_{arm}_prob"}[phase]
        rcol={"phase6a":"momentum_raw_rank_score" if arm=="momentum" else pcol,
              "phase7a":f"score_{arm}","phase7b":f"{panel}_{arm}_rank"}[phase]
        values_p=np.array([r[pcol] for r in rows],float)
        ranks_p=np.array([r[rcol] for r in rows],float)
        months=[]
        for day,ix in day_groups(dates,np.ones(len(rows),bool)):
            active=seen[ix]
            m=ix[active]
            if not len(m):
                continue
            weight=(np.array([rows[z]["formation_weight_"+arm] for z in ix],float) if phase=="phase7a"
                    else top_weights(ranks_p[ix],.2))[active]
            if weight.sum()>0:
                weight=weight/weight.sum()
            month_mask=np.zeros(len(rows),bool)
            month_mask[m]=True
            summary=score_group(values_p,ranks_p,target,values_p,labels,month_mask)
            months.append({"date":str(date.fromordinal(day)),"fold":int(folded[ix[0]]),"regime":tags[day][0],"historical_period":tags[day][1],
                           **summary,"rank_ic_vs_iwm_relative":finite_correlation(ranks_p[m],ret[m],rank=True),
                           "top_abs":float(weight@absolute[m]) if weight.sum()>0 else None,
                           "top_iwm":float(weight@ret[m]) if weight.sum()>0 else None,
                           "top_class_rate":float(weight@labels[m]) if labels is not None and weight.sum()>0 else None})
        def pooled_for(mask):
            return score_group(values_p,ranks_p,target,values_p,labels,seen & mask)
        def summarize_months(ms):
            return {q:float(np.mean([m[q] for m in ms if m.get(q) is not None])) if any(m.get(q) is not None for m in ms) else None
                    for q in ("rank_ic","roc_auc","mse","brier","prevalence","top_abs","top_iwm","top_class_rate")}
        linked={}
        for n,x in features.items():
            available=seen & np.isfinite(x)
            peers=[finite_correlation(ranks_p[ix],x[ix],rank=True) for _,ix in day_groups(dates,available) if len(ix)>=20]
            linked[n]={"n":int(available.sum()),"pooled_spearman":finite_correlation(ranks_p[available],x[available],rank=True),
                       "mean_within_date_spearman":float(np.mean([p for p in peers if p is not None])) if any(p is not None for p in peers) else None}
        linked_missing={}
        for name,col in original_arrays.items():
            miss=~np.isfinite(col)
            if miss[seen].any() and not miss[seen].all():
                linked_missing[name]={"n_missing":int(miss[seen].sum()),
                    "pooled_spearman":finite_correlation(ranks_p[seen],miss[seen].astype(float),rank=True)}
        regimes={}
        for field,tag in (("regime",0),("historical_period",1)):
            regimes[field]={}
            for kind in sorted({v[tag] for v in tags.values()}):
                ms=[m for m in months if m[field]==kind]
                mask=np.array([tags[d][tag]==kind for d in dates])
                regimes[field][kind]={"dates":len(ms),"pooled":pooled_for(mask),"equal_month":summarize_months(ms)}
        diagnostics[arm]={"pooled":pooled_for(np.ones(len(rows),bool)),"equal_month":summarize_months(months),
            "monthly":months,"folds":{str(j):{"pooled":pooled_for(folded==j),"equal_month":summarize_months([m for m in months if m["fold"]==j])}
                                    for j in sorted(set(folded))},
            **regimes,"exposures":linked,"score_association_with_missing":linked_missing}
    return diagnostics


def volatility_decomposition(risk_data, archive):
    raw=risk_data["arrays"]["volatility"]
    available={key(r):r for r in risk_data["rows"]}
    labels=defaultdict(list)
    for r in archive.values():
        if r["severe"] is not None:
            labels[r["decision"]].append((r["broad_volatility_rank"],r["severe"]))
    output={}
    for year in sorted({d.year for d in labels}):
        days=[d for d in sorted(labels) if d.year==year]
        partition=[np.asarray(labels[d]) for d in days]
        by_date=np.stack([p.mean(axis=0) for p in partition])
        within=[float(np.mean((p[:,0]-p[:,0].mean())*(p[:,1]-p[:,1].mean()))) for p in partition]
        across=float(np.mean((by_date[:,0]-by_date[:,0].mean())*(by_date[:,1]-by_date[:,1].mean())))
        output[str(year)]={"dates":len(days),"equal_date_mean_within_covariance":float(np.mean(within)),
                           "between_date_covariance":across,"n_positive_within_dates":sum(x>0 for x in within)}
    return output


def diagnostics(settings,store,data,archives):
    root=settings.data_dir/"reports"
    risk_policy=load(Path("config/phase7b_downside_v1.json"))
    risk=build_panel(settings,store,risk_policy)
    risk_data={k:v for k,v in zip(("receipt","feature_audit","rows","windows","arrays","momentum","dates","folds","calendar",
                                "panels","request_indices","requests"),risk,strict=True)}
    # The parent receipt guards matrix membership and its column and action clocks.
    import json
    if json.loads(json.dumps(risk_data["receipt"],default=str))!=load(root/"phase7b/registration.json")["study"]:
        raise ValueError("Phase 7B predictor receipt changed")
    data["exposure"]["close_price_proxy"]=exposures_at_anchor(store,data["rows"])
    attempts={"phase6a":load(root/"phase6a/model_attempts.json"),"phase7a":load(root/"phase7a/model_attempts.json")}
    attempts.update({panel:r["attempts"] for panel,r in load(root/"phase7b/results.json")["prediction"].items()})
    perf={}
    specs=(("phase6a","",attempts["phase6a"]),("phase7a","",attempts["phase7a"]),
           ("phase7b","broad",attempts["broad"]),("phase7b","fundamental_matched",attempts["fundamental_matched"]))
    for phase,panel,model_attempts in specs:
        perf["_".join(x for x in (phase,panel) if x)]={"models":archived_summary(archives[phase],data,risk_data,phase,panel,model_attempts),
                                                       "coefficient_stability":coefficients(model_attempts),
                                                       "tree_gain_by_fold":[f.get("models",f.get("arms",{})).get("xgboost",{}).get(
                                                           "gain_by_variable",f.get("models",f.get("arms",{})).get("xgboost",{}).get(
                                                               "split_gain",f.get("models",{}).get("xgboost",{}).get("total_split_gain")))
                                                                             for f in model_attempts]}
    settings_and_mask={"phase6a":(data["rows"],data["folds"],data["original_arrays"],data["ml_indices"],np.ones(len(data["rows"]),bool))}
    settings_and_mask.update({"phase7b_"+name:(risk_data["rows"],risk_data["folds"],risk_data["arrays"],risk_data["request_indices"],
                                                    risk_data["panels"][name]) for name in ("broad","fundamental_matched")})
    distributions, weights, issuer_report={},{},{}
    for name,(rows,folds,arrays,indices,panel) in settings_and_mask.items():
        marked=np.zeros(len(rows),bool)
        marked[indices]=True
        marked&=panel
        specs=[(j,f["train"] & marked,f["validation"] & marked) for j,f in enumerate(folds,1)]
        valid=np.logical_or.reduce([f[2] for f in specs])
        dates=group_indices([str(r["decision_session"]) for r in rows])
        issuers=group_indices([r["cik"] for r in rows])
        def missing_for(groups):
            return {k:{"n":int(marked[ix].sum()),"finite":{name:int((marked[ix] & np.isfinite(col[ix])).sum()) for name,col in arrays.items()}}
                    for k,ix in groups.items() if marked[ix].any()}
        distributions[name]={"fold_feature_shift":distribution(arrays,arrays,specs),
                             "coverage_by_date":missing_for(dates),
                             "rank_redundancy_on_validation":redundancy(arrays,valid)}
        issuer_report[name]=missing_for(issuers)
        weights[name]={"effective_training_objective":"equal observation" if name=="phase6a" else "equal monthly date",
                       "folds":{str(j):equal_date_vs_row(rows,t) for j,t,_ in specs}}
    weights["phase7a"]={"effective_training_objective":"equal monthly date, same marked keys as Phase 6A","folds":weights["phase6a"]["folds"]}
    return {"archived_performance":perf,"distribution":distributions,"issuer_missingness":issuer_report,"weights":weights,
            "volatility_pooled_within_decomposition_on_oos":volatility_decomposition(risk_data,archives["phase7b"]),
            "historical_fits_run":0,"weighting_retrained":False}
