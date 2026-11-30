"""Outcome-blind cross sections for Phase 7C and its matched Ridge comparisons."""
from collections import defaultdict
from hashlib import sha256
from math import fsum
import json

import numpy as np
import pyarrow as pa

from alpha_engine.features.downside_evaluation import label_loss
from alpha_engine.features.linear_metrics import scores, top_weights
from alpha_engine.features.phase6a_evaluation import fit_model
from alpha_engine.features.phase6a_inputs import (
    cited_universe, feature_audit, folds_for, policy_for, prepare, prices, readiness, support,
)
from alpha_engine.features.phase6a_metrics import block_summary, masks_and_boot, mean_effect, regime_for, weighted_effect
from alpha_engine.features.regimes import ranks
from alpha_engine.features.research_benchmark import request_for
from alpha_engine.features.research_universe import LOCK, load
from alpha_engine.features.return_labels import path_reasons, plan_window
from alpha_engine.features.source import MARKET_PROVIDER, RAW_BASIS
from alpha_engine.features.study_stats import Effect, day_groups, ic_effect

EXPOSURES = ("beta_iwm_20", "realized_volatility_20", "downside_volatility_20",
             "log_vendor_dollar_volume_20", "raw_252_21_price_momentum", "close_price_proxy", "book_assets")
ARMS = ("ridge_original", "ridge_ranked", "ridge_centered", "composite", "momentum", "equal_weight")


def key(row):
    return row["decision_session"], row["security_id"]


def contextual_ranks(values, sessions, eligible):
    """Midranks on finite formation values by date; missing stays missing for the original imputer."""
    if len(values) != len(sessions) or len(values) != len(eligible) or np.any(np.diff(sessions) < 0):
        raise ValueError("Rank input must use sorted chronological formation keys")
    ranks_out = np.full(len(values), np.nan)
    for _, ix in day_groups(sessions, eligible & np.isfinite(values)):
        ranks_out[ix] = (ranks(values[ix]) + .5) / len(ix) - .5
    return ranks_out


def center_targets(target, dates, marked):
    """Within-date mean of the registered, compatible marked training outcomes only."""
    centered = np.full(len(target), np.nan)
    if np.any(marked & ~np.isfinite(target)):
        raise ValueError("Unavailable marks cannot enter the return reference")
    for _, ix in day_groups(dates, marked):
        centered[ix] = target[ix] - target[ix].mean()
    return centered


def audit_accounting_candidates(store, rows):
    """Count same-accession, same-fiscal-period USD candidates on exact recorded snapshots."""
    keys = [{"i":i,"cik":r["cik"],"snapshot":r["snapshot_id"],"clock":r["decision_at"]} for i,r in enumerate(rows)
            if r["snapshot_id"]]
    store.db.register("phase7c_accounting_keys", pa.Table.from_pylist(keys))
    try:
        result = store.db.execute("""
            WITH snapshots AS (
                SELECT k.i,k.cik,k.clock,f.period_end,
                       json_extract_string(f.provenance,'$.operating_margin[0]') AS oper_id,
                       json_extract_string(f.provenance,'$.revenue_yoy_growth[0]') AS revenue_id
                FROM phase7c_accounting_keys k JOIN fundamental_feature_snapshots f
                  ON f.cik=k.cik AND f.snapshot_id=k.snapshot AND f.available_at<k.clock
                WHERE f.mode='exploratory' AND f.clock_basis='sec_acceptance_proxy'
            )
            SELECT s.i, o.value/a.value AS op_assets, r.value/b.value AS revenue_assets,
                   coalesce(a.value,b.value) AS book_assets
            FROM snapshots s
            LEFT JOIN sec_normalized_v1 o ON o.version_id=s.oper_id AND o.cik=s.cik
              AND o.metric='operating_income' AND o.period_kind='quarter' AND o.unit='USD'
              AND o.period_end=s.period_end AND o.acceptance_proxy_at<s.clock
            LEFT JOIN sec_normalized_v1 r ON r.version_id=s.revenue_id AND r.cik=s.cik
              AND r.metric='revenue' AND r.period_kind='quarter' AND r.unit='USD'
              AND r.period_end=s.period_end AND r.acceptance_proxy_at<s.clock
            LEFT JOIN LATERAL (
                SELECT value FROM sec_normalized_v1 a WHERE a.cik=s.cik AND a.period_end=s.period_end
                  AND a.accession=o.accession AND a.unit='USD' AND a.metric='assets'
                  AND a.period_kind='quarter' AND a.acceptance_proxy_at<s.clock AND a.value>0
                ORDER BY a.acceptance_proxy_at DESC,a.version_id DESC LIMIT 1
            ) a ON true
            LEFT JOIN LATERAL (
                SELECT value FROM sec_normalized_v1 b WHERE b.cik=s.cik AND b.period_end=s.period_end
                  AND b.accession=r.accession AND b.unit='USD' AND b.metric='assets'
                  AND b.period_kind='quarter' AND b.acceptance_proxy_at<s.clock AND b.value>0
                ORDER BY b.acceptance_proxy_at DESC,b.version_id DESC LIMIT 1
            ) b ON true ORDER BY s.i
        """).fetch_arrow_table()
    finally:
        store.db.unregister("phase7c_accounting_keys")
    measures = {k:np.full(len(rows),np.nan) for k in ("op_assets","revenue_assets","book_assets")}
    ids = result["i"].to_numpy()
    if len(ids)!=len(keys) or len(set(ids))!=len(ids):
        raise ValueError("Accounting coverage lost the exact snapshot key")
    for n, col in measures.items():
        col[ids] = np.asarray(result[n],dtype=float)
    return measures


def sampled_keys(rows, dates, compatible, formed, validation, policy):
    use = {}
    for _, ix in day_groups(dates, compatible & validation):
        def hashed(i):
            r = rows[i]
            return sha256(f'{policy["audit_seed"]}:{r["security_id"]}:{r["decision_session"]}'.encode()).digest()
        core = sorted((int(i) for i in ix if formed[i]),key=hashed)[:policy["audit_core_per_date"]]
        broad = sorted((int(i) for i in ix if not formed[i]),key=hashed)[:policy["audit_broad_per_date"]]
        use.update((i,"original_core") for i in core)
        use.update((i,"compatible_noncore") for i in broad)
    if len(use) < policy["audit_minimum"]:
        raise ValueError("Insufficient prespecified source audit keys")
    return use


def prepare_study(settings, store, policy):
    original = policy_for(settings)
    if not store.read_only or policy["lock"] != str(LOCK) or policy["horizon"]!=original["ml_horizon"]:
        raise ValueError("Study requires the original horizon and a read-only development store")
    parent = prepare(settings,store,original)
    if json.loads(json.dumps(parent["manifest"],default=str))!=load(settings.data_dir/"reports/phase6a/registration.json"):
        raise ValueError("Original Ridge cohort receipt differs")
    rows,calendar,context = (parent[k] for k in ("rows","calendar","context"))
    days,_,index = calendar
    dates = np.array([index[r["decision_session"]] for r in rows])
    windows = [plan_window(calendar,r["decision_session"],policy["horizon"]) for r in rows]
    mature = np.array([w.mature for w in windows])
    arrays,old_core,audit = feature_audit(store,rows,context,original)
    names = original["market"]+original["context"]+original["fundamentals"]
    original_arrays={k:arrays[k] for k in names}
    ranked={k:(arrays[k] if k in original["context"] else contextual_ranks(arrays[k],dates,mature)) for k in names}
    formed=mature & np.logical_and.reduce([np.isfinite(arrays[k]) for k in original["ml_core"]])
    ml_ix=np.flatnonzero(old_core)
    if not np.array_equal(formed & np.array([r["path_60"] for r in rows]), old_core):
        raise ValueError("The ex-ante core does not reconstruct the original labeled cohort")
    if [key(rows[i]) for i in ml_ix]!=[key(r) for r in parent["ml"]]:
        raise ValueError("Mismatch to original row order")
    mature_ix=np.flatnonzero(mature)
    folds=folds_for([rows[i] for i in mature_ix],[windows[i] for i in mature_ix],calendar,original)
    for fold in folds:
        for name in ("train","validation"):
            mask=np.zeros(len(rows),bool)
            mask[mature_ix]=fold[name]
            fold[name]=mask
    for full,original_fold in zip(folds,parent["folds"],strict=True):
        if any(not np.array_equal(full[k][ml_ix],original_fold[k]) for k in ("train","validation")):
            raise ValueError("The original fold membership changed")
    validation=np.logical_or.reduce([f["validation"] for f in folds])
    audited=sampled_keys(rows,dates,mature & np.array([r["path_60"] for r in rows]),formed,validation,policy)
    composite=sum(weight*np.nan_to_num(ranked[name],nan=0.) for name,weight in policy["composite"].items())
    ratios=audit_accounting_candidates(store,rows)
    candidates={**ratios,**{k:arrays[k] for k in (*policy["composite"],"distance_trailing_high_252")}}
    exposure={name:arrays[name] for name in EXPOSURES if name not in {"close_price_proxy","book_assets"}}
    exposure["book_assets"]=ratios["book_assets"]
    digest = sha256()
    for i,r in enumerate(rows):
        if mature[i]:
            fields=[key(r),r["cik"],r["decision_at"],r["snapshot_id"],r["market_feature_provenance"],bool(formed[i]),
                    *[float(col[i]) if np.isfinite(col[i]) else None
                      for col in (*original_arrays.values(),*ranked.values(),composite,*candidates.values())]]
            digest.update((json.dumps(fields,default=str,separators=(",",":"))+"\n").encode())
    cohort={str(days[d]):{"formation":len(ix),"model_formation":int(formed[ix].sum()),
                         "original_requests":int(old_core[ix].sum()),
                         "observed_rank_values":{k:int(np.isfinite(ranked[k][ix]).sum()) for k in names}}
            for d,ix in day_groups(dates,mature)}
    manifest={"version":policy["version"],"source_manifest":parent["manifest"],
              "source_rows":len(rows),"rank_formation":support(rows,mature),"core_formation":support(rows,formed),
              "oos_formation":support(rows,formed & validation),"record_sha256":digest.hexdigest(),
              "rank_breadth_by_date":cohort,"numerical_outcomes_accessed":False,
              "audit_sample":[{"decision":rows[i]["decision_session"],"security_id":rows[i]["security_id"],"stratum":k}
                              for i,k in sorted(audited.items())],
              "candidate_coverage":{k:{"all_predecision":int((mature & np.isfinite(a)).sum()),
                                      "core_formation":int((formed & np.isfinite(a)).sum()),
                                      "oos_formation":int((formed & validation & np.isfinite(a)).sum()),
                                      "original_paths":int((old_core & np.isfinite(a)).sum())}
                                    for k,a in candidates.items()}}
    return {"manifest":manifest,"rows":rows,"calendar":calendar,"context":context,"dates":dates,"windows":windows,"audit":audit,
            "sample":audited,"original_policy":original,"formed":formed,"ml_indices":ml_ix,"ml_requests":parent["ml_requests"],
            "folds":folds,"original_arrays":original_arrays,"ranked":ranked,"composite":composite,"exposure":exposure}


def matched_effect(a,b):
    joint=np.isfinite(a.daily) & np.isfinite(b.daily)
    first,second=joint[a.session],joint[b.session]
    if not np.array_equal(a.session[first],b.session[second]) or not np.array_equal(a.issuer[first],b.issuer[second]):
        raise ValueError("Rank inference changed paired support")
    return Effect(np.where(joint,a.daily-b.daily,np.nan),a.session[first],a.issuer[first],
                  a.contribution[first]-b.contribution[second],np.where(joint,a.event_count,0))


def exposures_at_anchor(store, rows):
    """Vendor close is a price proxy; no historical capitalization is imputed."""
    matrix=pa.Table.from_pylist([{"i":i,"sid":r["security_id"],"d":r["anchor_session"]} for i,r in enumerate(rows)])
    store.db.register("phase7c_exposure_keys",matrix)
    try:
        table=store.query("""SELECT k.i, p.close FROM phase7c_exposure_keys k LEFT JOIN daily_prices p
          ON p.security_id=k.sid AND p.session=k.d AND p.session<DATE '2023-01-01'
          AND p.provider=? AND p.adjustment=? AND p.currency='USD' AND p.close>0
          AND isfinite(p.close) AND p.volume>0 AND p.payload_sha256 IS NOT NULL ORDER BY k.i""",[MARKET_PROVIDER, RAW_BASIS])
    finally:
        store.db.unregister("phase7c_exposure_keys")
    if [r["i"] for r in table] != list(range(len(rows))):
        raise ValueError("Anchor exposure join changed row support")
    return np.array([r["close"] for r in table],float)


def fit_cross_section(data, values, policy, original_records):
    rows,dates = data["rows"],data["dates"]
    observed=np.isfinite(values["asset"]) & np.isfinite(values["iwm"])
    target=values["asset"]-values["iwm"]
    centered=center_targets(target,dates,observed)
    predictions={k:np.full(len(rows),np.nan) for k in ARMS}
    prior=np.full(len(rows),np.nan)
    folds=np.zeros(len(rows),dtype=int)
    fits,regimes=[],{}
    original=data["original_policy"]
    ready=readiness(rows,data["windows"],data["folds"],original,observed)
    if not ready["passed"]:
        raise ValueError("Observed price support failed the original gate")
    for j,split in enumerate(data["folds"],1):
        train=split["train"] & observed
        valid=split["validation"] & data["formed"]
        if not all(w.maturity<split["train_maturity_before"] for w,b in zip(data["windows"],train,strict=True) if b):
            raise ValueError("Immature training target")
        fits.append({})
        folds[valid]=j
        prior[valid]=target[train].mean()
        train_dates={r["decision_session"] for r,b in zip(rows,train,strict=True) if b}
        threshold=float(np.median([data["context"][d]["iwm_realized_volatility_20"] for d in sorted(train_dates)]))
        for d,_ in day_groups(dates,valid):
            regimes[d]=regime_for(data["context"][data["calendar"][0][d]],threshold)
        for name,arrays,y in (("ridge_original",data["original_arrays"],target),
                              ("ridge_ranked",data["ranked"],target),
                              ("ridge_centered",data["ranked"],center_targets(target,dates,train))):
            p,detail=fit_model("ridge_combined",arrays,y,train,valid,original)
            if not np.isfinite(p).all():
                raise ValueError("A registered arm emitted nonfinite values")
            predictions[name][valid]=p
            fits[-1][name]=detail
        predictions["composite"][valid]=data["composite"][valid]
        predictions["momentum"][valid]=data["original_arrays"]["raw_252_21_price_momentum"][valid]
        predictions["equal_weight"][valid]=0.
    use=np.flatnonzero((folds>0) & observed)
    old={(r["decision"],r["security_id"]):r for r in original_records}
    if len(old)!=len(original_records) or len(use)!=len(old) or {key(rows[i]) for i in use}!=old.keys():
        raise ValueError("Original Ridge validation keys changed")
    previous=np.array([old[key(rows[i])]["prediction_ridge_combined"] for i in use])
    eps=float(np.max(np.abs(previous-predictions["ridge_original"][use])))
    for i,old_i in ((i,old[key(rows[i])]) for i in use):
        if (old_i["target_60_iwm_relative"]!=target[i] or old_i["stock_price_return"]!=values["asset"][i]
            or old_i["iwm_price_return"]!=values["iwm"][i] or old_i["fold"]!=folds[i]):
            raise ValueError("Original target, return leg or fold differs")
    if eps>1e-12:
        raise ValueError("Arm A forecasts fail independent artifact agreement")
    return predictions,folds,prior,centered,regimes,fits,ready,eps


def weighted_exposure(w, x):
    supported=(w>0)&np.isfinite(x)
    weight=float(w[supported].sum())
    return {"value":float(w[supported]@x[supported]/weight) if weight>0 else None,"weight":weight}


def economic_results(data, values, predictions, folds, prior, centered, regimes, policy):
    rows,calendar,dates=(data[k] for k in ("rows","calendar","dates"))
    original=data["original_policy"]
    asset=values["asset"]
    ret=asset-values["iwm"]
    severe=label_loss(asset)
    use=np.flatnonzero((folds>0)&np.isfinite(ret))
    sessions,issuers,size,boot=masks_and_boot([rows[i] for i in use],calendar,original)
    formation=dict(day_groups(dates,folds>0))
    retained={name:np.zeros(len(use)) for name in ARMS}
    formation_w={name:np.zeros(len(rows)) for name in ARMS}
    monthly={name:[] for name in ARMS}
    turnover={name:[] for name in ARMS}
    prior_targets={}
    for d,ix in day_groups(sessions,np.ones(len(use),bool)):
        group=formation[d]
        marked=np.isfinite(ret[group])
        if len(ix)<original["minimum_names_per_rank_date"] or not np.array_equal(group[marked],use[ix]):
            raise ValueError("Insufficient matched monthly marked support")
        i=use[ix[0]]
        for name in ARMS:
            w=top_weights(predictions[name][group],policy["rank_fraction"])
            kept=w[marked]
            mass=float(kept.sum())
            if mass<=0:
                raise ValueError(f"All top-quintile marks missing for {name} on {calendar[0][d]}")
            w_mark=kept/mass
            retained[name][ix]=w_mark
            formation_w[name][group]=w
            target_weights={rows[z]["security_id"]:float(v) for z,v in zip(group,w,strict=True) if v>0}
            if name in prior_targets:
                last=prior_targets[name]
                turnover[name].append(.5*fsum(abs(last.get(k,0)-target_weights.get(k,0)) for k in sorted(last.keys()|target_weights.keys())))
            prior_targets[name]=target_weights
            monthly[name].append({"date":calendar[0][d],"fold":int(folds[i]),"regime":regimes[d],
                                  "formed":len(group),"marked":len(ix),"selected_of_formed":len(target_weights),
                                  "selected_of_marked":int((w_mark>0).sum()),"unpriced_weight":max(0.,1.-mass),
                                  "absolute":float(w_mark@asset[use[ix]]),"iwm_relative":float(w_mark@ret[use[ix]]),
                                  "severe_frequency":float(w_mark@severe[use[ix]]),
                                  "effective_names":float(1/(w_mark@w_mark)),
                                  "formation_exposures":{n:weighted_exposure(w,x[group]) for n,x in data["exposure"].items()}})
    ic={}
    results={}
    for name,months in monthly.items():
        rank=predictions[name][use]
        ic[name]=ic_effect(rank,ret[use],sessions,issuers,size,original["minimum_names_per_rank_date"])
        owned=defaultdict(float)
        for i,w in zip(use,retained[name],strict=True):
            owned[rows[i]["cik"]]+=float(w)/len(months)
        for m in months:
            value=ic[name].daily[calendar[2][m["date"]]]
            m["rank_ic"]=float(value) if np.isfinite(value) else None
        fold_results={}
        for f in sorted(set(folds[use])):
            seq=[m for m in months if m["fold"]==f]
            values_ic=[m["rank_ic"] for m in seq if m["rank_ic"] is not None]
            fold_results[str(f)]={"top_absolute":float(np.mean([m["absolute"] for m in seq])),
                                  "top_iwm_relative":float(np.mean([m["iwm_relative"] for m in seq])),
                                  "mean_monthly_rank_ic":float(np.mean(values_ic)) if values_ic else None}
        a,b=(float(np.mean([m[k] for m in months])) for k in ("absolute","iwm_relative"))
        risk={n:{"supported_months":sum(m["formation_exposures"][n]["value"] is not None for m in months),
                 "mean_weight_with_source":float(np.mean([m["formation_exposures"][n]["weight"] for m in months])),
                 "mean_supported_date_exposure":float(np.mean([m["formation_exposures"][n]["value"] for m in months
                                                       if m["formation_exposures"][n]["value"] is not None]))
                                                       if any(m["formation_exposures"][n]["value"] is not None for m in months) else None}
              for n in data["exposure"]}
        outcome_error={}
        if name in ("ridge_original","ridge_ranked","ridge_centered"):
            y,naive=(centered[use],np.zeros(len(use))) if name=="ridge_centered" else (ret[use],prior[use])
            outcome_error=scores(y,rank,naive) | {"estimand":"same_date_compatible_core_centered" if name=="ridge_centered" else "IWM_relative"}
        report={"months":months,"folds":fold_results,"error":outcome_error,"risk":risk,
                "rank_ic":block_summary(boot,ic[name],calendar,60,regimes),
                "max_cumulative_issuer_weight":max(owned.values()),
                "mean_effective_marked_names":float(np.mean([m["effective_names"] for m in months])),
                "mean_unpriced_weight":float(np.mean([m["unpriced_weight"] for m in months])),
                "mean_adjacent_target_turnover":float(np.mean(turnover[name])),
                "severe_frequency":float(np.mean([m["severe_frequency"] for m in months])),
                "costs":{str(k):{"net_absolute":a-k/10000,"net_iwm_relative":b-k/10000} for k in original["cost_bps"]}}
        results[name]=report
    pairs={}
    controls=[(a,b) for a in ARMS[:-2] for b in ARMS[-2:]]+[("momentum","equal_weight")]
    for a,b in [("ridge_ranked","ridge_original"),("ridge_centered","ridge_ranked"),*controls]:
        effects={}
        for n,x in (("price_lift",ret),("severe_reduction",-severe)):
            eff=weighted_effect(x[use],sessions,issuers,size,lambda ix:(retained[a][ix],retained[b][ix]))
            effects[n]=block_summary(boot,eff,calendar,60,regimes)
        effects["rank_ic_lift"]=block_summary(boot,matched_effect(ic[a],ic[b]),calendar,60,regimes)
        if a=="ridge_ranked" and b=="ridge_original":
            loss=(ret-predictions[b])**2-(ret-predictions[a])**2
            effects["mse_gain"]=block_summary(boot,mean_effect(loss[use],sessions,issuers,size),calendar,60,regimes)
        effects["price_by_fold"]={j:results[a]["folds"][j]["top_iwm_relative"]-results[b]["folds"][j]["top_iwm_relative"]
                                  for j in results[a]["folds"]}
        pairs[a+"_minus_"+b]=effects
    return results,pairs,formation_w,use


def decisions(results,pairs,disjoint,policy):
    contrasts=(("B","ridge_ranked","ridge_original"),("C","ridge_centered","ridge_ranked"),("D","composite","momentum"))
    answer={}
    for name,a,b in contrasts:
        pair=pairs[a+"_minus_"+b]
        def reasonable(metric):
            return all(pair[metric][x]["interval_95"] and pair[metric][x]["interval_95"][0]>0
                       for x in ("primary","longer_block"))
        lift=pair["price_lift"]["primary"]["effect"]
        rank=pair["rank_ic_lift"]["primary"]["effect"]
        net=results[a]["costs"][str(policy["primary_cost_bps"])]
        gate={"material_top_lift":lift is not None and lift>=policy["economic_increment"],
              "material_rank_ic_lift":rank is not None and rank>=policy["rank_ic_increment"],
              "stable_fold_direction":sum(v>0 for v in pair["price_by_fold"].values())>=policy["minimum_directional_folds"],
              "paired_price_bounds_positive":reasonable("price_lift"),
              "paired_rank_bounds_positive":reasonable("rank_ic_lift"),
              "positive_net_absolute_and_iwm":min(net.values())>0,
              "beats_equal_weight":pairs[a+"_minus_equal_weight"]["price_lift"]["primary"]["effect"]>0}
        if name=="D":
            gate["beats_all_ridge_arms"]=all(net["net_iwm_relative"]>results[k]["costs"][str(policy["primary_cost_bps"])]["net_iwm_relative"]
                                             for k in ARMS[:3])
        answer[name]={"criteria":gate,"incremental_development_evidence":all(gate.values()),
                      "disjoint_hold_requirement_met":disjoint>=policy["minimum_independent_holds"],
                      "advance":all(gate.values()) and disjoint>=policy["minimum_independent_holds"]}
    return answer


def evaluate(store,data,policy,original_records):
    rows=data["rows"]
    values={k:np.full(len(rows),np.nan) for k in ("asset","iwm")}
    labeled=[rows[i] for i in data["ml_indices"]]
    for i,v in zip(data["ml_indices"],prices(store,labeled,data["ml_requests"]),strict=True):
        if v is not None:
            values["asset"][i],values["iwm"][i]=v["asset"],v["IWM"]
    data["exposure"]["close_price_proxy"]=exposures_at_anchor(store,rows)
    fitted=fit_cross_section(data,values,policy,original_records)
    predictions,folds,prior,centered,regimes,fits,ready,eps=fitted
    results,pairs,weights,use=economic_results(data,values,predictions,folds,prior,centered,regimes,policy)
    records=[]
    for i in np.flatnonzero(folds>0):
        r,w=rows[i],data["windows"][i]
        record={"security_id":r["security_id"],"cik":r["cik"],"decision":w.decision,"entry":w.entry,"exit":w.exit,"maturity":w.maturity,
                "fold":int(folds[i]),"marked":bool(np.isfinite(values["asset"][i])),
                **{k:float(v[i]) if np.isfinite(v[i]) else None for k,v in values.items()},
                **{f"score_{k}":float(v[i]) for k,v in predictions.items()},
                **{f"weight_{k}":float(v[i]) for k,v in weights.items()}}
        records.append(record)
    last=max(data["windows"][i].maturity for i in use)
    if last>=LOCK:
        raise ValueError("Scored maturity crossed the final holdout")
    decision=decisions(results,pairs,ready["disjoint_holds"],policy)
    return {"results":results,"paired":pairs,"decision":decision,"fits":fits,"readiness":ready,
            "reproduced_original_keys":len(use),"max_arm_a_absolute_difference":eps,"last_scored_maturity":last,
            "numerical_holdout_marks_read":False,"prices_observed":int(np.isfinite(values["asset"]).sum()),
            "disposition":[k for k,v in decision.items() if v["incremental_development_evidence"]] or ["E"]}, records
