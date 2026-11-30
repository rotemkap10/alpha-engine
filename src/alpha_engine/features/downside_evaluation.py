"""Matched downside diagnostics and fixed-capacity formation-first selection."""
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date
from time import perf_counter

import numpy as np

from alpha_engine.features.classification import binary_scores, fit_logistic, month_weights, sigmoid, training_design
from alpha_engine.features.linear_metrics import top_weights
from alpha_engine.features.phase6a_inputs import readiness
from alpha_engine.features.phase6a_metrics import block_summary, masks_and_boot, mean_effect, weighted_effect
from alpha_engine.features.research_benchmark import disjoint_count
from alpha_engine.features.study_stats import day_groups

BASELINES = ("training_probability", "volatility", "downside_volatility", "drawdown")
MARKET = (*BASELINES, "market_logistic")
MATCHED = (*MARKET, "combined_logistic", "xgboost")


def label_loss(asset, bound=.90):
    return np.where(np.isfinite(asset), ((1 + asset) <= bound).astype(float), np.nan)


def prepare_model_arrays(arrays, names, train, policy):
    """Preregistered finite support and train-only secondary missingness policy."""
    data, imputed, unsupported = {}, {}, []
    for name in names:
        col = arrays[name]
        tr = col[train]
        finite = np.isfinite(tr)
        if finite.sum() < policy["minimum_train_feature_rows"]:
            unsupported.append(name)
            continue
        med = float(np.median(tr[finite]))
        raw = np.where(np.isfinite(col),col,med)
        # Constant training values have no fitted coefficient.
        if np.ptp(np.clip(raw[train],*np.quantile(raw[train],policy["outlier_quantiles"]))) > 1e-12:
            data[name] = raw
        else:
            unsupported.append(name)
        if not np.isfinite(col).all():
            imputed[name] = med
            if min(finite.sum(),(~finite).sum()) >= policy["minimum_train_feature_rows"]:
                data[name+"__missing"] = (~np.isfinite(col)).astype(float)
    return data, imputed, unsupported


def forecast(arm, arrays, dates, y, train, valid, policy):
    weights=month_weights(dates[train])
    obs=y[train]
    prior=float(weights @ obs)
    if arm=="training_probability":
        p=np.full(valid.sum(),prior)
        return p,p,{"prior":prior}
    names=list(policy["market_features"])
    if arm in {"combined_logistic","xgboost"}:
        names+=policy["fundamentals"]
    simple=arm in BASELINES
    if simple:
        names=[arm]
    data, imputed, unsupported=prepare_model_arrays(arrays,names,train,policy)
    if not data:
        if not simple:
            raise ValueError("No supported registered model input")
        p=np.full(valid.sum(),prior)
        return p, arrays[arm][valid], {"constant_calibration":True,"unsupported":unsupported}
    x, z, spec=training_design(data,train,valid,policy)
    detail={"transforms":[asdict(t) for t in spec],"train_medians":imputed,"unsupported_or_constant":unsupported}
    if arm=="xgboost":
        import xgboost as xgb
        if xgb.__version__!=policy["xgboost_version"]:
            raise ValueError("Unexpected XGBoost version")
        train_data=xgb.DMatrix(x,label=obs,weight=weights*len(weights),feature_names=list(data),nthread=1)
        test_data=xgb.DMatrix(z,feature_names=list(data),nthread=1)
        model=xgb.train({**policy["xgboost"],"base_score":prior},train_data,num_boost_round=policy["xgboost_rounds"])
        probability=model.predict(test_data).astype(float)
        detail["split_gain"]=model.get_score(importance_type="total_gain")
    else:
        coeff, convergence=fit_logistic(x,obs,weights,policy,nonnegative=simple)
        probability=sigmoid(coeff[0]+z@coeff[1:])
        detail.update(convergence,intercept=float(coeff[0]),coefficients=dict(zip(data,map(float,coeff[1:]),strict=True)))
    return probability, arrays[arm][valid] if simple else probability, detail


def risk_scores(labels, p, score, policy, *, excess=None):
    summary=binary_scores(labels,p,score,policy,excess=excess)
    hard=p>=policy["probability_threshold"]
    tp=int((hard & (labels==1)).sum())
    summary.update(predicted_positive=int(hard.sum()),precision=tp/hard.sum() if hard.any() else None,
                   recall=tp/int(labels.sum()) if labels.sum() else None)
    return summary


def price_ready(rows, windows, folds, dates, eligible, y, policy):
    observed=eligible & np.isfinite(y)
    status=readiness(rows,windows,folds,policy,observed)
    details=[]
    for fold, desc in zip(folds,status["folds"],strict=True):
        parts={k:fold[k]&observed for k in ("train","validation")}
        groups=Counter(dates[parts["validation"]])
        formed_dates=set(dates[fold["validation"]&eligible])
        classes={k:[int((y[ix]==a).sum()) for a in (0,1)] for k,ix in parts.items()}
        valid=bool(groups and all(groups[d]>=policy["minimum_names_per_month"] for d in formed_dates) and all(
            min(c)>=policy["minimum_class_rows"] for c in classes.values()) and desc["passed"] and
            desc["last_train_maturity"]<desc["train_maturity_before"]<desc["start"]<desc["first_validation_entry"])
        details.append({"counts_negative_positive":classes,"smallest_marked_validation_month":
                        min((groups[d] for d in formed_dates),default=0),"passed":valid})
    status["class_and_clock_checks"]=details
    status["passed"]=status["passed"] and all(q["passed"] for q in details)
    return status


def predict_panel(rows, windows, arrays, dates, calendar, folds, panel, arms, asset, iwm, y, policy):
    gate=price_ready(rows,windows,folds,dates,panel,y,policy)
    if not gate["passed"]:
        return {"status":"readiness_failed","readiness":gate}, {}, {}, np.zeros(len(rows),int)
    observed=np.isfinite(y)
    probability={name:np.full(len(rows),np.nan) for name in arms}
    score={name:np.full(len(rows),np.nan) for name in arms}
    ids=np.zeros(len(rows),int)
    fits=[]
    for idx,fold in enumerate(folds,1):
        train=panel & observed & fold["train"]
        valid=panel & fold["validation"]
        ids[valid]=idx
        record={"fold":idx,"arms":{}}
        for name in arms:
            st=perf_counter()
            try:
                p,s,detail=forecast(name,arrays,dates,y,train,valid,policy)
                if not np.isfinite(p).all() or not np.isfinite(s).all() or np.any((p<0)|(p>1)):
                    raise ValueError("Invalid prediction")
                probability[name][valid],score[name][valid]=p,s
                record["arms"][name]={"status":"fit","seconds":round(perf_counter()-st,4),**detail}
            except (ValueError,RuntimeError,ArithmeticError,ImportError) as e:
                record["arms"][name]={"status":"failed","type":type(e).__name__,"error":str(e)}
        fits.append(record)
    scored={k:v for k,v in probability.items() if np.isfinite(v[ids>0]).all()}
    status={"readiness":gate,"attempts":fits,"failures":[k for k in arms if k not in scored],"status":"evaluated"}
    if not all(k in scored for k in BASELINES):
        return {**status,"status":"required_baseline_failed"}, scored,score,ids
    report=risk_metrics(rows,calendar,dates,arrays["spy_trend"],scored,score,ids,y,asset,iwm,policy)
    return {**status,**report},scored,score,ids


def downside_losses(y,p,eps):
    q=np.clip(p,eps,1-eps)
    return ((p-y)**2,-y*np.log(q)-(1-y)*np.log1p(-q))


def risk_metrics(rows,calendar,dates,trend,prob,score,ids,y,asset,iwm,policy):
    use=np.flatnonzero((ids>0)&np.isfinite(y))
    formation_by_date=dict(day_groups(dates,ids>0))
    sessions, issuers,size,boot=masks_and_boot([rows[i] for i in use],calendar,policy)
    target=y[use]
    labels=target.astype(int)
    years=np.array([rows[i]["decision_session"].year for i in use])
    fold=ids[use]
    shifted={s:("above" if trend[ix[0]]>=0 else "below") for s,ix in formation_by_date.items()}
    regime=np.array([shifted[d] for d in sessions])
    models, losses = {}, {}
    for arm,p in prob.items():
        s=score[arm]
        metrics=risk_scores(labels,p[use],s[use],policy,excess=asset[use]-iwm[use])
        metrics["folds"]={str(i):risk_scores(labels[fold==i],p[use][fold==i],s[use][fold==i],policy) for i in sorted(set(fold))}
        metrics["years"]={str(i):risk_scores(labels[years==i],p[use][years==i],s[use][years==i],policy) for i in sorted(set(years))}
        metrics["spy_trend"]={i:risk_scores(labels[regime==i],p[use][regime==i],s[use][regime==i],policy)
                              for i in sorted(set(regime))}
        losses[arm]=downside_losses(labels,p[use],policy["probability_epsilon"])
        tops,bottoms=np.zeros(len(use)),np.zeros(len(use))
        monthly=[]
        for day,ix in day_groups(sessions,np.ones(len(use),bool)):
            formation=formation_by_date[day]
            available=np.isfinite(y[formation])
            if not np.array_equal(formation[available],use[ix]):
                raise ValueError("Risk formation and marked labels differ")
            groups=[]
            before=np.zeros(len(formation))
            selected=np.zeros(len(ix))
            for q in range(1,6):
                cum=top_weights(s[formation],q/5)*q/5
                original=5*np.maximum(0,cum-before)
                kept=original[available]
                total=float(kept.sum())
                w=kept/total if total else kept
                groups.append({"severe_frequency":float(w@target[ix]),"absolute_price":float(w@asset[use[ix]]),
                               "retained_weight":total} if total else None)
                if q==1:
                    tops[ix]=w
                    selected=kept
                if q==5:
                    bottoms[ix]=w
                before=cum
            monthly.append({"date":calendar[0][day],"fold":int(fold[ix[0]]),"trend":shifted[day],"names":len(ix),
                            "formation":len(formation),**risk_scores(labels[ix],p[use[ix]],s[use[ix]],policy),
                            "top_risk_recall_fractional":float(selected@target[ix])/float(target[ix].sum()) * (.2*len(formation))
                                                       if target[ix].sum() else None,
                            "quintiles_low_to_high":groups[::-1]})
        def spread(ix):
            return (tops[ix],bottoms[ix]) if tops[ix].sum()>0 and bottoms[ix].sum()>0 else None
        spread_effect=weighted_effect(target,sessions,issuers,size,spread)
        by_qty=[]
        for q in range(5):
            vals=[m["quintiles_low_to_high"][q] for m in monthly if m["quintiles_low_to_high"][q] is not None]
            by_qty.append({"dates":len(vals),**{k:float(np.mean([v[k] for v in vals])) if vals else None
                                                         for k in ("severe_frequency","absolute_price","retained_weight")}})
        good=[m["top_risk_recall_fractional"] for m in monthly if m["top_risk_recall_fractional"] is not None]
        spread_folds={str(i):float(np.mean([m["quintiles_low_to_high"][4]["severe_frequency"]-m["quintiles_low_to_high"][0]["severe_frequency"]
                  for m in monthly if m["fold"]==i and m["quintiles_low_to_high"][4] and m["quintiles_low_to_high"][0]])) for i in sorted(set(fold))}
        metrics.update(quintiles_low_to_high=by_qty, monthly=monthly,top_risk_precision=by_qty[-1]["severe_frequency"],
                       top_risk_recall=float(np.mean(good)) if good else None,
                       top_bottom_severe_spread=block_summary(boot,spread_effect,calendar,60),spread_by_fold=spread_folds)
        models[arm]=metrics
    pairs={}
    comparisons=[("market_logistic",base) for base in BASELINES]+[("combined_logistic","market_logistic"),("xgboost","combined_logistic")]
    for a,b in comparisons:
        if not {a,b}<=models.keys():
            continue
        diff=losses[b][0]-losses[a][0]
        pairs[a+"_minus_"+b]={"ap_increment":models[a]["average_precision"]-models[b]["average_precision"],
             "brier_gain_by_fold":{str(i):float(diff[fold==i].mean()) for i in sorted(set(fold))},
             **{key:block_summary(boot,mean_effect(losses[b][j]-losses[a][j],sessions,issuers,size),calendar,60)
                for j,key in enumerate(("brier_gain","log_loss_gain"))}}
    return {"models":models,"paired":pairs,"oos_censors":int((ids>0).sum())-len(use),
            "oos_rows":len(use),"oos_positive":int(target.sum()),"marked_issuers":len(set(issuers))}


SELECTION=("equal_weight","momentum","volatility_filter","learned_filter")


def selection_weights(momentum,volatility,model_risk,sids,fraction,filter_fraction):
    n=len(sids)
    selected=int(np.ceil(fraction*n))
    exclude=int(np.ceil(filter_fraction*n))
    if n-exclude < selected or not np.isfinite(np.r_[momentum,volatility,model_risk]).all():
        raise ValueError("Registered selection capacity or finite predictions missing")
    momentum_order=np.lexsort((sids,-momentum))
    result={"equal_weight":np.full(n,1/n)}
    for arm,risk in (("momentum",None),("volatility_filter",volatility),("learned_filter",model_risk)):
        keep=np.ones(n,bool)
        if risk is not None:
            keep[np.lexsort((sids,-risk))[:exclude]]=False
        value=np.zeros(n)
        value[momentum_order[keep[momentum_order]][:selected]]=1/selected
        result[arm]=value
    return result


def basket_downside(months,cost):
    values=np.array([r["absolute_price"] for r in months])-cost/10000
    tail=max(1,int(np.ceil(len(values)*.1)))
    last=date.min
    seq=[]
    for m,r in zip(months,values,strict=True):
        if m["entry"]>last:
            last=m["exit"]
            seq.append(r)
    wealth=np.r_[1.,np.cumprod(1+np.asarray(seq))]
    std=np.std(seq,ddof=1) if len(seq)>1 else np.nan
    return {"negative_holds":int((values<0).sum()),"worst_hold":float(values.min()),"worst_decile_mean":float(np.sort(values)[:tail].mean()),
        "disjoint_endpoint_drawdown":float((wealth/np.maximum.accumulate(wealth)-1).min()),"disjoint_holds":len(seq),
        "disjoint_mean_over_std_not_annualized":float(np.mean(seq)/std) if std>0 else None}


def investment(rows,windows,dates,calendar,arrays,momenta,panel,ids,model,asset,iwm,y,policy):
    formation=(ids>0)&panel
    observed=formation & np.isfinite(y)
    use=np.flatnonzero(observed)
    if not len(use):
        return {"status":"no_supported_selection"},{}
    by_date=dict(day_groups(dates,formation))
    sessions,issuers,size,boot=masks_and_boot([rows[i] for i in use],calendar,policy)
    names=np.asarray([r["security_id"] for r in rows])
    formed={arm:np.zeros(len(rows)) for arm in SELECTION}
    retained={arm:np.zeros(len(use)) for arm in SELECTION}
    summaries={arm:[] for arm in SELECTION}
    turn={arm:[] for arm in SELECTION}
    last={}
    for day,indices in day_groups(sessions,np.ones(len(use),bool)):
        group=by_date[day]
        marked=observed[group]
        if marked.sum()<policy["minimum_names_per_month"] or not np.array_equal(group[marked],use[indices]):
            raise ValueError("Selection date failed its supported matched breadth")
        local=selection_weights(momenta[group],arrays["volatility"][group],model[group],names[group],
                                policy["selection_fraction"],policy["exclude_riskiest_fraction"])
        i=use[indices[0]]
        for arm,w in local.items():
            kept=w[marked]
            if not kept.sum()>0:
                raise ValueError("No marked allocation in a registered arm/date")
            adjusted=kept/kept.sum()
            retained[arm][indices],formed[arm][group]=adjusted,w
            allocated={name:v for name,v in zip(names[group],w,strict=True) if v>0}
            if arm in last:
                previous=last[arm]
                turn[arm].append(float(.5*sum(abs(allocated.get(s,0)-previous.get(s,0)) for s in allocated.keys()|previous.keys())))
            last[arm]=allocated
            window=windows[i]
            eq=asset[use[indices]]
            summaries[arm].append({"date":str(window.decision),"entry":window.entry,"exit":window.exit,"fold":int(ids[i]),
                "formed_names":len(group),"selected_names":len(allocated),"marked_selected":int((kept>0).sum()),
                "unpriced_weight":max(0.,float(1-kept.sum())),"effective_names":float(1/(adjusted@adjusted)),
                "formation_trailing_beta_iwm":float(w@arrays["beta_iwm"][group]),
                "severe_frequency":float(adjusted@y[use[indices]]),"absolute_price":float(adjusted@eq),
                "iwm_relative":float(adjusted@(eq-iwm[use[indices]]))})
    stats={}
    for arm,months in summaries.items():
        a=np.mean([x["absolute_price"] for x in months])
        b=np.mean([x["iwm_relative"] for x in months])
        severe=float(np.mean([x["severe_frequency"] for x in months]))
        owned=defaultdict(float)
        for i,w in zip(use,retained[arm],strict=True):
            owned[rows[i]["cik"]]+=float(w)/len(months)
        stats[arm]={"monthly":months,"severe_frequency":severe,
            "costs":{str(cost):{"net_absolute":float(a-cost/10000),"net_iwm_relative":float(b-cost/10000)} for cost in policy["costs"]},
            "mean_formation_trailing_beta":float(np.mean([m["formation_trailing_beta_iwm"] for m in months])),
            "mean_formation_unpriced_weight":float(np.mean([m["unpriced_weight"] for m in months])),
            "mean_target_turnover":float(np.mean(turn[arm])) if turn[arm] else None,
            "largest_cumulative_issuer_weight":max(owned.values()),"mean_effective_names":float(np.mean([m["effective_names"] for m in months])),
            "downside":basket_downside(months,policy["primary_cost"])}
    pairs={}
    contrasts=(("momentum","equal_weight"),("volatility_filter","momentum"),("learned_filter","momentum"),
               ("learned_filter","volatility_filter"))
    for a,b in contrasts:
        one=summaries[a]
        two=summaries[b]
        folds={str(i):float(np.mean([y["severe_frequency"]-x["severe_frequency"] for x,y in zip(one,two,strict=True) if x["fold"]==i]))
               for i in sorted({m["fold"] for m in one})}
        pairs[a+"_minus_"+b]={"severe_reduction_by_fold":folds,
           "price_lift":block_summary(boot,weighted_effect(asset[use]-iwm[use],sessions,issuers,size,
                     lambda ix:(retained[a][ix],retained[b][ix])),calendar,60),
           "severe_reduction":block_summary(boot,weighted_effect(y[use],sessions,issuers,size,
                     lambda ix:(retained[b][ix],retained[a][ix])),calendar,60)}
    return {"status":"evaluated","arms":stats,"paired":pairs,"formation":int(formation.sum()),"observed":len(use),
            "disjoint_holds":disjoint_count({windows[i] for i in use}),"dates":len(by_date)},formed
