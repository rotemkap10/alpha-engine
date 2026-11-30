"""Paired, date-aware diagnostics and a separate non-overlap portfolio illustration."""
from collections import Counter, defaultdict
from datetime import date

import numpy as np

from alpha_engine.features.linear_metrics import scores, top_weights
from alpha_engine.features.study_stats import BlockInference, Effect, build_effect, day_groups, ic_effect


def summarize(boot, effect, selection, length):
    result = boot.summarize(effect, selection, length)
    # These intervals are descriptive sensitivity measures. No nominal test is reported.
    result.pop("nominal_p")
    return result


def masks_and_boot(rows, calendar, policy):
    index = calendar[2]
    sessions=np.array([index[r["decision_session"]] for r in rows],dtype=int)
    _, issuers=np.unique([r["cik"] for r in rows],return_inverse=True)
    size=int(sessions.max())+1
    setup={"bootstrap_seed": policy["bootstrap_seed"], "block_bootstrap_replicates":policy["bootstrap_replicates"],
           "minimum_inference_dates":6,"minimum_inference_issuers":20,"minimum_inference_horizon_blocks":3}
    boot=BlockInference(setup,np.arange(sessions.min(),size),int(issuers.max())+1)
    return sessions,issuers,size,boot


def block_summary(boot,effect,calendar,length,regimes=None,*,by_regime=True):
    selected=np.isfinite(effect.daily)
    days=np.flatnonzero(selected)
    main=summarize(boot,effect,selected,length)
    result={"primary":main,"longer_block":summarize(boot,effect,selected,2*length),"years":{}}
    if days.size:
        blocks=(days-days.min())//length
        omitted=[float(effect.daily[np.array(days[blocks!=b])].mean()) for b in sorted(set(blocks))
                 if np.any(blocks!=b)]
        result["calendar_block_omission_range"]=[min(omitted),max(omitted)] if omitted else None
    for name,lo,hi in (("2020",date(2020,1,1),date(2021,1,1)),("2021",date(2021,1,1),date(2022,1,1)),
                       ("2022",date(2022,1,1),date(2023,1,1)),("covid_acute",date(2020,2,24),date(2020,5,1))):
        subset=np.array([lo<=d<hi for d in calendar[0][:len(selected)]])
        result["years"][name]=summarize(boot,effect,subset,length)
    if regimes and by_regime:
        result["regimes"]={}
        for name in ("above.low","above.high","below.low","below.high"):
            result["regimes"][name]=summarize(boot,effect,np.array([regimes.get(i)==name for i in range(len(selected))]),length)
    return result


def weighted_effect(values, sessions, issuers, size, weights):
    def evaluate(ix):
        spec=weights(ix)
        if spec is None:
            return None
        active,ref=spec
        price=values[ix]
        lhs=float(active@price)
        rhs=float(ref@price)
        return lhs-rhs,active*(price-lhs)-ref*(price-rhs)
    return build_effect(sessions,issuers,size,np.isfinite(values),evaluate)


def mean_effect(values,sessions,issuers,size):
    def calculation(ix):
        mean=float(values[ix].mean())
        return mean,(values[ix]-mean)/len(ix)
    return build_effect(sessions,issuers,size,np.isfinite(values),calculation)


def regime_for(snapshot,threshold):
    if threshold is None or snapshot["iwm_realized_volatility_20"] is None or snapshot["spy_distance_to_sma_200"] is None:
        return None
    return f'{"above" if snapshot["spy_distance_to_sma_200"]>=0 else "below"}.{"high" if snapshot["iwm_realized_volatility_20"]>threshold else "low"}'


def nonoverlap(months,costs):
    ends=None
    chosen=[]
    for row in sorted(months,key=lambda x:(x["exit"],x["entry"])):
        if ends is None or row["entry"]>ends:
            chosen.append(row)
            ends=row["exit"]
    drift_turnovers=[]
    for a,b in zip(chosen,chosen[1:]):
        wealth=1+a["top"]
        after={sid:w*(1+out)/wealth for sid,(w,out) in a["positions"].items()} if wealth>0 else {}
        weights={sid:w for sid,(w,_) in b["positions"].items()}
        drift_turnovers.append(0.5*sum(abs(after.get(sid,0)-weights.get(sid,0)) for sid in after.keys()|weights.keys()))
    def curve(series):
        wealth=np.r_[1.,np.cumprod(1+np.array(series))]
        return {"compound":float(wealth[-1]-1),
                "endpoint_max_drawdown":float(np.min(wealth/np.maximum.accumulate(wealth)-1)),
                "exit_wealth":wealth[1:].tolist()}
    return {"holdings":len(chosen),"chosen_months":[r["decision"] for r in chosen],
            "turnover_if_retarget_at_previous_exit_mean":float(np.mean(drift_turnovers)) if drift_turnovers else None,
            "assumed_two_way_notional_per_full_entry_and_exit":2,
            "portfolio":{str(cost):curve([r["top"]-cost/10_000 for r in chosen]) for cost in costs},
            **{bench:curve([r[bench] for r in chosen]) for bench in ("SPY","IWM","equal_weight")}}


def momentum_metrics(rows, calendar, context, policy):
    sessions,issuers,size,boot=masks_and_boot(rows,calendar,policy)
    signal=np.array([r["signal"] for r in rows])
    groups=np.array([r["quintile"] for r in rows])
    liquidity=np.array([r["liquidity_bin"] for r in rows])
    gross,spy,iwm=(np.array([r[k] for r in rows]) for k in ("asset","SPY","IWM"))
    regimes={}
    pre=np.array([r["iwm_realized_volatility_20"] for day,r in context.items()
                  if day<date(2020,1,1) and r["iwm_realized_volatility_20"] is not None],dtype=float)
    threshold=float(np.median(pre))
    for d in np.unique(sessions):
        regimes[int(d)]=regime_for(context[calendar[0][d]],threshold)
    minimum=policy["minimum_names_per_rank_date"]
    def quintile(ix,which):
        good=groups[ix]==which
        return good/good.sum() if good.any() else None
    def weighting(ix,kind):
        top=quintile(ix,5)
        if len(ix)<minimum or top is None:
            return None
        ref=np.zeros(len(ix))
        if kind=="bottom":
            ref=quintile(ix,1)
            if ref is None:
                return None
        elif kind=="equal_weight":
            ref[:]=1/len(ix)
        elif kind=="liquidity_matched":
            for bin_id in np.unique(liquidity[ix]):
                cell=liquidity[ix]==bin_id
                ref[cell]=top[cell].sum()/cell.sum()
        return top,ref
    effects={}
    for key,values,method in (("top_price",gross,"none"),("top_minus_spy",gross-spy,"none"),
                              ("top_minus_iwm",gross-iwm,"none"),("top_minus_equal",gross,"equal_weight"),
                              ("top_minus_liquidity_matched",gross,"liquidity_matched"),("high_minus_low",gross,"bottom")):
        effect=weighted_effect(values,sessions,issuers,size,lambda ix:weighting(ix,method))
        effects[key]=block_summary(boot,effect,calendar,63,regimes)
    effects["spearman_ic"]=block_summary(boot,ic_effect(signal,gross-spy,sessions,issuers,size,minimum),
                                        calendar,63,regimes)
    month=[]
    targets=[]
    issuer_weights=defaultdict(float)
    for d,ix in day_groups(sessions,np.ones(len(rows),bool)):
        spec=weighting(ix,"liquidity_matched")
        if spec is None:
            continue
        w,matched=spec
        positions={rows[i]["security_id"]:(float(w[j]),float(gross[i])) for j,i in enumerate(ix) if w[j]>0}
        for j,i in enumerate(ix):
            issuer_weights[rows[i]["cik"]]+=float(w[j])
        picks=[int(i) for i in ix if groups[i]==5]
        row=rows[ix[0]]
        result={"decision":row["decision_session"],"entry":row["entry"],"exit":row["exit"],"names":len(ix),
                "top_names":len(picks),"top":float(w@gross[ix]),"IWM":float(iwm[ix[0]]),"SPY":float(spy[ix[0]]),
                "equal_weight":float(gross[ix].mean()),"liquidity_matched":float(matched@gross[ix]),
                "quintile_price":[float(q@gross[ix]) if q is not None else None
                                  for q in (quintile(ix,k) for k in range(1,6))],
                "effective_top_names":float(1/(w@w)),"max_weight":float(w.max()),
                "positions":positions}
        month.append(result)
        targets.append({sid:v[0] for sid,v in positions.items()})
    turnovers=[0.5*sum(abs(a.get(k,0)-b.get(k,0)) for k in a.keys()|b.keys()) for a,b in zip(targets,targets[1:])]
    average=lambda k:float(np.mean([r[k] for r in month]))
    estimated_costs={}
    for cost in policy["cost_bps"]:
        amount=cost/10_000
        estimated_costs[str(cost)]={"top":average("top")-amount,
            "top_minus_spy":average("top")-average("SPY")-amount,
            "top_minus_iwm":average("top")-average("IWM")-amount,
            "top_minus_equal_with_equal_costs":average("top")-average("equal_weight"),
            "high_minus_low_two_legs":float(np.mean([r["quintile_price"][4]-r["quintile_price"][0] for r in month]))-2*amount}
    return {"matched_months":len(month),"gross_equal_month":{k:average(k) for k in
                ("top","equal_weight","liquidity_matched","SPY","IWM")},
            "costs":estimated_costs,"inference":effects,"calendar_nonoverlap":nonoverlap(month,policy["cost_bps"]),
            "adjacent_month_target_turnover_mean":float(np.mean(turnovers)) if turnovers else None,
            "mean_effective_top_names":average("effective_top_names"),"maximum_top_weight":max(r["max_weight"] for r in month),
            "largest_issuer_fraction_of_top_weights":max(issuer_weights.values())/len(month),
            "volatility_calibration":{"dates":len(pre),"pre_2020_iwm_volatility_median":threshold},
            "monthly":[{k:v for k,v in r.items() if k!="positions"} for r in month]}


def model_metrics(rows,predictions,ranks_by_model,years,fold_ids,calendar,regimes,policy):
    sessions,issuers,size,boot=masks_and_boot(rows,calendar,policy)
    target=np.array([r["asset"]-r["IWM"] for r in rows])
    asset=np.array([r["asset"] for r in rows])
    base=predictions["training_mean"]
    minimum=policy["minimum_names_per_rank_date"]
    stats={}
    effects={}
    for name,prediction in predictions.items():
        rank=ranks_by_model[name]
        stat=scores(target,prediction,base)
        stat["folds"]={str(i):scores(target[fold_ids==i],prediction[fold_ids==i],base[fold_ids==i])
                       for i in sorted(set(fold_ids))}
        stat["annual"]={str(y):scores(target[years==y],prediction[years==y],base[years==y])
                        for y in sorted(set(years))}
        stat["rank_ic"]=block_summary(boot,ic_effect(rank,target,sessions,issuers,size,minimum),calendar,60,regimes)
        def top_spec(ix,compare):
            if len(ix)<minimum:
                return None
            w=top_weights(rank[ix],.20)
            return w,np.full(len(ix),1/len(ix)) if compare else np.zeros(len(ix))
        top=weighted_effect(target,sessions,issuers,size,lambda ix:top_spec(ix,False))
        lift=weighted_effect(target,sessions,issuers,size,lambda ix:top_spec(ix,True))
        gross=weighted_effect(asset,sessions,issuers,size,lambda ix:top_spec(ix,False))
        stat["top_relative_iwm"]=block_summary(boot,top,calendar,60,regimes)
        stat["top_lift_vs_equal_weight"]=block_summary(boot,lift,calendar,60,regimes)
        stat["top_gross_price"]=block_summary(boot,gross,calendar,60,regimes,by_regime=False)
        core=stat["top_relative_iwm"]["primary"]["effect"]
        unhedged=stat["top_gross_price"]["primary"]["effect"]
        stat["costs"]={str(cost):{"top_price_net":unhedged-cost/10_000,"top_iwm_relative_net":core-cost/10_000}
                        for cost in policy["cost_bps"]} if core is not None else {}
        qs,picks=[],defaultdict(float)
        effective=[]
        for d,ix in day_groups(sessions,np.ones(len(rows),bool)):
            if len(ix)<minimum:
                continue
            tail=np.zeros(len(ix))
            quint=[]
            for q in range(1,6):
                cumulative=top_weights(rank[ix],q/5)*(q/5)
                w=(cumulative-tail)*5
                quint.append({"price":float(w@asset[ix]),"iwm_relative":float(w@target[ix])})
                tail=cumulative
            qs.append(quint[::-1])
            w=top_weights(rank[ix],.20)
            effective.append(1/float(w@w))
            for i,value in zip(ix,w,strict=True):
                picks[rows[i]["cik"]]+=float(value)
        stat["quintiles_low_to_high"]=[{k:float(np.mean([x[q][k] for x in qs])) for k in ("price","iwm_relative")}
                                       for q in range(5)] if qs else []
        stat["largest_issuer_share_of_top_weight"]=max(picks.values())/len(qs) if qs else None
        stat["mean_effective_top_names"]=float(np.mean(effective)) if effective else None
        loss=(target-base)**2-(target-prediction)**2
        stat["loss_gain_vs_training_mean"]=block_summary(boot,mean_effect(loss,sessions,issuers,size),calendar,60,regimes)
        stats[name]=stat
        effects[name]=(rank,lift)
    comparisons={}
    for new, old in (("ridge_combined","ridge_market"),("ridge_combined","momentum"),("xgboost","ridge_combined")):
        if new not in stats or old not in stats:
            continue
        gain=(target-predictions[old])**2-(target-predictions[new])**2
        a,b=(ic_effect(effects[k][0],target,sessions,issuers,size,minimum) for k in (new,old))
        common=np.isfinite(a.daily)&np.isfinite(b.daily)
        sa,sb=common[a.session],common[b.session]
        if not np.array_equal(a.session[sa],b.session[sb]) or not np.array_equal(a.issuer[sa],b.issuer[sb]):
            raise ValueError("Rank comparison date and issuer support changed")
        pair_ic=Effect(np.where(common,a.daily-b.daily,np.nan),a.session[sa],a.issuer[sa],
                       a.contribution[sa]-b.contribution[sb],np.where(common,a.event_count,0))
        point=weighted_effect(target,sessions,issuers,size,lambda ix:(top_weights(effects[new][0][ix],.2),
                                top_weights(effects[old][0][ix],.2)) if len(ix)>=minimum else None)
        matched_loss=block_summary(boot,mean_effect(gain,sessions,issuers,size),calendar,60,regimes)
        by_issuer=defaultdict(float)
        for r,value in zip(rows,gain,strict=True):
            by_issuer[r["cik"]]+=float(value)
        leader=max(by_issuer,key=lambda cik:abs(by_issuer[cik]))
        remaining=gain[np.array([r["cik"]!=leader for r in rows])]
        comparisons[f"{new}_minus_{old}"]={"loss_gain":matched_loss,"rank_ic_increment":block_summary(
            boot,pair_ic,calendar,60,regimes),"top_issuer_month_lift":block_summary(boot,point,calendar,60,regimes),
            "pooled_loss_gain":float(gain.mean()),
            "fold_loss_gains":{str(i):float(gain[fold_ids==i].mean()) for i in sorted(set(fold_ids))},
            "largest_absolute_contributing_issuer_fraction":abs(by_issuer[leader])/sum(map(abs,by_issuer.values()))
                                                             if any(by_issuer.values()) else 0.,
            "pooled_loss_gain_after_excluding_largest_contributing_issuer":float(remaining.mean())}
    return stats,comparisons
