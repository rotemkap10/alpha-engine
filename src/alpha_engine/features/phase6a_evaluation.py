"""Run the preregistered development-only comparisons and retain matched predictions."""
from collections import Counter
from time import perf_counter
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.linear_metrics import coefficient_stability
from alpha_engine.features.linear_models import Regression, design, fit_transforms
from alpha_engine.features.phase6a_inputs import prices, readiness
from alpha_engine.features.phase6a_metrics import model_metrics, momentum_metrics, regime_for
from alpha_engine.features.research_benchmark import disjoint_count

MODELS = ("training_mean","momentum","ridge_market","ridge_combined","elastic_net","xgboost")


def fit_model(name, data, outcome, train, valid, policy):
    train_y = outcome[train]
    mean = float(train_y.mean())
    if name == "training_mean":
        return np.full(valid.sum(),mean), {"training_mean":mean}
    if name == "momentum":
        signal = data["raw_252_21_price_momentum"]
        x = signal[train]
        center = float(x.mean())
        variance = float(np.dot(x-center,x-center))
        slope=max(0.,float(np.dot(x-center,train_y-mean)/variance)) if variance else 0.
        return mean+slope*(signal[valid]-center), {"training_mean":mean,"center":center,"slope":slope}
    market = policy["market"]+policy["context"]
    names = market if name=="ridge_market" else market+policy["fundamentals"]
    insample={k:data[k][train] for k in names}
    validation={k:data[k][valid] for k in names}
    fitted=fit_transforms(insample,names,policy,indicators=True)
    matrix=design(insample,fitted)
    if not fitted:
        raise ValueError("The fold has no train-supported predictors")
    if name=="xgboost":
        import xgboost as xgb
        if xgb.__version__ != policy["xgboost_version"]:
            raise ValueError("XGBoost version differs from the frozen configuration")
        columns=[t.name for t in fitted]
        train_data=xgb.DMatrix(matrix,label=train_y,feature_names=columns,nthread=1)
        valid_data=xgb.DMatrix(design(validation,fitted),feature_names=columns,nthread=1)
        model=xgb.train(policy["xgboost"],train_data,num_boost_round=policy["xgboost_rounds"])
        gains={k:float(v) for k,v in model.get_score(importance_type="gain").items()}
        group_splits={k:{"gain_sum":0.,"gain_share":0.} for k in ("market","context","fundamentals")}
        for transform in fitted:
            group=next(k for k in group_splits if transform.feature in policy[k])
            group_splits[group]["gain_sum"]+=gains.get(transform.name,0.)
        denominator=sum(d["gain_sum"] for d in group_splits.values())
        if denominator:
            for d in group_splits.values():
                d["gain_share"]=d["gain_sum"]/denominator
        return model.predict(valid_data).astype(float),{"gain_by_variable":gains,"grouped_gain":group_splits,
                                                        "library_version":xgb.__version__}
    penalty=policy["elastic_penalty"] if name=="elastic_net" else policy["ridge_l2"]
    ratio=policy["elastic_l1_ratio"] if name=="elastic_net" else 0.
    model, solver=Regression.prepare(matrix,train_y).solve(fitted,penalty=penalty,ratio=ratio,
                                         tolerance=policy["solver_tolerance"],max_iterations=policy["solver_max_iterations"])
    coeff={t.name:float(w) for t,w in zip(model.transforms,model.coefficients,strict=True)}
    return model.predict(validation),{**solver,"coefficients":coeff,"transforms":model.record()["transforms"]}


def materialize_predictions(output, rows, predictions, rankings, fold_ids):
    result=[]
    for i,r in enumerate(rows):
        result.append({"security_id":r["security_id"],"cik":r["cik"],"decision":r["decision_session"],
                       "entry":r["entry"],"exit":r["exit"],"maturity":r["maturity"],"fold":int(fold_ids[i]),
                       "stock_price_return":r["asset"],"iwm_price_return":r["IWM"],
                       "target_60_iwm_relative":r["asset"]-r["IWM"],
                       **{f"prediction_{name}":float(col[i]) for name,col in predictions.items()},
                       "momentum_raw_rank_score":float(rankings["momentum"][i])})
    path=output/"validation_predictions.parquet"
    tmp=path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(result),tmp,compression="zstd",row_group_size=4096)
    os.replace(tmp,path)
    return path.name


def fit_and_compare(payload, outcomes, policy, output):
    rows=payload["ml"]
    arrays=payload["ml_arrays"]
    windows=[job[0].window for job in payload["ml_requests"]]
    valid_prices=np.array([result is not None for result in outcomes])
    gate=readiness(rows,windows,payload["folds"],policy,valid_prices)
    phase={"readiness_after_price_resolution":gate,"prices_observed":int(valid_prices.sum()),
           "missing_price_legs":len(rows)-int(valid_prices.sum()),"attempted_models":list(MODELS)}
    if not gate["passed"]:
        return {**phase,"status":"observed_readiness_failed","models_trained":0}
    target=np.array([r["asset"]-r["IWM"] if r else np.nan for r in outcomes],dtype=float)
    predictions={key:np.full(len(rows),np.nan) for key in MODELS}
    validation=np.zeros(len(rows),dtype=bool)
    fold_ids=np.zeros(len(rows),dtype=int)
    calendar,context=payload["calendar"],payload["context"]
    attempts,regimes=[],{}
    for j,fold in enumerate(payload["folds"]):
        train=fold["train"]&valid_prices
        valid=fold["validation"]&valid_prices
        validation|=valid
        fold_ids[valid]=j+1
        vol=[context[day]["iwm_realized_volatility_20"] for day in
             sorted({r["decision_session"] for r,b in zip(rows,train,strict=True) if b})
             if context[day]["iwm_realized_volatility_20"] is not None]
        threshold=float(np.median(vol)) if vol else None
        for row,b in zip(rows,valid,strict=True):
            if b:
                day=row["decision_session"]
                regimes[calendar[2][day]]=regime_for(context[day],threshold)
        info={"fold":j+1,"decision_start":fold["start"],"train_session_volatility_median":threshold,"models":{}}
        for name in MODELS:
            now=perf_counter()
            try:
                estimates,detail=fit_model(name,arrays,target,train,valid,policy)
                if not np.isfinite(estimates).all():
                    raise ValueError("A model generated a nonfinite prediction")
                predictions[name][valid]=estimates
                info["models"][name]={"status":"fit","seconds":round(perf_counter()-now,4),**detail}
            except Exception as error:
                info["models"][name]={"status":"failed","error":str(error),"type":type(error).__name__}
        attempts.append(info)
    save_json(output/"model_attempts.json",attempts)
    complete={k:v[validation] for k,v in predictions.items() if np.isfinite(v[validation]).all()}
    if "training_mean" not in complete or "momentum" not in complete:
        return {**phase,"status":"required_baseline_failed","attempts":attempts}
    ranks={**complete,"momentum":arrays["raw_252_21_price_momentum"][validation]}
    observed=[]
    for i,chosen in enumerate(validation):
        if chosen:
            w=windows[i]
            observed.append({**rows[i],**outcomes[i],"entry":w.entry,"exit":w.exit,"maturity":w.maturity})
    ids=fold_ids[validation]
    years=np.array([r["decision_session"].year for r in observed])
    stats, comparisons=model_metrics(observed,complete,ranks,years,ids,calendar,regimes,policy)
    for key in ("ridge_market","ridge_combined","elastic_net"):
        if key in complete:
            stats[key]["coefficient_stability"]=coefficient_stability(attempts,key)
    if "xgboost" in complete:
        stats["xgboost"]["grouped_gain_by_fold"]=[a["models"]["xgboost"]["grouped_gain"] for a in attempts]
    gates={}
    for comparison in ("ridge_combined_minus_ridge_market","xgboost_minus_ridge_combined"):
        m=comparisons.get(comparison)
        if not m:
            continue
        ic=m["rank_ic_increment"]["primary"]
        top=m["top_issuer_month_lift"]["primary"]
        loss=m["loss_gain"]["primary"]
        gates[comparison]={
            "enough_disjoint_holds":gate["disjoint_holds"]>=policy["minimum_formal_disjoint_holds"],
            "positive_loss_folds":sum(v>0 for v in m["fold_loss_gains"].values())>=policy["minimum_positive_loss_folds"],
            "economic_top_lift":top["effect"] is not None and top["effect"]>=policy["material_top_lift_bps"]/10_000,
            "material_ic":ic["effect"] is not None and ic["effect"]>=policy["material_rank_ic_increment"],
            "positive_lower_bounds":all(x["interval_95"] is not None and x["interval_95"][0]>0 for x in (loss,ic,top))}
    return {**phase,"status":"evaluated","models_scored":list(complete),"failed_to_score":sorted(set(MODELS)-set(complete)),
            "models":stats,"paired_incremental_comparisons":comparisons,"advancement_gates":gates,
            "prediction_file":materialize_predictions(output,observed,complete,ranks,ids),
            "last_scored_maturity":max(r["maturity"] for r in observed)}


def run(store,payload,policy,output):
    result={}
    first=perf_counter()
    jobs=payload["momentum_requests"]
    symbols=payload["momentum"]
    values=prices(store,symbols,jobs)
    rows=[]
    for r,req,found in zip(symbols,jobs,values,strict=True):
        if found:
            rows.append({**r,**found,"entry":req[0].window.entry,"exit":req[0].window.exit})
    counts=Counter(r["decision_session"] for r in rows)
    month_min=policy["minimum_names_per_rank_date"]
    supported={d for d,n in counts.items() if n>=month_min}
    usable=[r for r in rows if r["decision_session"] in supported]
    recent={job[0].window.decision:job[0].window for job in jobs if job[0].window.decision in supported}
    result["momentum"]={**payload["manifest"]["momentum"],"priced_rows":len(rows),
        "price_missing":len(symbols)-len(rows),"observed_on_supported_months":len(usable),
        "unsupported_months_after_marks":len(counts.keys()-supported),
        "nonoverlapping_holds":disjoint_count(recent.values()),
        "momentum_holdout_mark_read":False}
    if usable:
        result["momentum"]["statistics"]=momentum_metrics(usable,payload["calendar"],payload["context"],policy)
    result["momentum"]["seconds"]=round(perf_counter()-first,3)
    save_json(output/"momentum_results.json",result["momentum"])
    ml_start=perf_counter()
    if payload["manifest"]["ml"]["readiness"]["passed"]:
        values=prices(store,payload["ml"],payload["ml_requests"])
        result["ml"]=fit_and_compare(payload,values,policy,output)
    else:
        result["ml"]={"status":"preregistered_readiness_failed","models_trained":0}
    result["ml"]["seconds"]=round(perf_counter()-ml_start,3)
    result["ml"]["holdout_mark_read"]=False
    save_json(output/"ml_results.json",result["ml"])
    return {"momentum_status":result["momentum"]["observed_on_supported_months"],
            "ml_status":result["ml"]["status"],"models_scored":result["ml"].get("models_scored",[]),"holdout_closed":True}
