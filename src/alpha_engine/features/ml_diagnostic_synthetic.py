"""Deterministic panel simulations that call the production research fit and score paths."""
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

from alpha_engine.features.classification import sigmoid
from alpha_engine.features.downside_evaluation import forecast, risk_scores
from alpha_engine.features.phase6a_evaluation import fit_and_compare, fit_model
from alpha_engine.features.phase6a_inputs import folds_for
from alpha_engine.features.research_universe import LOCK, grid, load
from alpha_engine.features.return_labels import plan_window
from alpha_engine.features.study_stats import day_groups, finite_correlation

SEEDS = (701, 702, 703, 704, 705, 706)
SCENARIOS = ("strong", "weak", "null", "negative", "known_probabilities", "missing", "cross_section_shift")
REGRESSION = ("ridge_combined","elastic_net","xgboost")
CLASSIFICATION = ("market_logistic","xgboost")


def synthetic_panel(seed,scenario,reg,risk):
    rng=np.random.default_rng(seed)
    calendar=grid(date(2019,11,1),LOCK)
    last_month=None
    days=[]
    for day in calendar[0]:
        if day.year>=2020 and day.month!=last_month:
            last_month=day.month
            if plan_window(calendar,day,60).mature:
                days.append(day)
    n=144
    slots=np.tile(np.arange(n),len(days))
    date_num=np.repeat(np.arange(len(days)),n)
    count=len(slots)
    latent=rng.normal(size=count)
    market_names=reg["market"]+reg["context"]+reg["fundamentals"]
    columns={k:rng.normal(size=count) for k in dict.fromkeys(market_names+risk["market_features"]+risk["fundamentals"])}
    sign=-1 if scenario=="negative" else 1
    signal={"weak":.10,"null":0.}.get(scenario,.85)*sign
    offset=2.4*np.sin(date_num*.47) if scenario=="cross_section_shift" else 0.
    columns[reg["market"][0]]=latent+offset
    columns[risk["market_features"][0]]=latent+offset
    if scenario=="missing":
        mask=rng.random(count)<.36
        columns[reg["market"][0]][mask]=np.nan
        for k in (reg["fundamentals"][0],risk["fundamentals"][0]):
            columns[k][rng.random(count)<.55]=np.nan
        # The legacy Phase 7B market arm only admits finite market data.
        columns[risk["market_features"][0]]=latent
    probability=sigmoid(.1+signal*2.8*latent)
    target=.05*(signal*latent+.62*rng.normal(size=count))
    classes=(rng.random(count)<probability).astype(float)
    rows=[{"decision_session":days[d],"security_id":f"synthetic-{s}","cik":int(s)} for d,s in zip(date_num,slots,strict=True)]
    windows=[plan_window(calendar,r["decision_session"],60) for r in rows]
    folds=folds_for(rows,windows,calendar,reg)
    return rows,windows,folds,calendar,date_num,columns,target,classes,probability,latent


def one_run(seed,scenario,reg,risk):
    rows,windows,folds,calendar,dates,columns,y,labels,truth,latent=synthetic_panel(seed,scenario,reg,risk)
    model_scores={k:np.full(len(y),np.nan) for k in REGRESSION+("logistic","xgb_binary")}
    assigned=np.zeros(len(y),bool)
    means=np.full(len(y),np.nan)
    priors=np.full(len(y),np.nan)
    for f in folds:
        train,validation=f["train"],f["validation"]
        if np.any(assigned & validation) or not all(w.maturity<f["train_maturity_before"] for w,b in zip(windows,train,strict=True) if b):
            raise ValueError("Synthetic OOF assembly violated purge or named folds")
        assigned|=validation
        means[validation]=y[train].mean()
        priors[validation]=labels[train].mean()
        for arm in REGRESSION:
            model_scores[arm][validation],_=fit_model(arm,columns,y,train,validation,reg)
        logistic="combined_logistic" if scenario=="missing" else "market_logistic"
        for name,arm in (("logistic",logistic),("xgb_binary","xgboost")):
            model_scores[name][validation],_,_=forecast(arm,columns,dates,labels,train,validation,risk)
    results={}
    for name,p in model_scores.items():
        if not np.isfinite(p[assigned]).all() or np.isfinite(p[~assigned]).any():
            raise ValueError("Synthetic outcome alignment failed")
        values=y if name in REGRESSION else labels
        date_ic=[finite_correlation(values[ix],p[ix],rank=True) or 0. for _,ix in day_groups(dates,assigned)]
        result={"month_rank_ic":float(np.mean(date_ic)),
                "prediction_input_spearman":finite_correlation(p[assigned],latent[assigned],rank=True)}
        if name in REGRESSION:
            result["mse_gain"]=float(np.mean((y[assigned]-means[assigned])**2-(y[assigned]-p[assigned])**2))
        else:
            metrics=risk_scores(labels[assigned].astype(int),p[assigned],p[assigned],risk)
            result.update(auc=metrics["roc_auc"],brier=metrics["brier"],
                          brier_gain=float(np.mean((labels[assigned]-priors[assigned])**2-(labels[assigned]-p[assigned])**2)),
                          true_probability_mse=float(np.mean((p[assigned]-truth[assigned])**2)),
                          prior_true_probability_mse=float(np.mean((priors[assigned]-truth[assigned])**2)))
        results[name]=result
    return results


def native_replay(reg,risk):
    rows,windows,folds,calendar,dates,cols,y,_,_,_=synthetic_panel(SEEDS[0],"strong",reg,risk)
    context={r["decision_session"]:{"iwm_realized_volatility_20":.2,"spy_distance_to_sma_200":.1} for r in rows}
    payload={"ml":rows,"ml_arrays":cols,"ml_requests":[(SimpleNamespace(window=w),) for w in windows],
             "calendar":calendar,"folds":folds,"context":context}
    known=[{"asset":v,"IWM":0.} for v in y]
    with TemporaryDirectory(prefix="alpha-phase7c-synthetic-") as tmp:
        output=Path(tmp)
        result=fit_and_compare(payload,known,{**reg,"bootstrap_replicates":49},output)
        sampled=pq.read_table(output/result["prediction_file"]).to_pylist()
    expected={(r["security_id"],r["decision_session"]):float(v) for r,v,b in
              zip(rows,y,np.logical_or.reduce([f["validation"] for f in folds]),strict=True) if b}
    assert len(expected)==len(sampled)
    assert all(r["target_60_iwm_relative"]==expected[(r["security_id"],r["decision"])] and r["maturity"]<LOCK for r in sampled)
    return {"native_models":result["models_scored"],"oos_keys_verified":len(sampled),
            "asset_minus_benchmark_sign_verified":True}


def run():
    reg=load(Path("config/phase6a_v1.json"))
    risk=load(Path("config/phase7b_downside_v1.json"))
    findings={scenario:[one_run(seed,scenario,reg,risk) for seed in SEEDS] for scenario in SCENARIOS}
    aggregate={}
    for scenario,values in findings.items():
        aggregate[scenario]={}
        for name in values[0]:
            m={}
            for field in values[0][name]:
                rows=np.array([v[name][field] for v in values],float)
                mean=float(rows.mean())
                se=float(rows.std(ddof=1)/np.sqrt(len(values)))
                m[field]={"mean":mean,"minimum":float(rows.min()),"maximum":float(rows.max()),
                          "seed_mean_95_sensitivity":[mean-2.571*se,mean+2.571*se]}
            aggregate[scenario][name]=m
    checks={}
    for name in aggregate["strong"]:
        reg_arm=name in REGRESSION
        minimum=.60 if reg_arm else .32
        x=lambda s,k:aggregate[s][name][k]
        checks[name]={
            "stable_signal":x("strong","month_rank_ic")["minimum"]>minimum,
            "negative_signal":x("negative","month_rank_ic")["minimum"]>minimum and
                              x("negative","prediction_input_spearman")["maximum"]<-.7,
            "null_near_zero":abs(x("null","month_rank_ic")["mean"])<.05,
            "recovers_despite_date_shift":x("cross_section_shift","month_rank_ic")["mean"]>minimum*.75,
            "missing_with_imputation":x("missing","month_rank_ic")["mean"]>minimum*.65,
        }
        if not reg_arm:
            checks[name]["probability_orientation_and_truth"]=(x("known_probabilities","auc")["minimum"]>.70 and
                x("known_probabilities","true_probability_mse")["mean"]<x("known_probabilities","prior_true_probability_mse")["mean"])
    return {"passed":all(all(v.values()) for v in checks.values()),"checks":checks,
            "seeds":list(SEEDS),"scenarios":aggregate,"by_seed":findings,"native_assembly":native_replay(reg,risk),
            "weak_signal_interpretation":"Seed-level uncertainty is descriptive. Weak-power results are excluded from the integrity gate.",
            "isolated_synthetic_only":True}
