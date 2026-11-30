"""Price-only matched comparison on an outcome-blind, certified surviving cohort."""
from collections import Counter,defaultdict
import json

import numpy as np
import pyarrow as pa

from alpha_engine.data.storage import Store
from alpha_engine.features import inflection
from alpha_engine.features.conditional_paths import LOCK,POLICY,load_policy,panel,save_json
from alpha_engine.features.pead_evidence import digest
from alpha_engine.features.source import RAW_BASIS
from alpha_engine.features.study_stats import BlockInference,build_effect,ic_effect

CORNERS=inflection.CORNERS
BASELINE={
    "strong_weak_price":(1,0,0,0),
    "strong_strong_price":(0,1,0,0),
    "weak_weak_price":(0,0,1,0),
    "weak_strong_price":(0,0,0,1),
    "strong_fundamentals":(.5,.5,0,0),
    "fundamental_only_spread":(.5,.5,-.5,-.5),
    "weak_price_only_spread":(.5,-.5,.5,-.5),
    "interaction":(1,-1,-1,1)
}


def prices(store,rows,left,right):
    demands=[]
    for r in rows:
        # Lock is checked before the numerical price query, independently of source bounds.
        if not (r[left]<r[right]<LOCK and r["maturity"]<LOCK):
            raise ValueError("Held-out or invalid price window")
        if (left,right)==("entry","exit") and not r["decision"]<r[left]:
            raise ValueError("Invalid evaluation decision chronology")
        if (left,right)==("lookback","anchor") and not r[right]<r["decision"]:
            raise ValueError("Price input exceeds the decision clock")
        demands.append({"sid":r["security_id"],"decision":r["decision"],"first":r[left],"second":r[right]})
    if not demands:
        return {}
    store.db.register("phase4f_price_keys",pa.Table.from_pylist(demands))
    result=store.query("""
      SELECT d.sid,d.decision,
             max(p.close) FILTER(WHERE p.security_id=d.sid AND p.session=d.first) AS a,
             max(p.close) FILTER(WHERE p.security_id=d.sid AND p.session=d.second) AS b,
             max(p.close) FILTER(WHERE p.security_id='seed-iwm' AND p.session=d.first) AS u,
             max(p.close) FILTER(WHERE p.security_id='seed-iwm' AND p.session=d.second) AS v
      FROM phase4f_price_keys d JOIN daily_prices p
         ON p.session IN (d.first,d.second) AND p.session<DATE '2023-01-01'
        AND p.security_id IN (d.sid,'seed-iwm') AND p.provider='alpaca' AND p.currency='USD'
        AND p.adjustment=? AND p.close>0 AND isfinite(p.close) AND p.volume>0 AND isfinite(p.volume)
        AND p.payload_sha256 IS NOT NULL
      GROUP BY 1,2
    """,[RAW_BASIS])
    return {(r["sid"],r["decision"]):(r["b"]/r["a"]-1.0,r["v"]/r["u"]-1.0)
            for r in result if all(r[k] is not None for k in ("a","b","u","v"))}


def endpoints_after_freeze(settings,output,rows):
    source=json.loads((output/"formation_freeze.json").read_bytes())
    requested=[{"security_id":r["security_id"],"decision":str(r["decision"]),
                "entry":str(r["entry"]),"exit":str(r["exit"]),"corner":r["corner"]} for r in rows]
    if requested!=source["outcome_keys"] or source["policy_sha256"]!=digest(POLICY):
        raise ValueError("Outcome query does not match predeclared formation")
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        return prices(store,rows,"entry","exit")


def summarise(observations,policy):
    ordered=sorted(observations,key=lambda r:(r["session_index"],r["security_id"]))
    if not ordered:
        return {}
    sessions=np.array([r["session_index"] for r in ordered],dtype=int)
    issuers={key:i for i,key in enumerate(sorted({r["cik"] for r in ordered}))}
    issuer=np.array([issuers[r["cik"]] for r in ordered],dtype=int)
    groups=np.array([r["corner"] for r in ordered])
    outcomes=np.array([r["excess"] for r in ordered])
    size=int(sessions.max())+1
    original_policy=inflection.load_policy()
    basis={"bootstrap_seed":original_policy["bootstrap_seed"],
           "block_bootstrap_replicates":policy["bootstrap_replicates"],
           "minimum_inference_dates":original_policy["readiness_minimum_monthly_dates"],
           "minimum_inference_issuers":original_policy["readiness_minimum_issuers"],
           "minimum_inference_horizon_blocks":original_policy["readiness_minimum_occupied_holding_blocks"]}
    passes,qualified,support=inflection.inference_gate(ordered,original_policy)
    formal_dates=np.zeros(size,dtype=bool)
    formal_dates[[r["session_index"] for r in qualified]]=True
    inference=BlockInference(basis,np.arange(int(sessions.min()),size),len(issuers))
    summaries={}
    common_dates={d for d in set(sessions) if all(np.any((sessions==d)&(groups==g)) for g in CORNERS)}
    for key,weights in BASELINE.items():
        required={g:w for g,w in zip(CORNERS,weights) if w}
        def contrast(indices):
            if any(not np.any(groups[indices]==g) for g in required):
                return None
            score=0.
            influence=np.zeros(len(indices))
            for g,w in required.items():
                loc=groups[indices]==g
                y=outcomes[indices[loc]]
                avg=y.mean()
                score+=w*avg
                influence[loc]=w*(y-avg)/len(y)
            return score,influence
        e=build_effect(sessions,issuer,size,np.isin(groups,list(required)),contrast)
        days=np.flatnonzero(np.isfinite(e.daily))
        vals=e.daily[days]
        blocks=(days-days.min())//60 if len(days) else np.array([])
        ranges=[]
        if len(set(blocks))>=3:
            ranges=[float(vals[blocks!=b].mean()) for b in sorted(set(blocks))]
        time_sensitivity={}
        for y in sorted({r["decision"].year for r in ordered}):
            months={r["session_index"] for r in ordered if r["decision"].year==y}
            sub=[float(e.daily[d]) for d in days if d in months]
            time_sensitivity[str(y)]={"months":len(sub),"mean":float(np.mean(sub)) if sub else None}
        common_values=[float(e.daily[d]) for d in sorted(common_dates)]
        info={"mean_on_four_corner_dates":float(np.mean(common_values)) if common_values else None,"mean_excess":float(vals.mean()) if len(vals) else None,"matched_dates":len(days),
              "issuer_groups":len(set(e.issuer)),"observed_issuer_months":int(e.event_count[days].sum()),
              "occupied_60_session_blocks":len(set(blocks)),"calendar_leave_one_block_out_range":
              [min(ranges),max(ranges)] if ranges else None,"annual_descriptive":time_sensitivity,
              "interval_95":None}
        if passes:
            info["inference"]={str(n):inference.summarize(e,formal_dates,n)
                               for n in original_policy["resampling_block_sessions"]}
            info["interval_95"]=info["inference"]["60"]["interval_95"]
        summaries[key]=info
    ranks=np.array([r["fundamental_rank"] for r in ordered])
    ic=ic_effect(ranks,outcomes,sessions,issuer,size,5)
    good=ic.daily[np.isfinite(ic.daily)]
    interaction=summaries["interaction"]["mean_excess"]
    strong_weak=summaries["strong_weak_price"]["mean_excess"]
    return {"contrasts":summaries,"formal_inference_gate":passes,"formal_inference_support":support,"rank_ic":{
                 "mean":float(good.mean()) if len(good) else None,"dates":len(good)},
            "cost_sensitivity":{"equal_round_trip_cost_cancels_in_interaction":True,
                 "strong_weak_net":{str(b):strong_weak-b/10_000 if strong_weak is not None else None
                                    for b in policy["cost_bps"]},
                 "interaction_incremental_cost_stress":{str(b):interaction-b/10_000 if interaction is not None else None
                                                        for b in policy["cost_bps"]}},
            "largest_issuer_share":max(Counter(r["cik"] for r in ordered).values())/len(ordered),
            "monthly_coverage":{str(d):n for d,n in sorted(Counter(r["decision"] for r in ordered).items())}}


def run(settings,output):
    policy=load_policy()
    certification=json.loads((output/"path_audit.json").read_bytes())
    sample=json.loads((output/"sample.json").read_bytes())
    if (certification["policy_sha256"]!=digest(POLICY) or
            certification["sample_sha256"]!=digest(output/"sample.json") or
            certification["cover_receipts_sha256"]!=digest(output/"cover_receipts.json") or
            certification["action_receipts_sha256"]!=digest(output/"action_receipts.json") or
            sample["predictor_sha256"]!=digest(settings.data_dir/"reports/phase4e/inflection_predictors.parquet")):
        raise ValueError("Outcome-blind audit changed")
    audited={(r["cik"],r["decision"]):r for r in certification["rows"] if r["formation_supported"]}
    candidates=[]
    for r in panel(settings):
        f=audited.get((r["cik"],str(r["decision"])))
        if f:
            candidates.append({**r,**{k:f[k] for k in ("security_id","ticker","outcome_exclusions")}})
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as st:
        prior=prices(st,candidates,"lookback","anchor")
    usable=[]
    for r in candidates:
        k=(r["security_id"],r["decision"])
        if k in prior:
            usable.append({**r,"certified_prior_excess":prior[k][0]-prior[k][1]})
    formed=inflection.form_scores(usable)
    corners=[r for r in formed if r["corner"]]
    # Rank and membership are written before any outcomes are queried.
    to_label=[r for r in corners if not r["outcome_exclusions"]]
    keys=[{"security_id":r["security_id"],"decision":str(r["decision"]),"entry":str(r["entry"]),
           "exit":str(r["exit"]),"corner":r["corner"]} for r in to_label]
    freeze={"policy_sha256":digest(POLICY),"path_audit_sha256":digest(output/"path_audit.json"),
            "formed_candidates":[{**{k:r[k] for k in ("security_id","decision","corner","fundamental_rank",
                                                       "certified_prior_excess","outcome_exclusions")}}
                                 for r in formed],
            "outcome_keys":keys,"numeric_future_prices_accessed_when_written":False}
    existing=output/"formation_freeze.json"
    if existing.is_file():
        if json.loads(existing.read_bytes())!=json.loads(json.dumps(freeze,default=str)):
            raise ValueError("An existing outcome freeze may not be changed")
    else:
        save_json(existing,freeze)
    found=endpoints_after_freeze(settings,output,to_label) if to_label else {}
    matched=[]
    for r in to_label:
        if (k:=(r["security_id"],r["decision"])) in found:
            matched.append({**r,"excess":found[k][0]-found[k][1]})
    condition=Counter()
    for r in corners:
        condition.update(r["outcome_exclusions"])
    result={"version":policy["version"],"return_estimand":policy["outcome_measure"],
            "strict_total_return_admissions_unchanged":0,"vendor_total_return_admissions_unchanged":0,
            "formation_candidates":len(candidates),"ranking_candidates":len(formed),
            "ties_excluded_before_outcome_query":len(formed)-len(corners),
            "assigned_corner_issuer_months":len(corners),"certified_label_queries":len(to_label),
            "labels_observed":len(matched),"labeled_distinct_issuers":len({r["cik"] for r in matched}),
            "labeled_dates":len({r["decision"] for r in matched}),
            "outcome_missing_after_query":len(to_label)-len(matched),"outcome_exclusions_by_reason":dict(condition),
            "held_outcomes_loaded":False,"calendar_censoring_unchanged_from_parent":20,
            "numeric_prelock_outcomes_accessed":bool(to_label),"descriptive_only":True,
            **summarise(matched,policy)}
    if result.get("formal_inference_gate"):
        result["descriptive_only"]=False
    save_json(output/"price_study.json",result)
    return result
