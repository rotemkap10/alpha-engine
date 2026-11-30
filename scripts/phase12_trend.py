"""Outcome-blind weekly Phase 9 trend roster and prespecified control pairs."""
from collections import Counter, defaultdict
from datetime import date
from itertools import batched, groupby
from time import perf_counter
import json

import numpy as np
import pyarrow as pa

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features import phase9_price as p9
from alpha_engine.features.linear_metrics import top_weights
from alpha_engine.features.phase6a_inputs import cited_universe, policy_for
from alpha_engine.features.research_benchmark import disjoint_count
from alpha_engine.features.research_universe import BENCHMARKS, DEVELOPMENT, LOCK, grid
from alpha_engine.features.return_labels import Window
from massive_acceptance import load
from massive_archive import file_hash
from phase11_data import dated_industry, parquet, settings
from phase11_outcomes import ledger
from phase12_common import B, ROOT, pinned_protocol

FEATURES=("slope","r2","momentum_log","volatility","drawdown","trend_score","beta","log_dollar")
ARMS=("equal_weight","momentum","trend","composite")
MATCH=("momentum_log","volatility","beta","log_dollar")
WARM=date(2019,8,1)


def weekly_indices(days):
    return np.asarray([t for t,d in enumerate(days) if d>=DEVELOPMENT and
                       d.isocalendar()[:2]!=days[t-1].isocalendar()[:2]],dtype=int)


def window(days,t):
    def at(q):
        return days[q] if q<len(days) else None
    return Window(days[t],21,at(t+1),at(t+22),at(t+23))


def ranks(values):
    _,inverse,counts=np.unique(values,return_inverse=True,return_counts=True)
    midpoint=np.cumsum(counts)-counts/2
    return midpoint[inverse]/len(values)


def assign(cohort):
    """Averages exact score ties while IDs deterministically fix quintile membership."""
    order=sorted(range(len(cohort)),key=lambda i:(cohort[i]["momentum_log"],cohort[i]["security_id"]))
    m=np.asarray([r["momentum_log"] for r in cohort])
    s=np.asarray([r["trend_score"] for r in cohort])
    m_percentile=ranks(m)
    group=np.zeros(len(cohort),dtype=int)
    local=np.empty(len(cohort))
    for j,idx in enumerate(np.array_split(order,5)):
        if len(idx):
            group[idx]=j+1
            local[idx]=ranks(s[idx])
    c=.75*m_percentile+.25*local
    w=np.asarray([np.repeat(1/len(m),len(m)),top_weights(m,.2),top_weights(s,.2),top_weights(c,.2)])
    for i,row in enumerate(cohort):
        row.update(momentum_percentile=float(m_percentile[i]),momentum_quintile=int(group[i]),
                   local_trend_percentile=float(local[i]),composite_score=float(c[i]),
                   **{arm:float(w[j,i]) for j,arm in enumerate(ARMS)})
    return cohort


def matched_controls(cohort):
    v=np.asarray([[r[k] for k in MATCH] for r in cohort])
    iqr=np.diff(np.quantile(v,[.25,.75],axis=0),axis=0)[0]
    k=iqr>1e-12
    v=v[:,k]/iqr[k]
    by_sic=defaultdict(list)
    for j,r in enumerate(cohort):
        if r["sic2"] and r["composite"]==0:
            by_sic[r["sic2"]].append(j)
    matches=[]
    for i,item in enumerate(cohort):
        if item["composite"]<=0 or not item["sic2"]:
            continue
        possible=[j for j in by_sic[item["sic2"]] if cohort[j]["cik"]!=item["cik"] and
                  abs(cohort[j]["momentum_percentile"]-item["momentum_percentile"])<=.10000000001]
        if not possible:
            continue
        p=np.asarray(possible)
        distance=np.sum((v[p]-v[i])**2,axis=1)
        # Cohort is ordered by security ID, so the first exact distance tie is stable.
        target=cohort[p[int(np.argmin(distance))]]
        matches.append({"t":item["t"],"decision":item["decision"],"signal":item["security_id"],
                        "control":target["security_id"],"signal_cik":item["cik"],"control_cik":target["cik"],
                        "distance":float(np.sqrt(distance.min()))})
    return matches


def rank_correlation(cohort):
    scores=np.column_stack([ranks([r[k] for r in cohort]) for k in (*FEATURES,"composite_score")])
    with np.errstate(invalid="ignore",divide="ignore"):
        return np.corrcoef(scores,rowvar=False)


def formation():
    protocol=pinned_protocol(B)
    dest=ROOT/"trend_verified_coverage.json"
    if dest.exists():
        return load(dest)
    start=perf_counter()
    app=settings()
    policy_for(app)
    calendar=grid(WARM,LOCK)
    days,_,ix=calendar
    weekly=weekly_indices(days)
    prior=app.data_dir/"reports/phase9"
    expected=load(prior/"reversal_formation.json")["trend_quality_weekly_upside_study_support"]
    p=load(prior/"reversal_formation_pin.json")
    if p["actions_sha256"]!=file_hash(app.data_dir/"reports/phase5d/scale_actions.json") or p["registry_sha256"]!=p9.registry_hash():
        raise ValueError("Source Phase 9 coverage and action manifest failed verification")
    universe=cited_universe(app)
    by_date=defaultdict(list)
    ciks={i.cik for intervals in universe.intervals.values() for i in intervals}
    industries,sics=dated_industry(ciks,days)
    with Store(app.data_dir,app.batch_size,resources=app.storage,read_only=True) as s:
        prices,_,opened,_=p9.arrays(p9.read_formation_prices(s,[BENCHMARKS["IWM"]],days[0]),ix)
        market=np.r_[np.nan,np.diff(np.log(prices))]
        m_ok=np.array([t>=61 and not p9.scope_terms(universe,"IWM",None,days[t-61],d,formation=True) for t,d in enumerate(days)])
        benchmark=p9.benchmark_compatibility(universe,calendar,opened)
        for batch in batched(sorted(universe.intervals),72):
            prices=p9.read_formation_prices(s,batch,days[0])
            for sid,g in groupby(prices,key=lambda r:r[0]):
                rows=p9.stock_formation(sid,g,calendar,universe,market,m_ok,benchmark,Counter(),{},Counter(),[],trend_sessions=weekly)
                for row in rows:
                    dated=industries.get(row["cik"])
                    row["sic2"]=int(dated[row["t"]]) if dated is not None else 0
                    by_date[row["t"]].append(row)
    summary={str(days[t]):sum(r["compatibility"]=="compatible" for r in rs) for t,rs in sorted(by_date.items())}
    if summary!=expected["weekly_compatible_names"]:
        raise ValueError("Weekly binary coverage diverged from the published Phase 9 audit")
    valid=[t for t in weekly if summary.get(str(days[t]),0)>=80]
    matches=[]
    records=[]
    diagnostic=[]
    for t,rs in sorted(by_date.items()):
        rows=assign(sorted(rs,key=lambda r:r["security_id"]))
        for r in rows:
            r["qualified_week"]=summary[str(days[t])]>=80
        if summary[str(days[t])]>=80:
            matches.extend(matched_controls(rows))
            diagnostic.append(rank_correlation(rows))
        records.extend(rows)
    from pyarrow import parquet as pq
    roster=ROOT/"trend_verified_roster.parquet"
    match=ROOT/"trend_verified_matches.parquet"
    replacement=pa.Table.from_pylist(records)
    original=pq.read_table(ROOT/"trend_roster.parquet")
    if not replacement.select(original.column_names).equals(original):
        raise ValueError("The diagnostic repair changed a frozen formation field or allocation")
    parquet(roster,replacement)
    parquet(match,pa.Table.from_pylist(matches))
    disjoint=disjoint_count(window(days,t) for t in valid)
    accepted=len(valid)>=12 and disjoint>=8
    result={"gate_passed":accepted,"numeric_forward_fields_projected":False,"weeks_with_predictors":len(summary),
            "qualifying_weeks":len(valid),"disjoint_21_session_holds":disjoint,"frozen_formation_rows":len(records),
            "frozen_compatible_rows_global":sum(summary.values()),"distinct_formation_issuers":len({r["cik"] for r in records}),
            "matched_diagnostic_pairs_frozen":len(matches),"completed_coverage_reproduced_from_phase9":True,
            "formation_censors":dict(Counter(r["compatibility"] for r in records)),
            "ciks_with_dated_sic2":len({r["cik"] for r in records if r["sic2"]}),"dated_sic_inputs":sics,
            "qualifying_weeks_by_year":dict(Counter(days[t].year for t in valid)),"weekly_binary_counts":summary,
            "correlation_fields":[*FEATURES,"composite_score"],"equal_date_spearman":np.nanmean(diagnostic,axis=0).tolist(),
            "roster_sha256":file_hash(roster),"matches_sha256":file_hash(match),"phase9_action_sha256":p["actions_sha256"],
            "exact_original_formation_and_arm_weights_verified":True,
            "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}
    from alpha_engine.features.conditional_paths import save_json
    save_json(dest,result)
    ledger(B,"corrected_control_formation",{"passed":accepted,"coverage_sha256":file_hash(dest),
        "protocol_sha256":protocol["sha256"],"same_original_formations_and_arm_weights":True,
        "corrected_matches_joined_to_outcomes_at_gate":0})
    return result


if __name__=="__main__":
    print(json.dumps({k:v for k,v in formation().items() if k in {"gate_passed","qualifying_weeks","disjoint_21_session_holds"}}))
