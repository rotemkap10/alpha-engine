"""Close-to-close labels, segregated sleeves and prespecified Phase 11 inference."""
from collections import Counter, defaultdict
from datetime import date, datetime, UTC
from hashlib import sha256
from time import perf_counter
import fcntl
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from massive_acceptance import load
from massive_archive import file_hash
from phase11_data import ROOT, DEV, LOCK, COSTS, SCENARIOS, compatible, parquet, prepare_panel, stage_pin
from phase11_reversal import VALID, disjoint


def ledger(trial,stage,evidence):
    """Append one idempotent stage record and pin inputs before touching outcomes."""
    ROOT.mkdir(parents=True,exist_ok=True,mode=0o700)
    path=ROOT/"trial_ledger.jsonl"
    with path.open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.seek(0)
        prior=[json.loads(line) for line in f]
        obj={"trial":trial,"stage":stage,"evidence":evidence}
        seen=[r for r in prior if (r["trial"],r["stage"])==(trial,stage)]
        if seen and any({k:r[k] for k in obj}!=obj for r in seen):
            raise ValueError("An append-only trial stage cannot be rewritten")
        if not seen:
            f.write(json.dumps({**obj,"recorded_at":datetime.now(UTC).isoformat()},sort_keys=True)+"\n")
            f.flush()


def mark_panel(panel,t,indices):
    """Return marks for scheduled ages e..x without replacing execution observations."""
    indices=np.asarray(indices,dtype=int)
    n=len(panel["days"])
    if t+12>=n or not len(indices):
        return np.empty((0,11)),np.empty(0,dtype=bool),np.empty(0,dtype=bool),[]
    e,x=t+1,t+11
    prices=panel["marks"]["close"][indices,e:x+1].astype(float).copy()
    arr=panel["actions"]["bad"][indices,e+1:x+1].copy()
    fill=np.isfinite(prices[:,0]) & (e not in panel["actions"]["halt_sessions"])
    fully=np.isfinite(prices).all(axis=1) & fill & ~arr.any(axis=1) & (x not in panel["actions"]["halt_sessions"])
    actions=[]
    for j in np.flatnonzero(arr.any(axis=1)):
        first=np.flatnonzero(arr[j])+1
        term=panel["actions"]["cash_terms"].get((int(indices[j]),e+int(first[0])))
        if len(first)==1 and term and fill[j] and x not in panel["actions"]["halt_sessions"]:
            prices[j,first[0]:]=term["amount"]
            fully[j]=True
            actions.append((int(indices[j]),term["case"]))
        else:
            prices[j,first[0]:]=np.nan
    if x in panel["actions"]["halt_sessions"]:
        prices[:,10]=np.nan
    for a in range(1,11):
        prices[:,a]=np.where(np.isfinite(prices[:,a]),prices[:,a],prices[:,a-1])
    prices[~fill]=np.nan
    with np.errstate(invalid="ignore",divide="ignore"):
        mult=prices/prices[:,[0]]
    return mult,fill,fully,actions


def rows_returns(panel,rows):
    by_day=defaultdict(list)
    for r in rows:
        by_day[r["t"]].append(r)
    outcomes=[]
    for t,cohort in sorted(by_day.items()):
        idx=sorted({r["i"] for r in cohort})
        if t+12>=len(panel["days"]):
            outcomes.extend({**r,"asset":None,"iwm":None,"last_scenario_return":None,"observed_action":None}
                            for r in cohort)
            continue
        marks,has,valid,terminal=mark_panel(panel,t,idx)
        term=dict(terminal)
        lookup={i:j for j,i in enumerate(idx)}
        market=panel["marks"]["close"][-1]
        m=(float(market[t+11])/float(market[t+1])-1) if np.isfinite(market[[t+1,t+11]]).all() else None
        for r in cohort:
            j=lookup[r["i"]]
            if bool(valid[j])!=(r["compatibility"] in VALID):
                raise ValueError("Opening the frozen close paths changed the prior compatibility mask")
            outcomes.append({**r,"asset":float(marks[j,-1]-1) if valid[j] else None,"iwm":m,
                             "last_scenario_return":float(marks[j,-1]-1) if has[j] else None,
                             "observed_action":term.get(r["i"])})
    return outcomes


def draw_summary(items,block=20):
    """Each item is date, first issuer, second issuer and signed contrast."""
    if not items:
        return None
    t=np.array([r[0] for r in items],int)
    first=np.array([r[1] for r in items],int)
    second=np.array([r[2] for r in items],int)
    y=np.array([r[3] for r in items],float)
    ids,inverse=np.unique(np.r_[first,second],return_inverse=True)
    i,j=np.split(inverse,2)
    ti,da=np.unique(t,return_inverse=True)
    denominator=np.bincount(da)
    base=np.bincount(da,y)/denominator
    rng=np.random.default_rng(110027+block)
    d=[]
    for _ in range(999):
        w=rng.exponential(size=len(ids))
        calendar=rng.exponential(size=int(t.max())//block+1)
        pair=w[i]*np.where(i==j,1,w[j])
        means=np.bincount(da,pair*y)/np.bincount(da,pair)
        d.append(float(np.average(means,weights=calendar[ti//block])))
    se=float(np.std(d,ddof=1))
    return {"pairs":len(t),"dates":len(ti),"disjoint_holds":disjoint(t.tolist()),"issuer_count":len(ids),
            "equal_date_effect":float(base.mean()),"standard_error":se,"interval_95":np.quantile(d,[.025,.975]).tolist(),
            "interval_97_5":np.quantile(d,[.0125,.9875]).tolist(),"mde_80_percent":2.8*se,"block_sessions":block}


def stratified_fingerprint(rows,name):
    seen=[r for r in rows if r["asset"] is not None and r.get("iwm") is not None]
    if not seen:
        return None
    k=np.asarray([r["t"] for r in seen])
    ti,day=np.unique(k,return_inverse=True)
    c=np.asarray([r["cik"] for r in seen])
    ci,ix=np.unique(c,return_inverse=True)
    threshold=np.asarray([r[name] for r in seen],bool)
    y=np.asarray([r["asset"]-r["iwm"] for r in seen])
    if name=="common":
        threshold=~threshold
    d1=np.bincount(day[threshold],minlength=len(ti))>0
    d0=np.bincount(day[~threshold],minlength=len(ti))>0
    if min(d1.sum(),d0.sum())<30:
        return {"status":"insufficient_distinct_dates","first_dates":int(d1.sum()),"second_dates":int(d0.sum())}
    rng=np.random.default_rng(110027)
    def contrast(w,v):
        wt=w[ix]
        a=[]
        for mask,supported in ((threshold,d1),(~threshold,d0)):
            x=np.bincount(day[mask],(y*wt)[mask],minlength=len(ti))[supported]
            share=np.bincount(day[mask],wt[mask],minlength=len(ti))[supported]
            a.append(np.average(x/share,weights=v[ti[supported]//20]))
        return float(a[0]-a[1])
    blocks=int(ti.max())//20+1
    q=[contrast(rng.exponential(size=len(ci)),rng.exponential(size=blocks)) for _ in range(999)]
    return {"effect":contrast(np.ones(len(ci)),np.ones(blocks)),"interval_95":np.quantile(q,[.025,.975]).tolist(),
            "first_dates":int(d1.sum()),"second_dates":int(d0.sum()),"issuer_count":len(ci)}


def paired(rows,left,right):
    target={(r["t"],r["i"]):r for r in rows if r["arm"]==left}
    matched=[]
    for r in rows:
        if r["arm"]!=right:
            continue
        a=target.get((r["t"],r["links_to"]))
        if a and r["asset"] is not None and a["asset"] is not None:
            matched.append((a,r))
    return matched


def net_arm(rows):
    observed=[x for x in rows if x["asset"] is not None and x["iwm"] is not None]
    if not observed:
        return {"candidates":len(rows),"observation_count":0}
    dt=np.asarray([r["t"] for r in observed],int)
    _,day=np.unique(dt,return_inverse=True)
    y=np.asarray([r["asset"] for r in observed])
    rel=y-np.asarray([r["iwm"] for r in observed])
    def w_mean(x):
        return float(np.mean(np.bincount(day,x)/np.bincount(day)))
    return {"candidates":len(rows),"observation_count":len(y),"dates":int(day.max()+1),
            "censors":dict(Counter(r["compatibility"] for r in rows)),
            "gross_absolute":w_mean(y),"gross_relative":w_mean(rel),"median_absolute":float(np.median(y)),
            "median_relative":float(np.median(rel)),"absolute_5pct":float(np.quantile(y,.05)),
            "relative_5pct":float(np.quantile(rel,.05)),
            "cost_stress":{str(bp):{"absolute":w_mean(y)-bp/1e4,"relative":w_mean(rel)-bp/1e4,
                "positive_fraction":w_mean(y>bp/1e4),"benchmark_beat_fraction":w_mean(rel>bp/1e4),
                "severe_loss_fraction":w_mean(y-bp/1e4<=-.05)} for bp in COSTS}}


def pair_metrics(pairs,exclude=None):
    a=[(x["t"],x["cik"],y["cik"],x["asset"]-y["asset"]) for x,y in pairs if not exclude or not exclude(x)]
    return {str(b):draw_summary(a,b) for b in (20,40)}


def sleeve_portfolio(panel,allocations,cost,penalty,*,settle_next_session=True):
    """One cash account per cohort modulo ten and a fee reserve per filled allocation."""
    days=panel["days"]
    start=next(i for i,d in enumerate(days) if d>=DEV)
    fee=cost*1e-4
    cash=np.full(10,.1)
    held={}
    nav=[]
    use=[]
    turnover=[]
    marks=panel["marks"]["close"][-1]
    receivable=np.zeros(10)
    for day in range(start,len(days)):
        cash+=receivable
        receivable.fill(0)
        flow=0.
        invest=0.
        occupied=0.
        for sleeve,(exposure,reserve,since,terminal) in list(held.items()):
            age=day-since
            if age==10:
                proceeds=receivable if settle_next_session else cash
                proceeds[sleeve]+=terminal
                flow+=terminal
                del held[sleeve]
            else:
                occupied+=exposure[age]
        outstanding=sum(v[1] for v in held.values())
        pre=cash.sum()+occupied+outstanding+receivable.sum()
        t=day-1
        order=allocations.get(t)
        if order is not None and day+11<len(days) and len(order[0]):
            sleeve=day%10
            if sleeve in held:
                raise ValueError("The ten-cohort capital budget attempted to reuse invested cash")
            path,filled,known=order
            notional=max(0.,min(cash[sleeve],pre/10)/(1+fee))
            weight=notional/len(path)
            invest=weight*int(filled.sum())
            if invest:
                reserve=fee*invest
                exposure=np.nansum(path,axis=0)*weight
                terminal=float(np.nansum(path[:,-1]*np.where(known,1,1+penalty))*weight)
                cash[sleeve]-=invest+reserve
                held[sleeve]=exposure,reserve,day,terminal
                occupied+=invest
                outstanding+=reserve
                flow+=invest
        current=float(cash.sum()+occupied+outstanding+receivable.sum())
        if current<-1e-12 or cash.min()<-1e-12:
            raise ValueError("Long-only sleeves borrowed capital")
        nav.append(current)
        use.append(occupied/current if current else 0.)
        turnover.append(flow/pre if pre else 0.)
    if held or receivable.any():
        raise ValueError("Portfolio held a cohort across the lock")
    values=np.asarray(nav,dtype=float)
    ret=np.diff(values,prepend=1.)/np.r_[1.,values[:-1]]
    market=np.asarray(marks[start:],float)
    mm=np.divide(market[1:],market[:-1])-1
    good=np.isfinite(mm)&np.isfinite(ret[1:])
    beta=float(np.cov(mm[good],ret[1:][good],ddof=1)[0,1]/np.var(mm[good],ddof=1)) if good.sum()>2 else None
    return {"total":float(values[-1]-1),"max_drawdown":float(np.min(values/np.maximum.accumulate(np.r_[1.,values])[1:]-1)),
            "mean_capital_usage":float(np.mean(use)),"max_capital_usage":float(max(use)),
            "one_way_turnover_sum":float(sum(turnover)),"iwm_market_beta":beta},values,ret


def portfolio_terminal_mask(panel,t,idx,compatible_mark):
    """Stress unresolved exit economics without treating a common halt as a loss."""
    e,x=t+1,t+11
    actions=panel["actions"]
    if x in actions["halt_sessions"]:
        return np.ones(len(idx),dtype=bool)
    # Keep a separately audited path for economic events that invalidate a vendor mark.
    priced=np.isfinite(panel["marks"]["close"][idx,x])
    out=compatible_mark | priced
    for j,i in enumerate(idx):
        if not compatible_mark[j] and priced[j]:
            for p in np.flatnonzero(actions["bad"][i,e+1:x+1])+e+1:
                kind=actions["labels"].get((i,int(p)),"")
                if "terminal" in kind or "suspension" in kind:
                    out[j]=False
                    break
    return out


def allocations_for(panel,rows,eligible,*,targeted_terminal=False):
    grouped=defaultdict(lambda:defaultdict(list))
    for r in rows:
        if r["arm"]!="all_shocks" and r["t"]+12<len(panel["days"]):
            grouped[r["arm"]][r["t"]].append((r["rank"],r["i"]))
    allq={}
    for arm,dates in grouped.items():
        made={}
        for t,data in dates.items():
            idx=[i for _,i in sorted(data)[:20]]
            m,f,k,_=mark_panel(panel,t,idx)
            if targeted_terminal:
                k=portfolio_terminal_mask(panel,t,idx,k)
            made[t]=(m,f,k)
        allq[arm]=made
    vol={}
    for t in grouped["primary"]:
        idx=np.flatnonzero(eligible[:,t])
        m,f,k,_=mark_panel(panel,t,idx)
        if targeted_terminal:
            k=portfolio_terminal_mask(panel,t,idx,k)
        vol[t]=(m,f,k)
    allq["equal_weight"]=vol
    bench={}
    for t in grouped["primary"]:
        m,f,k,_=mark_panel(panel,t,[-1])
        bench[t]=(m,f,k)
    return allq,bench


def block_daily_difference(a,b,start=0):
    x=np.asarray(a)-np.asarray(b)
    rng=np.random.default_rng(110027)
    ids=(np.arange(len(x))+start)//20
    vals=np.bincount(ids,x)
    cnt=np.bincount(ids)
    used=cnt>0
    vals,cnt=vals[used],cnt[used]
    outs=[]
    for _ in range(999):
        pick=rng.integers(0,len(vals),len(vals))
        outs.append(float(vals[pick].sum()/cnt[pick].sum()))
    return {"mean_daily_difference":float(x.mean()),"interval_95":np.quantile(outs,[.025,.975]).tolist()}


def evaluate_a():
    result_path=ROOT/"a_results.json"
    if result_path.exists():
        return load(result_path)
    start=perf_counter()
    cover=load(ROOT/"a_coverage.json")
    source=ROOT/"a_roster.parquet"
    aux=ROOT/"network_inputs.npz"
    pin=stage_pin("a_formation",{"roster_sha256":file_hash(source),"inputs_sha256":file_hash(aux)})
    ledger("A","outcome_gate",{"passed":cover["gate_passed"],"pin":pin})
    if not cover["gate_passed"]:
        return {"gate_passed":False,"labels_read":0}
    rows=pq.ParquetFile(source).read().to_pylist()
    if any(r["event"]>=LOCK for r in rows):
        raise ValueError("A roster crossed the holdout")
    panel=prepare_panel()
    if any("vwap" in r["arm"] for r in rows) and not cover["vwap_gate_passed"]:
        rows=[r for r in rows if "vwap" not in r["arm"]]
    observed=rows_returns(panel,rows)
    outcome_path=ROOT/"a_close_outcomes.parquet"
    parquet(outcome_path,pa.Table.from_pylist(observed))
    grouped=defaultdict(list)
    for r in observed:
        grouped[r["arm"]].append(r)
    matches=paired(observed,"primary","matched_nonshock")
    sec=paired(observed,"primary","matched_disclosure")
    vwap=paired(observed,"vwap_positive","vwap_matched_low")
    tests={"primary":pair_metrics(matches),"recorded_filing":pair_metrics(sec),
           "vwap":pair_metrics(vwap),"market_stress":stratified_fingerprint(grouped["primary"],"stress"),
           "idio_minus_common":stratified_fingerprint(grouped["primary"],"common")}
    years={str(y):pair_metrics([(a,b) for a,b in matches if a["event"].year==y]) for y in (2020,2021,2022)}
    covid=lambda r:date(2020,3,1)<=r["event"]<=date(2020,4,30)
    sensitivity=pair_metrics(matches,covid)
    with np.load(aux) as f:
        eligibility=f["eligible"]
    groups,benchmark=allocations_for(panel,rows,eligibility)
    portfolio={}
    primary_nav=[]
    for bp in (0,*COSTS):
        trip={}
        for sc in SCENARIOS:
            bmark,bnav,breturns=sleeve_portfolio(panel,benchmark,0,sc,settle_next_session=False)
            one={"market_gross":bmark}
            for name,pick in groups.items():
                effect,nav,ret=sleeve_portfolio(panel,pick,bp,sc,settle_next_session=False)
                effect["net_minus_market_gross"]=effect["total"]-bmark["total"]
                if name=="primary" and bp==75:
                    effect["daily_excess_date_block"]=block_daily_difference(ret,breturns)
                    if sc==0:
                        t0=len(panel["days"])-len(nav)
                        primary_nav=[{"session":d,"primary_nav":float(x),"iwm_gross_nav":float(y)}
                                     for d,x,y in zip(panel["days"][t0:],nav,bnav,strict=True)]
                one[name]=effect
            trip[str(sc)]=one
        portfolio[str(bp)]=trip
    # Event equal-weight and market diagnostics are evaluated only on primary decision dates.
    equal=[]
    market=[]
    for q,m in groups["equal_weight"].items():
        path,_,valid=m
        iw=benchmark[q][0][0,-1]-1
        raw=path[valid,-1]-1
        if len(raw) and np.isfinite(iw):
            equal.append({"asset":float(raw.mean()),"iwm":float(iw),"t":q,"compatibility":"compatible"})
            market.append({"asset":float(iw),"iwm":float(iw),"t":q,"compatibility":"compatible"})
    grouped["equal_weight"]=equal
    grouped["market"]=market
    observed_arms={k:net_arm(v) for k,v in grouped.items()}
    if primary_nav:
        parquet(ROOT/"a_primary_nav.parquet",pa.Table.from_pylist(primary_nav))
    main=tests["primary"]["20"]
    pd=portfolio["75"]["0"]["primary"]
    fingerprints=[tests["recorded_filing"]["20"],tests["market_stress"],tests["idio_minus_common"]]
    passing=(bool(main) and main["equal_date_effect"]>=.005 and main["interval_97_5"][0]>0 and
             all(portfolio["75"][str(x)]["primary"]["net_minus_market_gross"]>0 and
                 portfolio["75"][str(x)]["primary"]["total"]>0 for x in SCENARIOS) and all(
                 f and (f.get("equal_date_effect",f.get("effect",-1)))>0 for f in fingerprints))
    if passing:
        decision="advance_exploratory"
    elif (main and main["interval_95"][1]<0) or (main and main["equal_date_effect"]<=0 and pd["total"]<0):
        decision="abandon"
    else:
        decision="inconclusive"
    result={"gate_passed":True,"decision":decision,"events":observed_arms,"prespecified_tests":tests,
            "primary_years":years,"excluding_march_april_2020":sensitivity,"portfolio":portfolio,
            "market_source":"Massive raw and grouped compatibility, IWM",
            "observation_totals":{"allocations":len(observed),"observed":sum(r["asset"] is not None for r in observed),
              "verified_terminal_allocations":sum(r["observed_action"] is not None for r in observed),
              "ordinary_dividend_allocations":sum(r["t"]+12<len(panel["days"]) and
                  panel["actions"]["ordinary"][r["i"],r["t"]+2:r["t"]+12].any() for r in observed)},
            "cash_and_terminal_scenarios_are_modeled":True,"strategy_holdout_rows_read":0,
            "outcome_sha256":file_hash(outcome_path),"runtime_seconds":round(perf_counter()-start,3),
            "peak_rss_bytes":peak_rss_bytes()}
    save_json(result_path,result)
    ledger("A","result",{"sha256":file_hash(result_path),"decision":decision})
    return result


def verify_cash_settlement(*,targeted_terminal=True):
    """Replay frozen orders with sale proceeds unavailable during the same closing auction."""
    stem="a_portfolio_verified" if targeted_terminal else "a_portfolio_settlement"
    dest=ROOT/(stem+".json")
    if dest.exists():
        return load(dest)
    start=perf_counter()
    prior=ROOT/"a_results.json"
    source=ROOT/"a_roster.parquet"
    aux=ROOT/"network_inputs.npz"
    pin=stage_pin("a_formation",{"roster_sha256":file_hash(source),"inputs_sha256":file_hash(aux)})
    stage="targeted_terminal_replay" if targeted_terminal else "cash_settlement_replay"
    ledger("A",stage,{"pin":pin,"original_result_sha256":file_hash(prior),
        "sale_proceeds_available":"next_session","outcome_selection_changed":False,
        **({"stock_terminal_stress_only":True} if targeted_terminal else {})})
    panel=prepare_panel()
    rows=pq.ParquetFile(source).read().to_pylist()
    with np.load(aux) as data:
        groups,benchmark=allocations_for(panel,rows,data["eligible"],targeted_terminal=targeted_terminal)
    days=[d for d in panel["days"] if d>=DEV]
    def describe(nav,bnav,first,last):
        lo=next(i for i,d in enumerate(days) if d>=first)
        hi=max(i for i,d in enumerate(days) if d<=last)
        base=lo-1
        a=float(nav[hi]/(nav[base] if lo else 1)-1)
        b=float(bnav[hi]/(bnav[base] if lo else 1)-1)
        return {"net_absolute":a,"market_gross":b,"net_minus_market_gross":a-b}

    results={}
    for cost in (0,*COSTS):
        results[str(cost)]={}
        for terminal in SCENARIOS:
            market,bnav,breturns=sleeve_portfolio(panel,benchmark,0,0 if targeted_terminal else terminal)
            out={"market_gross":market}
            for arm,orders in groups.items():
                metrics,nav,ret=sleeve_portfolio(panel,orders,cost,terminal)
                metrics["net_minus_market_gross"]=metrics["total"]-market["total"]
                if arm=="primary" and cost==75:
                    metrics["daily_excess_date_block"]=block_daily_difference(ret,breturns)
                    if terminal==0:
                        metrics["years"]={str(y):describe(nav,bnav,date(y,1,1),date(y,12,31))
                                          for y in (2020,2021,2022)}
                out[arm]=metrics
            results[str(cost)][str(terminal)]=out
    def without_covid(orders):
        return {t:order for t,order in orders.items()
                if not date(2020,3,1)<=panel["days"][t]<=date(2020,4,30)}
    market,_,_=sleeve_portfolio(panel,without_covid(benchmark),0,0)
    shock,_,_=sleeve_portfolio(panel,without_covid(groups["primary"]),75,0)
    shock["net_minus_market_gross"]=shock["total"]-market["total"]
    output={"portfolio":results,"excluding_march_april_2020_decision_cohorts":{"primary":shock,"market_gross":market},
            "execution_assumption":"exit proceeds carried in NAV but unavailable for new closing-auction orders until next session",
            "terminal_stress_scope":"unresolved missing or action-affected stock exits only; fixed gross IWM" if targeted_terminal else "all incomplete paths",
            "decision":load(prior)["decision"],"strategy_holdout_rows_read":0,
            "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}
    save_json(dest,output)
    stage="targeted_terminal_result" if targeted_terminal else "cash_settlement_result"
    ledger("A",stage,{"sha256":file_hash(dest)})
    return output
