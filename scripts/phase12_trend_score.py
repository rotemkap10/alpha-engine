"""Score the sealed weekly trend study and model its cash-constrained economics."""
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date
from time import perf_counter
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.phase6a_inputs import cited_universe
from alpha_engine.features.research_universe import BENCHMARKS, DEVELOPMENT, LOCK, action_terms, covering_action_window, grid
from alpha_engine.features.source import MARKET_PROVIDER, RAW_BASIS
from massive_acceptance import load
from massive_archive import file_hash
from phase11_data import parquet, settings
from phase11_outcomes import ledger
from phase12_common import B, COSTS, ROOT, TERMINALS, pinned_protocol
from phase12_trend import ARMS, MATCH, WARM, weekly_indices, window

SEED=120028


def opening_panel(store,rows,days,ix):
    if not store.read_only:
        raise ValueError("Trend pricing uses the read-only repository store")
    IDs=sorted({r["security_id"] for r in rows}|{BENCHMARKS["IWM"]})
    lookup={sid:k for k,sid in enumerate(IDs)}
    open_marks=np.full((len(IDs),len(days)),np.nan,dtype=np.float64)
    first=min(r["t"]+1 for r in rows)
    last=max(r["t"]+22 for r in rows)
    if last+1>=len(days) or days[last]>=LOCK:
        raise ValueError("An opening mark would cross the holdout")
    batches=store.db.execute("""SELECT security_id,session,open AS mark FROM daily_prices
        WHERE provider=? AND adjustment=? AND currency='USD' AND security_id IN (SELECT unnest(?::VARCHAR[]))
        AND session BETWEEN ? AND ? AND open>0 AND isfinite(open) AND volume>0 AND isfinite(volume)
        AND payload_sha256 IS NOT NULL""",[MARKET_PROVIDER,RAW_BASIS,IDs,days[first],days[last]]).fetch_record_batch(30_000)
    for batch in batches:
        i=np.fromiter((lookup[x] for x in batch.column(0).to_pylist()),dtype=int)
        t=np.fromiter((ix[x] for x in batch.column(1).to_pylist()),dtype=int)
        open_marks[i,t]=batch.column(2).to_numpy()
    return open_marks,lookup


def path(universe,days,t,row,opens):
    """Keep observed outcomes distinct from modeled mark carry and exit penalties."""
    e,x=t+1,t+22
    w=window(days,t)
    if not w.mature:
        raise ValueError("The selected trend path is immature")
    ticker=row["ticker"]
    sid=row["security_id"]
    benchmark=sid==BENCHMARKS["IWM"]
    span=None if benchmark else universe.identity(sid,days[t-61],days[t])
    if not benchmark and not span:
        raise ValueError("Archived formation identity could not be replayed")
    series=opens[e:x+1].copy()
    filled=np.isfinite(series[0]) and str(days[e]) not in universe.halt_sessions
    last=x if benchmark else min(x,bisect_right(days,span.last.day)-1)
    if last<e or not filled:
        return np.zeros(22),False,False,None
    official=() if benchmark else universe.official.get(span.cik,())
    actions=universe.actions.get(ticker,())
    def terms(q):
        scope=covering_action_window(actions,days[e],days[q])
        changes,reasons=action_terms(scope,official,days[e],days[q],formation=False)
        return changes,reasons
    changes,reasons=terms(last)
    if reasons:
        changes,reasons_at_entry=terms(e)
        if reasons_at_entry:
            return np.zeros(22),False,False,None
        for q in range(e+1,last+1):
            nxt,unclear=terms(q)
            if unclear:
                last=q-1
                break
            changes=nxt
    shares=1.
    splits={a.session:a.new_shares_per_old_share for a in changes}
    raw_entry=series[0]
    exit_halt=str(days[x]) in universe.halt_sessions
    observed_full=(last==x and not exit_halt and np.isfinite(series).all())
    final_missing=(last<x or not np.isfinite(series[-1])) and not exit_halt and not benchmark
    previous=1.
    for j,d in enumerate(days[e:x+1]):
        shares*=splits.get(d,1.)
        if e+j<=last and not (e+j==x and exit_halt) and np.isfinite(series[j]):
            previous=series[j]*shares/raw_entry
        series[j]=previous
    actual=previous-1 if observed_full else None
    if row["compatibility"]=="compatible" and actual is None:
        raise ValueError("A previously compatible trend path is missing a sourced market mark")
    return series,True,final_missing,actual


def quantile(x,w,p):
    order=np.argsort(x,kind="stable")
    weight=w[order]
    return float(np.interp(p,(np.cumsum(weight)-weight/2)/weight.sum(),x[order]))


def inference(dates,issuer,values,wa,wb,block,*,other=None):
    """Shared calendar and issuer weights preserve cross-arm overlap and matched donors."""
    unique,dt=np.unique(dates,return_inverse=True)
    if not len(unique):
        return None
    _,inv=np.unique(np.r_[issuer,other] if other is not None else issuer,return_inverse=True)
    first=inv[:len(issuer)]
    second=inv[len(issuer):] if other is not None else first
    def means(draw):
        a=wa*draw
        first_mean=np.bincount(dt,a*values)/np.bincount(dt,a)
        if wb is None:
            return first_mean
        b=wb*draw
        return first_mean-np.bincount(dt,b*values)/np.bincount(dt,b)
    point=means(np.ones(len(dates)))
    tids=unique//block
    rng=np.random.default_rng(SEED+block)
    draws=np.empty(999)
    for j in range(len(draws)):
        iw=rng.exponential(size=inv.max()+1)
        tw=rng.exponential(size=tids.max()+1)
        draw=iw[first]*np.where(first==second,1.,iw[second])
        draws[j]=np.average(means(draw),weights=tw[tids])
    return {"mean":float(point.mean()),"median_calendar_date":float(np.median(point)),"date_count":len(unique),
            "issuer_count":int(inv.max()+1),"ci95":np.quantile(draws,[.025,.975]).tolist(),
            "ci97_5":np.quantile(draws,[.0125,.9875]).tolist(),"draws":len(draws),"block_sessions":block,
            "mde_80_pct":float(2.8*draws.std(ddof=1))}


def observed_events(rows,asset,market,t):
    arms={}
    finite=np.isfinite(asset)&np.isfinite(market)
    for arm in ARMS:
        weights=np.asarray([r[arm] for r in rows])
        mask=finite&(weights>0)
        _,group=np.unique(t[mask],return_inverse=True)
        w=weights[mask]
        w=w/np.bincount(group,w)[group] / (group.max()+1)
        y=asset[mask]
        rel=y-market[mask]
        arms[arm]={"assigned":int((weights>0).sum()),"observed":int(mask.sum()),"dates":int(group.max()+1),
            "censors":dict(Counter(r["compatibility"] for r,m in zip(rows,(weights>0)&~finite,strict=True) if m)),
            "gross_absolute":float(w@y),"gross_iwm_relative":float(w@rel),
            "initial_weight_unobserved":float(weights[~finite].sum()/len(np.unique(t))),
            "costs":{str(cost):{"net_absolute":float(w@y-cost/10_000),"net_relative":float(w@rel-cost/10_000),
                "median_absolute":quantile(y,w,.5)-cost/10_000,"median_relative":quantile(rel,w,.5)-cost/10_000,
                "p05_absolute":quantile(y,w,.05)-cost/10_000,"p05_relative":quantile(rel,w,.05)-cost/10_000,
                "positive_absolute_fraction":float(w@(y>cost/10_000)),"positive_relative_fraction":float(w@(rel>cost/10_000)),
                "severe_loss_fraction":float(w@(y-cost/10_000<=-.05))} for cost in COSTS}}
    return arms


def portfolio(days,start,plans,market_open,cost,terminal):
    fees=cost/10_000
    cash=np.repeat(.2,5)
    settled=np.zeros(5)
    held={}
    nav=[]
    utilization=[]
    flow=[]
    skipped=0
    for day in range(start,len(days)):
        cash+=settled
        settled.fill(0)
        sales=0.
        invested=0.
        for sleeve,(entry,exposure,failed,reserve,principal) in list(held.items()):
            age=day-entry
            if age==21:
                payment=principal*(exposure[-1]+terminal*failed)
                settled[sleeve]+=payment
                sales+=payment
                del held[sleeve]
            else:
                invested+=principal*exposure[age]
        pre=float(cash.sum()+settled.sum()+invested+sum(v[3] for v in held.values()))
        buy=0.
        if day in plans:
            sleeve,exposure,failed,fill=plans[day]
            if sleeve in held:
                skipped+=1
            elif fill>0:
                scale=max(0.,min(cash[sleeve],pre/5)/(1+fees))
                reserve=scale*fill*fees
                buy=scale*fill
                cash[sleeve]-=buy+reserve
                invested+=buy
                if buy>0:
                    held[sleeve]=day,exposure,failed,reserve,scale
        if min(cash)<-1e-12:
            raise ValueError("A trend sleeve reused unavailable cash")
        nav.append(pre)
        utilization.append(invested/pre if pre else 0.)
        flow.append((sales+buy)/pre if pre else 0.)
    if held or settled.any():
        raise ValueError("The trend portfolio crosses the maturity lock")
    nav=np.asarray(nav)
    bm=market_open[start:]
    factors=bm[1:]/bm[:-1]-1
    ret=nav[1:]/nav[:-1]-1
    keep=np.isfinite(factors)&np.isfinite(ret)
    beta=float(np.cov(factors[keep],ret[keep],ddof=1)[0,1]/np.var(factors[keep],ddof=1)) if keep.sum()>2 else None
    return {"total":float(nav[-1]-1),"max_drawdown":float(np.min(nav/np.maximum.accumulate(np.r_[1,nav])[1:]-1)),
            "capital_mean":float(np.mean(utilization)),"capital_max":float(max(utilization)),
            "traded_notional_per_nav":float(sum(flow)),"market_beta":beta,"blocked_sleeve_entries":skipped},nav


def make_plan(weights,paths,filled,missing,sleeve):
    total=weights@paths
    return sleeve,total,float(weights@(paths[:,-1]*missing)),float(weights@filled)


def chronology_slices(days,start,nav,benchmark):
    result={}
    ys=np.asarray([d.year for d in days[start:]])
    for y in (2020,2021,2022):
        j=np.flatnonzero(ys==y)
        a=j[0]-1
        own=nav[j[-1]]/(nav[a] if a>=0 else 1)-1
        iwm=benchmark[j[-1]]/(benchmark[a] if a>=0 else 1)-1
        result[str(y)]={"net_absolute":float(own),"funded_gross_iwm":float(iwm),"net_iwm_relative":float(own-iwm)}
    return result


def evaluate():
    protocol=pinned_protocol(B)
    dest=ROOT/"trend_verified_results.json"
    if dest.exists():
        return load(dest)
    start_time=perf_counter()
    cov=ROOT/"trend_verified_coverage.json"
    coverage=load(cov)
    if not coverage["gate_passed"]:
        return {"decision":"inconclusive_coverage_gate","forward_outcomes_read":0}
    roster=ROOT/"trend_verified_roster.parquet"
    matchfile=ROOT/"trend_verified_matches.parquet"
    if file_hash(roster)!=coverage["roster_sha256"] or file_hash(matchfile)!=coverage["matches_sha256"]:
        raise ValueError("A frozen roster or comparator changed")
    ledger(B,"corrected_control_formation",{"passed":True,"coverage_sha256":file_hash(cov),
        "protocol_sha256":protocol["sha256"],"same_original_formations_and_arm_weights":True,
        "corrected_matches_joined_to_outcomes_at_gate":0})
    ledger(B,"corrected_control_numerical_stage",{"maturity_before":LOCK.isoformat(),"roster_sha256":file_hash(roster)})
    rows=[r for r in pq.read_table(roster).to_pylist() if r["qualified_week"]]
    calendar=grid(WARM,LOCK)
    days,_,ix=calendar
    if any(not window(days,r["t"]).mature or days[r["t"]]!=r["decision"] for r in rows):
        raise ValueError("Formation does not respect the 21-session holdout")
    app=settings()
    universe=cited_universe(app)
    with Store(app.data_dir,app.batch_size,resources=app.storage,read_only=True) as store:
        opens,sids=opening_panel(store,rows,days,ix)
    iwmsid=BENCHMARKS["IWM"]
    market_open=opens[sids[iwmsid]]
    slots={t:j%5 for j,t in enumerate(weekly_indices(days))}
    by_t=defaultdict(list)
    for j,r in enumerate(rows):
        by_t[r["t"]].append(j)
    asset=np.full(len(rows),np.nan)
    market=asset.copy()
    lastmark=asset.copy()
    filled=np.zeros(len(rows),dtype=bool)
    terminal=filled.copy()
    plans={a:{} for a in (*ARMS,"market")}
    for t,idx in sorted(by_t.items()):
        known={"ticker":"IWM","security_id":iwmsid,"compatibility":"compatible"}
        curve,f,m,r=path(universe,days,t,known,market_open)
        plans["market"][t+1]=slots[t],curve,0.,float(f)
        market[idx]=r
        paths=[]
        for j in idx:
            row=rows[j]
            series,fill,miss,ret=path(universe,days,t,row,opens[sids[row["security_id"]]])
            paths.append(series)
            filled[j]=fill
            terminal[j]=miss
            if fill:
                lastmark[j]=series[-1]-1
            if row["compatibility"]=="compatible":
                asset[j]=ret
        paths=np.asarray(paths)
        for name in ARMS:
            order=np.asarray([rows[j][name] for j in idx])
            plans[name][t+1]=make_plan(order,paths,filled[idx],terminal[idx],slots[t])
    if np.isfinite(asset).sum()!=sum(r["compatibility"]=="compatible" for r in rows):
        raise ValueError("Post-price observed count diverged from the frozen compatibility gate")
    t=np.asarray([r["t"] for r in rows])
    issuers=np.asarray([r["cik"] for r in rows])
    w0=np.asarray([r["composite"] for r in rows]); w1=np.asarray([r["momentum"] for r in rows])
    active=np.isfinite(asset)&((w0>0)|(w1>0))
    rel=asset-market
    def test(mask,block=21):
        k=active&mask
        return inference(t[k],issuers[k],rel[k],w0[k],w1[k],block)
    period=np.asarray([days[j] for j in t],dtype=object)
    non_covid=(period<date(2020,2,24))|(period>date(2020,6,30))
    by_year={str(y):test(np.asarray([d.year==y for d in period])) for y in (2020,2021,2022)}
    primary={"21":test(active),"42":test(active,42),"annual":by_year,"without_acute_2020":test(non_covid),
             "without_2022":test(period<date(2022,1,1))}
    key={(r["t"],r["security_id"]):j for j,r in enumerate(rows)}
    pair=[(key[(r["t"],r["signal"])],key[(r["t"],r["control"])]) for r in pq.read_table(matchfile).to_pylist()]
    joint=np.asarray([(a,b) for a,b in pair if np.isfinite(rel[[a,b]]).all()])
    matched={"pairs_formed":len(pair),"jointly_observed":len(joint)}
    if len(joint):
        a,b=joint.T
        matched.update({str(block):inference(t[a],issuers[a],rel[a]-rel[b],np.ones(len(a)),None,block,other=issuers[b]) for block in (21,42)})
        matched["predecision_mean_balance_signal_minus_donor"]={field:float(np.mean([rows[i][field]-rows[j][field] for i,j in pair]))
                                                                  for field in (*MATCH,"momentum_percentile","trend_score")}
        matched["exact_dated_sic2_match"]=all(rows[i]["sic2"]==rows[j]["sic2"] for i,j in joint)
    start=next(j for j,d in enumerate(days) if d>=DEVELOPMENT)
    funded_iwm,bnav=portfolio(days,start,plans["market"],market_open,0,0)
    navs={}
    for cost in COSTS:
        by_scenario={}
        for penalty in TERMINALS:
            group={}
            for arm in ARMS:
                diag,nav=portfolio(days,start,plans[arm],market_open,cost,penalty)
                diag["net_minus_funded_gross_iwm"]=diag["total"]-funded_iwm["total"]
                if cost==75 and penalty==0:
                    diag["years"]=chronology_slices(days,start,nav,bnav)
                group[arm]=diag
            by_scenario[str(penalty)]=group
        navs[str(cost)]=by_scenario
    def without(source,ok):
        return {e:v for e,v in source.items() if ok(days[e-1])}
    def exclude_portfolio(ok):
        b=portfolio(days,start,without(plans["market"],ok),market_open,0,0)[0]
        result={}
        for name in ("composite","momentum"):
            arm=portfolio(days,start,without(plans[name],ok),market_open,75,0)[0]
            result[name]={**arm,"net_minus_funded_gross_iwm":arm["total"]-b["total"]}
        return result
    sensitivities={"without_acute_2020":exclude_portfolio(lambda d:not date(2020,2,24)<=d<=date(2020,6,30)),
                   "without_2022":exclude_portfolio(lambda d:d.year!=2022)}
    path_output=ROOT/"trend_outcomes.parquet"
    pq_schema=pa.schema([("decision",pa.date32()),("entry",pa.date32()),("exit",pa.date32()),("maturity",pa.date32()),
        ("security_id",pa.string()),("cik",pa.int64()),("path_status",pa.string()),("gross_absolute",pa.float64()),
        ("iwm_gross",pa.float64()),("modeled_last_reliable_return",pa.float64()),("modeled_entry_filled",pa.bool_()),
        ("terminal_stress_applies",pa.bool_())])
    out=[{"decision":r["decision"],"entry":days[r["t"]+1],"exit":days[r["t"]+22],"maturity":days[r["t"]+23],"security_id":r["security_id"],
          "cik":r["cik"],"path_status":r["compatibility"],"gross_absolute":float(asset[j]) if np.isfinite(asset[j]) else None,
          "iwm_gross":float(market[j]),"modeled_last_reliable_return":float(lastmark[j]) if filled[j] else None,
          "modeled_entry_filled":bool(filled[j]),"terminal_stress_applies":bool(terminal[j])} for j,r in enumerate(rows)]
    replay=ROOT/"trend_score_replay.tmp.parquet"
    parquet(replay,pa.Table.from_pylist(out,schema=pq_schema))
    same_prices=file_hash(replay)==file_hash(path_output)
    if not same_prices:
        raise ValueError("The matched-diagnostic repair changed the observed or hypothetical path export")
    replay.unlink()
    p=primary["21"]
    selected=navs["75"]["0"]["composite"]
    economically_good=all(o["composite"]["total"]>0 and o["composite"]["net_minus_funded_gross_iwm"]>0 for o in navs["75"].values())
    direction=matched.get("21",{}).get("mean",0)>0
    robust_negative=p["ci95"][1]<0 and primary["42"]["ci95"][1]<0
    if p["mean"]>=.005 and p["ci97_5"][0]>0 and primary["42"]["ci95"][0]>0 and economically_good and direction:
        decision="advance_conditional_forecasting"
    elif robust_negative or p["mean"]<=0 and selected["total"]<0:
        decision="abandon"
    else:
        decision="inconclusive"
    output={"decision":decision,"primary_matched_basket_contrast":primary,"matched_trajectory_diagnostic":matched,
        "events":observed_events(rows,asset,market,t),"funded_iwm_gross":funded_iwm,"funded_portfolios":navs,
        "portfolio_time_sensitivity":sensitivities,"outcome_rows":len(out),"observed_asset_returns":int(np.isfinite(asset).sum()),
        "modeled_entry_filled":int(filled.sum()),"unresolved_terminal_scenarios_applied":int(terminal.sum()),
        "outcomes_sha256":file_hash(path_output),"last_maturity":max(r["maturity"] for r in out),"holdout_returns_read":0,
        "runtime_seconds":round(perf_counter()-start_time,3),"peak_rss_bytes":peak_rss_bytes()}
    original=load(ROOT/"trend_results.json")
    stable_sections=("decision","primary_matched_basket_contrast","events","funded_iwm_gross","funded_portfolios",
                     "portfolio_time_sensitivity","outcomes_sha256")
    if not all(json.loads(json.dumps(output[k],default=str))==original[k] for k in stable_sections):
        raise ValueError("The matched-diagnostic repair changed a primary or portfolio result")
    output["original_event_and_portfolio_outputs_unchanged"]=True
    output["original_result_sha256"]=file_hash(ROOT/"trend_results.json")
    save_json(dest,output)
    ledger(B,"corrected_diagnostic_result",{"decision":decision,"result_sha256":file_hash(dest),
        "primary_and_portfolios_unchanged":True,"holdout_returns_read":0})
    return output


if __name__=="__main__":
    result=evaluate()
    print(json.dumps({"decision":result["decision"],"primary":result.get("primary_matched_basket_contrast",{}).get("21")}))
