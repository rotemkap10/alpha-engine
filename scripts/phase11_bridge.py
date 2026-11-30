"""Reprice the original Phase 9 assignments on aligned opening marks."""
from collections import Counter, defaultdict
from datetime import date
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.phase9_price import dependent_interval
from alpha_engine.features.source import MARKET_PROVIDER, RAW_BASIS, grid
from massive_archive import connect, file_hash, literal, sql_paths
from massive_reference import NORMAL
from massive_coverage import known_conflicts
from massive_acceptance import load
from phase11_data import ID, LOCK, ROOT, market_development_paths, parquet, settings, stage_pin
from phase11_outcomes import ledger
from phase11_reversal import disjoint


def aligned(a,b):
    return (a is not None and b is not None and a>0 and b>0 and
            abs(a-b)<=max(.010000001,.001*min(a,b)))


def provider_inputs(mature,calendar):
    days,_,ix=calendar
    request={}
    for r in mature:
        end=ix[r["exit"]]
        begin=ix[r["entry"]]
        key=(r["security_id"],r["event"])
        if key not in request:
            request[key]=r
    roster=[{"sid":r["security_id"],"ticker":r["ticker"],"cik":r["cik"],"event":r["event"],
             "entry":r["entry"],"exit":r["exit"],"old_compatible":r["path_5"]=="compatible"} for r in request.values()]
    marks=set()
    for r in roster:
        for d in days[ix[r["entry"]]:ix[r["exit"]]+1]:
            marks.add((r["sid"],r["ticker"],d))
            marks.add(("seed-iwm","IWM",d))
    inputs=pa.Table.from_pylist([{"sid":s,"ticker":t,"session":d} for s,t,d in sorted(marks)])
    cohort=pa.Table.from_pylist(roster)
    paths=sql_paths([p for p in market_development_paths() if p.stem>="2020-01"])
    with connect() as con:
        con.register("needed",inputs)
        con.register("cohort",cohort)
        con.register("conflicts",known_conflicts())
        segment_rows=con.execute(f"""SELECT a.sid,a.event,count(DISTINCT w.segment)
            FROM cohort a JOIN read_parquet({literal(ID)}) w ON a.cik=w.cik AND a.ticker=w.ticker
            AND a.event>=w.ref_session AND a.event<w.end_day
            JOIN read_parquet({literal(ID)}) x ON x.segment=w.segment AND a.exit>=x.ref_session AND a.exit<x.end_day
            GROUP BY a.sid,a.event""").fetchall()
        common={ (sid,d) for sid,d,num in segment_rows if num==1 }
        results=con.execute(f"""SELECT p.ticker,p.session,p.open FROM read_parquet({paths}) p
          JOIN (SELECT DISTINCT ticker,session FROM needed) k USING(ticker,session)
          LEFT JOIN conflicts u ON u.ticker=p.ticker AND u.session=p.session
          WHERE p.session<DATE '{LOCK}' AND p.valid_ohlcv AND p.valid_window_start AND u.ticker IS NULL
          QUALIFY count(*) OVER(PARTITION BY p.ticker,p.session)=1""").fetchall()
        actions=con.execute(f"""SELECT ticker,effective_session FROM read_parquet(
          {sql_paths([NORMAL/'splits.parquet',NORMAL/'dividends.parquet'])},union_by_name=true)
          WHERE effective_session<DATE '{LOCK}' AND (action_kind='splits' OR detail IS NULL OR detail<>'recurring')""").fetchall()
    blocked=defaultdict(set)
    for t,d in actions:
        blocked[t].add(d)
    new={(t,d):v for t,d,v in results}
    cfg=settings()
    with Store(cfg.data_dir,cfg.batch_size,resources=cfg.storage,read_only=True) as store:
        store.db.register("phase11_bridge_asks",inputs)
        old=store.db.execute("""SELECT p.security_id,p.session,p.open FROM daily_prices p
          JOIN (SELECT DISTINCT sid,session FROM phase11_bridge_asks) k
          ON p.security_id=k.sid AND p.session=k.session
          WHERE p.provider=? AND p.adjustment=? AND p.currency='USD' AND p.session<? AND p.open>0 AND p.volume>0
          AND isfinite(p.open) AND p.payload_sha256 IS NOT NULL""",[MARKET_PROVIDER,RAW_BASIS,LOCK]).fetchall()
    older={(s,d):v for s,d,v in old}
    verified={}
    status={}
    for r in roster:
        k=r["sid"],r["event"]
        e,x=r["entry"],r["exit"]
        stock=r["ticker"]
        span=days[ix[e]:ix[x]+1]
        why="jointly_compatible"
        if not r["old_compatible"]:
            why="original_compatibility_censor"
        elif k not in common:
            why="no_stable_dated_joint_class"
        elif any(d in blocked[stock] or d in blocked["IWM"] for d in span):
            why="action_basis_unreconciled"
        elif any((stock,d) not in new or ("IWM",d) not in new for d in span):
            why="massive_path_absent"
        elif not all(aligned(older.get((sid,d)),new.get((t,d))) for sid,t in ((r["sid"],stock),("seed-iwm","IWM"))
                     for d in (e,x)):
            why="open_marks_disagree_or_missing"
        status[k]=why
        if why=="jointly_compatible":
            verified[k]=(older[r["sid"],e],older[r["sid"],x],new[stock,e],new[stock,x],
                         older["seed-iwm",e],older["seed-iwm",x],new["IWM",e],new["IWM",x])
    return status,verified


def run():
    start=perf_counter()
    dest=ROOT/"paired_phase9_results.json"
    if dest.exists():
        return load(dest)
    prior=ROOT.parent/"phase9"
    path=prior/"reversal_roster.parquet"
    expected=load(prior/"reversal_formation_pin.json")["roster_sha256"]
    if expected!=file_hash(path):
        raise ValueError("Frozen Phase 9 roster changed")
    rows=pq.ParquetFile(path).read().to_pylist()
    matured=[r for r in rows if r["maturity"] and r["maturity"]<LOCK]
    if any(r["event"]>=LOCK for r in rows):
        raise ValueError("Phase 9 input exceeded development clock")
    calendar=grid(date(2019,8,1),LOCK)
    status,marks=provider_inputs(matured,calendar)
    def index(arm):
        return {(r["event"],r["matched_to"]):r for r in matured if r["arm"]==arm}
    matched=index("A")
    other=index("B")
    selected=[]
    for k in sorted(matched.keys()&other.keys()):
        a,b=matched[k],other[k]
        i,j=(a["security_id"],a["event"]),(b["security_id"],b["event"])
        if i in marks and j in marks:
            selected.append((a,b,i,j))
    ix=calendar[2]
    dates={a["event"] for a,b,i,j in selected}
    hold=disjoint([ix[d] for d in dates],5)
    n=len({a["cik"] for a,b,i,j in selected})
    accepted=len(selected)>=500 and n>=100 and len(dates)>=60 and hold>=30
    inventory=load(ROOT.parent/"massive_developer"/"historical_coverage.json")
    extra={"registered_pairs":len(matched.keys()&other.keys()),"jointly_compatible_pairs":len(selected),
           "dates":len(dates),"issuers":n,"disjoint_holds":hold,"unique_issue_path_censors":dict(Counter(status.values())),
           "paired_development_structural_coverage":inventory["conditionally_matched_issue_coverage"],
           "new_massive_full_market_structural_coverage":inventory["massive_conditional"]["paths"],
           "threshold":"greater of 0.01 USD or 10 bps, at both endpoints and IWM",
           "gate_passed":accepted,"return_values_read":0}
    frozen=[{"decision":a["event"],"security_a":a["security_id"],"security_b":b["security_id"],
             "cik_a":a["cik"],"cik_b":b["cik"],"entry":a["entry"],"exit":a["exit"]} for a,b,i,j in selected]
    gatefile=ROOT/"paired_phase9_roster.parquet"
    if selected:
        parquet(gatefile,pa.Table.from_pylist(frozen))
    sav=ROOT/"paired_phase9_coverage.json"
    save_json(sav,extra)
    pin=stage_pin("paired_phase9",{"old_formation_sha256":expected,
              "paired_structural_roster_sha256":file_hash(gatefile) if selected else None,
              "coverage_sha256":file_hash(sav)})
    ledger("phase9_provider_bridge","outcome_gate",{"passed":accepted,"pin":pin})
    if not accepted:
        result={**extra,"decision":"inconclusive_gate","strategy_holdout_rows":0}
        save_json(dest,result)
        return result
    outcomes=[]
    def legs(mark):
        x=marks[mark]
        return [x[k+1]/x[k]-1 for k in (0,2,4,6)]
    for base,(a,b,i,j) in zip(frozen,selected,strict=True):
        v,w=legs(i),legs(j)
        outcomes.append({**base,"alpaca_a":v[0],"massive_a":v[1],"alpaca_b":w[0],"massive_b":w[1],
                        "alpaca_iwm":v[2],"massive_iwm":v[3]})
    pqfiles=ROOT/"paired_phase9_outcomes.parquet"
    parquet(pqfiles,pa.Table.from_pylist(outcomes))
    grouped=defaultdict(list)
    for r in outcomes:
        grouped[r["decision"]].append(r)
    d=[ix[r["decision"]] for r in outcomes]
    p=[r["cik_a"] for r in outcomes]
    q=[r["cik_b"] for r in outcomes]
    effects={}
    signals={}
    def eq(name):
        return float(np.mean([np.mean([x[name] for x in v]) for v in grouped.values()]))
    for source in ("alpaca","massive"):
        y=[r[source+"_a"]-r[source+"_b"] for r in outcomes]
        effects[source]=y
        a,bm=eq(source+"_a"),eq(source+"_iwm")
        signals[source]={"block_10":dependent_interval(d,p,q,y,10,20260901),
                         "block_21":dependent_interval(d,p,q,y,21,20260901),
                         "economic_stress":{str(cost):{str(extra_bp):
                            {"net_absolute":a-(cost+extra_bp)/1e4,"net_iwm_relative":a-bm-(cost+extra_bp)/1e4}
                           for extra_bp in (0,10,25,50)} for cost in (40,75,150)}}
    delta=np.asarray(effects["massive"])-effects["alpaca"]
    result={**extra,"return_values_read":len(outcomes),"signals":signals,
            "paired_provider_change_block_10":dependent_interval(d,p,q,delta,10,20260901),
            "paired_provider_change_block_21":dependent_interval(d,p,q,delta,21,20260901),
            "joint_outcomes_sha256":file_hash(pqfiles),"strategy_holdout_rows":0,
            "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}
    save_json(dest,result)
    ledger("phase9_provider_bridge","result",{"sha256":file_hash(dest)})
    return result
