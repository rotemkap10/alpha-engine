"""Dated, pre-holdout inputs shared by the structural experiments."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo
import csv
import io
import json
import re
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.source import grid
from massive_acceptance import load
from massive_archive import connect, daily_paths, file_hash, literal, sql_paths
from massive_reference import NORMAL
from massive_coverage import known_conflicts

ROOT=Path("data/reports/phase11")
RAW=Path("data/raw/phase11")
REG=Path("docs/PHASE_11_EXPERIMENT_REGISTRY.md")
LOCK=date(2023,1,1)
WARM=date(2018,8,1)
DEV=date(2020,1,1)
NY=ZoneInfo("America/New_York")
ACTION_LEDGER=Path("config/phase3f_ledger_v1.json")
VW=Path("data/processed/massive_enrichment/development/daily_vwap")
ID=Path("data/processed/massive_developer/development/quality/identity_windows.parquet")
FORMS=("8-K","8-K/A","10-Q","10-Q/A","10-K","10-K/A")
SCENARIOS=(0,-.3,-1.)
COSTS=(40,75,150)


def settings():
    return load_settings(Path("config/settings.yaml"))


def guard(extra=0):
    ROOT.mkdir(parents=True,exist_ok=True,mode=0o700)
    now=sum(p.stat().st_size for base in (ROOT,RAW) for p in base.rglob("*") if p.is_file())
    free=shutil.disk_usage(".").free
    if now+extra>1_000_000_000 or free-extra<20*2**30:
        raise RuntimeError("Phase 11 disk ceiling or free-space reserve would be breached")
    return now,free


def parquet(path,table):
    tmp=path.with_suffix(".partial")
    pq.write_table(table,tmp,compression="zstd",compression_level=3)
    tmp.replace(path)


def stage_pin(name, payload):
    pin=ROOT/(name+"_pin.json")
    obj={"registry_sha256":file_hash(REG),**payload}
    if pin.exists() and load(pin)!=json.loads(json.dumps(obj,default=str)):
        raise ValueError("Frozen source or formation digest changed")
    if not pin.exists():
        save_json(pin,obj)
    return obj


def market_development_paths():
    paths=daily_paths(development=True)
    if not paths or any("locked" in p.parts for p in paths):
        raise ValueError("Unapproved market input path")
    return [p for p in paths if p.stem>=WARM.strftime("%Y-%m")]


def event_session(stamp, days, index, closes, *, earnings):
    """A conservative acceptance proxy with explicit close and late-file handling."""
    local=stamp.astimezone(NY)
    session=local.date()
    j=bisect_left(days,session)
    lag=stamp+timedelta(minutes=15)
    if session in index:
        if local.hour*60+local.minute>=17*60+30 or lag.astimezone(NY).date()!=session:
            j+=1
        elif earnings and lag>closes[index[session]]:
            j+=1
    return j if j<len(days) else None


def session_closes(days):
    import exchange_calendars as ec
    schedule=ec.get_calendar("XNYS",start=str(days[0]-timedelta(days=7)),
                              end=str(days[-1]+timedelta(days=7))).schedule
    return tuple(schedule.loc[d.isoformat(),"close"].to_pydatetime() for d in days)


def filing_records(ciks,days,closes):
    s=settings()
    idx={d:i for i,d in enumerate(days)}
    by_cik=defaultdict(set)
    earnings=defaultdict(list)
    annual=defaultdict(list)
    audit=Counter()
    with Store(s.data_dir,s.batch_size,resources=s.storage,read_only=True) as store:
        rows=store.db.execute("""SELECT cik,accession,form,filed_date,period_end,acceptance_at,items,document_url
          FROM filings WHERE provider='sec' AND filed_date>=DATE '2017-01-01' AND filed_date<DATE '2023-01-01'
          AND cik IN (SELECT unnest(?::BIGINT[])) AND form IN (SELECT unnest(?::VARCHAR[]))""",
          [list(ciks),list(FORMS)]).fetchall()
    for c,acc,form,filed,end,accepted,items,url in rows:
        audit[form]+=1
        if not accepted or accepted.astimezone(NY).date()>=LOCK:
            audit["missing_or_locked_acceptance"]+=1
            continue
        q=event_session(accepted,days,idx,closes,earnings=False)
        if q is not None and accepted.date()>=days[0]:
            by_cik[c].add(q)
        if form=="8-K" and re.search(r"(?<!\d)2\.02(?!\d)",items or ""):
            j=event_session(accepted,days,idx,closes,earnings=True)
            if j is not None and accepted.date()>=days[0] and j+1<len(days):
                earnings[c].append((j,acc,accepted))
                audit["timed_item_2_02"]+=1
        if form=="10-K" and end and url and q is not None:
            annual[c].append({"cik":c,"accession":acc,"form":form,"filed_date":str(filed),"period_end":str(end),
                              "acceptance_at":accepted.isoformat(),"available_idx":q+2,"document_url":url})
    for rows in annual.values():
        rows.sort(key=lambda x:(x["acceptance_at"],x["accession"]))
    return by_cik,earnings,annual,dict(audit)


def dated_industry(ciks,days):
    sources=[]
    records=defaultdict(lambda:defaultdict(set))
    first=min(days)-timedelta(days=550)
    for p in sorted(Path("data/raw/phase5d_sec_notes").glob("*_notes.zip")):
        counts=0
        with ZipFile(p) as z, z.open("sub.tsv") as h:
            for row in csv.DictReader(io.TextIOWrapper(h,encoding="utf-8",errors="replace"),delimiter="\t"):
                if not row.get("cik","").isdigit() or int(row["cik"]) not in ciks or not str(row.get("sic","")).isdigit():
                    continue
                try:
                    d=date.fromisoformat(row["filed"])
                except ValueError:
                    continue
                code=int(row["sic"])//100
                if first<=d<LOCK and 0<code<100:
                    records[int(row["cik"])][d].add(code)
                    counts+=1
        sources.append({"file":str(p),"rows":counts,"sha256":file_hash(p)})
    output={}
    for cik,by_day in records.items():
        row=np.zeros(len(days),dtype=np.uint8)
        sequence=sorted(by_day)
        for i,d in enumerate(sequence):
            a=bisect_right(days,d)
            end=min(d+timedelta(days=550),sequence[i+1] if i+1<len(sequence) else LOCK)
            b=bisect_right(days,end)
            codes=by_day[d]
            row[a:b]=next(iter(codes)) if len(codes)==1 else 0
        output[cik]=row
    return output,sources


def prepare_panel():
    """Only predictor fields and binary source validity are loaded at formation."""
    guard(300_000_000)
    days,_,ix=grid(WARM,LOCK)
    paths=market_development_paths()
    tickers={}
    counts=Counter()
    with connect() as c:
        c.execute(f"""CREATE TEMP TABLE dated AS SELECT * FROM read_parquet({literal(ID)}) WHERE cik IS NOT NULL
            QUALIFY row_number() OVER(PARTITION BY ref_session,cik ORDER BY share_class_figi,ticker)=1""")
        info=c.execute("SELECT DISTINCT segment,ticker,cik,share_class_figi FROM dated ORDER BY segment").fetchall()
        identities=[(s,t,k,f) for s,t,k,f in info]+[("seed-iwm","IWM",0,"IWM")]
        sid={x[0]:i for i,x in enumerate(identities)}
        n,m=len(identities),len(days)
        cube={key:np.full((n,m),np.nan,dtype=np.float32) for key in ("close","high","low","volume","vwap")}
        membership=np.zeros((n,m),dtype=bool)
        for segment,a,b in c.execute("SELECT segment,ref_session,end_day FROM dated").fetchall():
            membership[sid[segment],bisect_left(days,a):bisect_left(days,b)]=True
        membership[-1]=True
        c.register("known_conflicts",known_conflicts())
        for p in paths:
            q=VW/p.name
            vwap=literal(q)
            a=date.fromisoformat(p.stem+"-01")
            last=(a.replace(day=28)+timedelta(days=4)).replace(day=1)
            if not q.exists():
                raise ValueError("Missing independently inventoried VWAP sidecar")
            tab=c.execute(f"""SELECT coalesce(w.segment,'seed-iwm') AS sid,p.session,p.close,p.high,p.low,p.volume,
                     CASE WHEN v.positive_grouped_activity AND NOT v.grouped_close_conflict AND v.vwap>0
                          THEN v.vwap END AS vwap
                 FROM read_parquet({literal(p)}) p
                 LEFT JOIN (SELECT * FROM dated WHERE ref_session<DATE '{last}' AND end_day>DATE '{a}') w
                 ON p.ticker=w.ticker AND p.session>=w.ref_session AND p.session<w.end_day
                 LEFT JOIN known_conflicts k ON p.ticker=k.ticker AND p.session=k.session
                 LEFT JOIN read_parquet({vwap}) v ON p.session=v.session AND p.ticker=v.ticker
                 WHERE p.valid_ohlcv AND p.valid_window_start AND k.ticker IS NULL
                   AND NOT coalesce(v.grouped_close_conflict,false)
                   AND (w.segment IS NOT NULL OR p.ticker='IWM') AND p.session>=DATE '{WARM}' AND p.session<DATE '{LOCK}'
                 QUALIFY count(*) OVER(PARTITION BY p.session,p.ticker)=1""").fetch_arrow_table()
            j=np.fromiter((sid[x] for x in tab["sid"].to_pylist()),dtype=int)
            t=np.fromiter((ix[x] for x in tab["session"].to_pylist()),dtype=int)
            for key in cube:
                cube[key][j,t]=tab[key].to_numpy()
            counts["valid_price_input_rows"]+=len(j)
            counts["compatible_vwap_rows"]+=int(np.isfinite(cube["vwap"][j,t]).sum())
    ciks={r[2] for r in identities if r[2]}
    industries,sources=dated_industry(ciks,days)
    filings,earnings,annual,audit=filing_records(ciks,days,session_closes(days))
    industry=np.stack([industries.get(r[2],np.zeros(len(days),dtype=np.uint8)) for r in identities])
    acts=action_calendar(identities,days)
    counts.update({"issue_segments":len(identities)-1,"distinct_ciks":len(ciks),"ciks_with_dated_sic":len(industries),
                   "ciks_with_timed_sec_records":len(filings),"industry_days":int((industry>0).sum())})
    return {"days":days,"ix":ix,"identities":identities,"sid":sid,"marks":cube,"industry":industry,
            "membership":membership,"filings":filings,"earnings":earnings,"annual":annual,
            "actions":acts,"source_sic":sources,"audit":dict(counts),"filing_audit":audit}


def action_calendar(identities,days):
    ix={d:i for i,d in enumerate(days)}
    by_t=defaultdict(list)
    by_c=defaultdict(list)
    for i,(_,t,c,_) in enumerate(identities):
        by_t[t].append(i)
        by_c[c].append(i)
    bad=np.zeros((len(identities),len(days)),dtype=bool)
    ordinary=np.zeros_like(bad)
    names={}
    terms={}
    ledger=load(ACTION_LEDGER)
    source_ids={n:c for n,c,_,_ in ledger["instruments"]}
    official=Counter()
    halts=set()
    for row in ledger["events"]:
        d=date.fromisoformat(row["market_session"])
        if d not in ix:
            continue
        p=ix[d]
        kind=row["basis"]
        official[kind]+=1
        if kind=="documented_intraday_halt":
            halts.update(ix[x] for v in [row["market_session"],*row["related_sessions"]] if (x:=date.fromisoformat(v)) in ix)
            continue
        for i in by_c[source_ids.get(row["instrument"],-1)]:
            if kind=="cash_per_old_share":
                ordinary[i,p]=True
            elif kind in {"terminal_cash_entitlement","terminal_explicit_no_distribution"} and (
                identities[i][1]=={"twitter_common":"TWTR","jcp_old_common":"JCP"}.get(row["instrument"])):
                terms[i,p]={"amount":float(row["cash"]),"provenance":row["sources"],"case":row["case"]}
                bad[i,p]=True
            elif kind!="continuing_identity":
                bad[i,p]=True
                names[i,p]=kind
    with connect() as c:
        rows=c.execute(f"""SELECT ticker,effective_session,action_kind,detail FROM
          read_parquet({sql_paths([NORMAL/'splits.parquet',NORMAL/'dividends.parquet'])},union_by_name=true)
          WHERE effective_session>=DATE '{WARM}' AND effective_session<DATE '{LOCK}'""").fetchall()
    vendor=Counter()
    for ticker,d,kind,detail in rows:
        if d not in ix or ticker not in by_t:
            continue
        vendor[detail or kind]+=1
        for i in by_t[ticker]:
            if kind=="dividends" and detail=="recurring":
                ordinary[i,ix[d]]=True
            else:
                bad[i,ix[d]]=True
                names.setdefault((i,ix[d]),detail or kind)
    return {"bad":bad,"ordinary":ordinary,"labels":names,"cash_terms":terms,
            "halt_sessions":halts,"vendor_event_counts":dict(vendor),"official_event_counts":dict(official)}


def compatible(panel,i,t,h=10):
    e,x=t+1,t+1+h
    if x+1>=len(panel["days"]):
        return "maturity_at_lock"
    p=panel["marks"]["close"][i]
    actions=panel["actions"]
    if not np.isfinite(p[e]) or e in actions["halt_sessions"]:
        return "entry_no_positive_same_issue_mark"
    if x in actions["halt_sessions"]:
        return "exit_documented_halt"
    event_dates=np.flatnonzero(actions["bad"][i,e+1:x+1])+e+1
    if len(event_dates):
        if len(event_dates)==1 and (i,int(event_dates[0])) in actions["cash_terms"]:
            return "verified_cash_terminal"
        return "corporate_action_unresolved"
    if not np.isfinite(p[x]):
        return "exit_no_positive_same_issue_mark"
    if not np.isfinite(p[e:x+1]).all():
        return "interior_no_positive_same_issue_mark"
    return "compatible"
