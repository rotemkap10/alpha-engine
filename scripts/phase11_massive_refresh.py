"""Bounded local post-archive supplement for new sessions and two scheduled settlements."""
from argparse import ArgumentParser
from collections import Counter
from datetime import date, datetime, time, timedelta
from pathlib import Path
from urllib.parse import quote
import csv
import fcntl
import gzip
import json

import pyarrow as pa

from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.source import grid
from massive_acceptance import capture_pages, load
from massive_archive import file_hash
from massive_compact_enrichment import pages, union_arrow
from massive_daily_enrichment import daily_fields, evidence_schema
from massive_enrichment import query_digest
from phase11_data import NY, ROOT, RAW, guard, parquet
from run_massive_developer import Client, fetch_object

LAST=date(2026,11,25)
DOWNGRADE=date(2026,12,27)
RELEASES={date(2026,11,30):date(2026,12,9),date(2026,12,15):date(2026,12,24)}
STORE=RAW/"massive_refresh"/"locked"


def release_clock(d):
    return datetime.combine(d,time(18),NY)


def readiness(as_of):
    if not as_of.tzinfo:
        raise ValueError("Supply an aware explicit time")
    local=as_of.astimezone(NY)
    final=min(local.date()+timedelta(days=1),DOWNGRADE)
    days=grid(LAST+timedelta(days=1),DOWNGRADE)[0]
    return {"evaluated_at":local.isoformat(),"scheduled_downgrade_ny_calendar_day":DOWNGRADE.isoformat(),
            "dates_in_scope":[d.isoformat() for d in days],
            "due_daily_dates":[d.isoformat() for d in days if d<final and local>=datetime.combine(
                  d+timedelta(days=1),time(11),NY)],
            "short_interest_releases":[{"settlement":d.isoformat(),"publication_date":p.isoformat(),
                "not_before_ny":release_clock(p).isoformat(),"due":local>=release_clock(p)} for d,p in RELEASES.items()],
            "mutates_existing_archives":False,"outcome_access":False,
            "new_launch_agent_created":False,"market_collector_left_operational":True}


def decode(source):
    used={}
    with gzip.open(source,"rt",newline="") as f:
        for row in csv.DictReader(f):
            symbol=row["ticker"]
            if symbol in used:
                raise ValueError("New raw file has duplicate ticker keys")
            keys=("open","high","low","close","volume","transactions")
            vals={k:float(row[name]) for k,name in zip("ohlcvn",keys,strict=True)}
            vals["window_start"]=int(row["window_start"])
            used[symbol]=vals
    return used


def collect_daily(client,tag):
    destination=STORE/"by_session"/(tag+".json")
    if destination.exists():
        result=load(destination)
        for root in ("raw_market","grouped_fields"):
            s=result[root]
            if file_hash(Path(s["file"]))!=s["sha256"]:
                raise ValueError("Refresh path differs from its receipt")
        return result
    receipt=fetch_object(client,tag,raw_root=STORE)
    p=STORE/"daily"/tag[:4]/tag[5:7]/(tag+".csv.gz")
    vals=decode(p)
    status,packet,at=client.rest(f"/v2/aggs/grouped/locale/us/market/stocks/{tag}",
                                {"adjusted":"false","include_otc":"false"})
    rows=packet.get("results",[])
    if not rows or len(vals)!=receipt["rows"] or packet.get("resultsCount",len(rows))!=len(rows):
        raise ValueError("Incomplete daily refresh response")
    target=STORE/"daily_vwap"/(tag+".parquet")
    target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    projected=daily_fields(rows,vals,tag)
    day=date.fromisoformat(tag)
    expected_ns=int(datetime.combine(day,time.min,NY).timestamp())*10**9
    parquet(target,pa.Table.from_pylist(projected,schema=evidence_schema()))
    evidence={"session":tag,"raw_market":{"file":str(p),"sha256":receipt["sha256"],"rows":receipt["rows"]},
              "grouped_fields":{"file":str(target),"sha256":file_hash(target),"rows":len(projected),
               "retrieved_at":at,"response_sha256":query_digest(packet),"actual_http_status":status,
               "request_id":packet.get("request_id")},
              "quality":{"flat_file_misaligned_rows":sum(v["window_start"]!=expected_ns for v in vals.values()),
                         "grouped_close_conflicts":sum(r["grouped_close_conflict"] for r in projected),
                         "grouped_open_conflicts":sum(r["grouped_open_conflict"] for r in projected)}}
    save_json(destination,evidence)
    return evidence


def collect_settlement(client,settle):
    folder=STORE/"short_interest"
    dest=folder/(settle+".json")
    if dest.exists():
        old=load(dest)
        if file_hash(Path(old["file"]))!=old["sha256"]:
            raise ValueError("Short-interest supplement changed")
        return old
    observed=date.fromisoformat(settle)
    p=RELEASES[observed]
    out=[]
    manifest=[]
    path="/stocks/v1/short-interest"
    for batch,ts in pages(client,path,{"settlement_date":settle,"limit":11000,"sort":"ticker.asc"},max_pages=15):
        rows=batch.get("results",[])
        for r in rows:
            if r["settlement_date"]!=settle:
                raise ValueError("Wrong short-interest settlement in refresh")
            out.append({**r,"finra_scheduled_publication":p,"first_api_retrieval":datetime.fromisoformat(ts),
                        "actual_first_publication_verified":False})
        manifest.append({"sha256":query_digest(batch),"at":ts,"request_id":batch.get("request_id"),"rows":len(rows)})
    if not out:
        return {"settlement":settle,"publication_date":p,"status":"awaiting_provider_publication","pages":manifest}
    if len({r["ticker"] for r in out})!=len(out):
        raise ValueError("Short-interest refresh repeated a ticker")
    target=folder/(settle+".parquet")
    folder.mkdir(parents=True,exist_ok=True,mode=0o700)
    parquet(target,union_arrow(out))
    result={"settlement":settle,"publication_date":p,"file":str(target),"sha256":file_hash(target),
            "rows":len(out),"pages":manifest,"first_page_observed_at":manifest[0]["at"],
            "complete_snapshot_observed_at":manifest[-1]["at"],"actual_first_publication_verified":False,
            "revision_history_verified":False}
    save_json(dest,result)
    return result


def corporate_reference(client,date_scope):
    if not date_scope:
        return {}
    first,last=date_scope[0],date_scope[-1]
    root=STORE/"reference"
    roll={}
    for name,clock in (("splits","execution_date"),("dividends","ex_dividend_date")):
        p=root/f"{name}_{first}_{last}.json.gz"
        recorded=capture_pages(client,f"/stocks/v1/{name}",{clock+".gte":first,clock+".lte":last,"limit":3000},p)
        roll[name]=sum(len(page["results"]) for page in recorded)
    path=root/f"active_common_{last}.json.gz"
    rec=capture_pages(client,"/v3/reference/tickers",{"type":"CS","market":"stocks","active":"true","date":last,
                                                   "sort":"ticker","limit":1000},path)
    roll["dated_active_common_reference_rows"]=sum(len(page["results"]) for page in rec)
    return roll


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("plan","apply"))
    p.add_argument("--as-of",help="Plan-only explicit timezone-aware timestamp for simulation")
    p.add_argument("--through",help="Optional historical session cap before the downgrade")
    p.add_argument("--short-only",action="store_true",help="Collect due scheduled FINRA settlements only")
    a=p.parse_args()
    if a.as_of and a.mode!="plan":
        p.error("A future simulated timestamp cannot trigger network requests")
    as_of=datetime.fromisoformat(a.as_of) if a.as_of else datetime.now(NY)
    check=readiness(as_of)
    if a.mode=="plan":
        print(json.dumps(check,indent=2))
        return
    if as_of.astimezone(NY).date()>=DOWNGRADE:
        raise RuntimeError("The Developer-specific refresh closed on the user-reported downgrade date")
    guard(150_000_000)
    with (ROOT/"refresh.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        client=Client()
        client.rest_interval=.27
        client.rest_cap=65
        dates=[] if a.short_only else check["due_daily_dates"]
        if a.through:
            dates=[d for d in dates if date.fromisoformat(d)<=date.fromisoformat(a.through)]
        short=[collect_settlement(client,r["settlement"]) for r in check["short_interest_releases"] if r["due"]]
        daily=[collect_daily(client,d) for d in dates]
        refs=corporate_reference(client,dates)
        status={"daily":daily,"reference":refs,"short_interest":short,"requests":client.count,"holdout_labels_read":0}
        save_json(ROOT/"refresh_latest.json",status)
        print(json.dumps(status,default=str,indent=2))
        if any(r.get("status")=="awaiting_provider_publication" for r in short):
            raise SystemExit(2)


if __name__=="__main__":
    main()
