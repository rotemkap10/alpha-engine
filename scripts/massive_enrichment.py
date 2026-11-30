"""Collect compact, resumable, dated Massive enrichment without reading outcomes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, UTC
from hashlib import sha256
from itertools import batched
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qsl, urlsplit
import fcntl
import json
import shutil

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from massive_acceptance import load, frozen, report_atomic_gzip, json_gzip
from run_massive_developer import Client, REST

RAW=Path("data/raw/massive_enrichment")
DATA=Path("data/processed/massive_enrichment")
REPORT=Path("data/reports/massive_enrichment")
LOCK=date(2023,1,1)
START=date(2016,11,28)
END=date(2026,11,27)
CAP=3_000_000_000
FREE=20*1024**3
SHORT={"short_interest":("/stocks/v1/short-interest","settlement_date"),
       "short_volume":("/stocks/v1/short-volume","date")}
MACRO={name:(f"/fed/v1/{slug}","date") for name,slug in (
    ("treasury_yields","treasury-yields"),("inflation","inflation"),
    ("inflation_expectations","inflation-expectations"),("labor_market","labor-market"),
    ("funding_conditions","funding-conditions"))}
IPO=("/vX/reference/ipos","listing_date")
FILINGS={"edgar_index":"/stocks/filings/vX/index","annual_sections":"/stocks/filings/10-K/vX/sections",
         "material_event_text":"/stocks/filings/8-K/vX/text","event_disclosures":"/stocks/filings/8-K/vX/disclosures",
         "risk_factors":"/stocks/filings/vX/risk-factors","risk_taxonomy":"/stocks/taxonomies/vX/risk-factors",
         "disclosure_taxonomy":"/stocks/taxonomies/vX/disclosures","institutional_entitlement":"/stocks/filings/vX/13-F",
         "form3":"/stocks/filings/vX/form-3","form4":"/stocks/filings/vX/form-4",
         "insider_activity":"/stocks/insiders/vX/activity"}
GROUPED="/v2/aggs/grouped/locale/us/market/stocks"
SESSIONS=("2016-12-02","2018-12-24","2020-03-19","2020-08-31","2022-12-13","2025-10-31","2026-11-25")


def size(root):
    total=0
    for path in root.rglob("*"):
        try:
            if path.is_file():
                total+=path.stat().st_size
        except FileNotFoundError:
            # Other sessions publish new manifests with atomic renames.
            continue
    return total


def budget(extra=0):
    used=sum(size(x) for x in (RAW,DATA,REPORT))
    free=shutil.disk_usage(".").free
    if used+extra>CAP or free-extra<FREE:
        raise RuntimeError("Enrichment storage would exceed 3 GB growth or fall below 20 GiB free")
    return used,free


def partition(value):
    return "development" if date.fromisoformat(value[:10])<LOCK else "locked"


def query_digest(packet):
    return sha256(json.dumps(packet,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def allowed_probe(client,path,params):
    status,body,clock=client.rest(path,params,allowed={400,403,404,422})
    return status,body,clock


def summarize(packet,key):
    rows=packet.get("results") or []
    if isinstance(rows,dict):
        rows=[rows]
    dates=sorted(str(r[key]) for r in rows if r.get(key))
    return {"rows":len(rows),"field_names":sorted({k for r in rows for k in r}),
            "first":dates[0] if dates else None,"last":dates[-1] if dates else None,
            "more":bool(packet.get("next_url")),"dated_ticker_count":len({r.get("ticker",r.get("T")) for r in rows if r.get("ticker",r.get("T"))}),
            "nonnull_by_field":dict(Counter(k for r in rows for k,v in r.items() if v is not None))}


def probe_jobs():
    jobs={}
    for name,(url,key) in (SHORT|MACRO|{"ipo":IPO}).items():
        for mode in ("asc","desc"):
            jobs[name+"_"+mode]=(url,{"sort":key+"."+mode,"limit":3},key,"fields")
    for name,(url,key) in SHORT.items():
        start="2020-08-30" if name=="short_interest" else "2024-02-06"
        jobs[name+"_market_slice"]=(url,{key+".gte":start,key+".lt":
            ("2020-09-01" if name=="short_interest" else "2024-02-07"),"limit":5000,"sort":key+".asc"},key,"fields")
        for t in ("TWTR","GRPN","AAPL","AAON","MATX"):
            jobs[name+"_"+t]=(url,{"ticker":t,"limit":3,"sort":key+".asc"},key,"fields")
    for d in SESSIONS:
        jobs["grouped_"+d]=(f"{GROUPED}/{d}",{"adjusted":"false","include_otc":"false"},"t","grouped")
    for t,d in (("AAPL","2020-03-19"),("AAON","2022-12-13"),("IWM","2025-10-31"),("TWTR","2022-10-26")):
        jobs["open_close_"+t]=(f"/v1/open-close/{t}/{d}",{"adjusted":"false"},"from","preserve")
    for d in ("2016-06-22","2020-03-16","2021-06-01","2022-12-15","2026-11-24"):
        jobs["news_"+d]=("/v2/reference/news",{"published_utc.gte":d,"sort":"published_utc","order":"asc","limit":1},"published_utc","news")
    for t in ("AAPL","GOOG","GOOGL","AAON","TWTR","GRPN"):
        jobs["detail_"+t]=(f"/v3/reference/tickers/{t}",{"date":"2020-09-01"},"list_date","preserve")
    jobs["float"]=("/stocks/vX/float",{"ticker":"AAPL","limit":2},"effective_date","preserve")
    jobs["float_dated_parameter"]=("/stocks/vX/float",{"ticker":"AAPL","date":"2020-09-01","limit":2},"effective_date","fields")
    jobs["ticker_types"]=("/v3/reference/tickers/types",{"asset_class":"stocks","locale":"us"},"date","preserve")
    jobs["market_status"]=("/v1/marketstatus/now",{},"serverTime","fields")
    jobs["market_holidays"]=("/v1/marketstatus/upcoming",{},"date","fields")
    for name,url in FILINGS.items():
        params={"limit":2,"sort":"filing_date.asc","filing_date.gte":"2016-01-01","ticker":"AAPL"}
        if "taxonomy" in name:
            params={"limit":2}
        if name=="institutional_entitlement":
            params={"limit":1}
        if name=="annual_sections":
            params["section"]="risk_factors"
        if name=="insider_activity":
            params={"ticker":"AAPL","limit":2}
        jobs[name]=(url,params,"filing_date","fields" if name in {"institutional_entitlement","insider_activity"} else "preserve")
    jobs["annual_mda"]=(FILINGS["annual_sections"],{"ticker":"AAPL","section":"md_and_a","limit":1},"filing_date","fields")
    for name in ("balance-sheets","cash-flow-statements","income-statements","ratios"):
        jobs[name]=(f"/stocks/financials/v1/{name}",{"tickers":"AAPL","limit":1},"filing_date","fields")
    return jobs


def probe(client):
    dest=REPORT/"capability_probe.json"
    if dest.exists():
        return load(dest)
    start=perf_counter()
    client.rest_cap=130
    jobs=probe_jobs()
    frozen(REPORT/"probe_plan.json",jobs)
    budget(70_000_000)
    def check(item):
        name,(path,params,key,mode)=item
        status,body,at=allowed_probe(client,path,params)
        if mode=="news":
            summary=summarize(body,key)
            # The in-memory entitlement check discards all item-level content and keys.
            return name,{"status":status,"query_day":params["published_utc.gte"],
                         "row_count":summary["rows"],"returned_calendar_date":(summary["first"] or "")[:10],
                         "metadata_field_counts":summary["nonnull_by_field"],"articles_retained":0}
        row={"path":path,"params":params,"status":status,"retrieved_at":at}
        if not isinstance(body,dict):
            body={"results":body}
        row.update(summarize(body,key))
        if mode=="preserve" and status==200:
            p=RAW/"pilot"/(name+".json.gz")
            report_atomic_gzip(p,{"receipt":row,"response":body,"sha256":query_digest(body)})
        if mode=="grouped" and status==200:
            vals=body.get("results",[])
            row["sample_rows"]=len(vals)
            row["vwap_positive_count"]=sum((x.get("vw") or 0)>0 for x in vals)
            row["txn_positive_count"]=sum((x.get("n") or 0)>0 for x in vals)
            row["sample_timestamps"]=sorted({x["t"] for x in vals})
            from massive_daily_enrichment import compare_grouped
            row["flat_file_comparison"]=compare_grouped(path.split("/")[-1],vals)
        return name,row
    with ThreadPoolExecutor(max_workers=5) as pool:
        result=dict(pool.map(check,jobs.items()))
    out={"tests":result,"requests":dict(client.count),"provider_bytes":dict(client.bytes),
         "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes(),
         "news_content_persisted":False,"strategy_outcomes_read":0}
    save_json(dest,out)
    return out


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("probe","compact","daily","open-close","reference","filings","supplement","verify"))
    args=cli.parse_args()
    clock=perf_counter()
    REPORT.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (REPORT/(args.stage+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=="probe":
            result=probe(Client())
        elif args.stage=="daily":
            from massive_daily_enrichment import run_daily
            result=run_daily(Client())
        elif args.stage=="open-close":
            from massive_daily_enrichment import run_open_close
            result=run_open_close(Client())
        elif args.stage=="compact":
            from massive_compact_enrichment import run_compact
            result=run_compact(Client())
        elif args.stage=="reference":
            from massive_compact_enrichment import run_reference
            result=run_reference(Client())
        elif args.stage=="filings":
            from massive_compact_enrichment import run_filings
            result=run_filings(Client())
        elif args.stage=="supplement":
            from massive_compact_enrichment import run_supplement
            result=run_supplement(Client())
        else:
            from massive_enrichment_verify import run
            result=run()
    print(json.dumps({"stage":args.stage,"runtime_this_invocation":round(perf_counter()-clock,3),
                      "result_keys":list(result)},default=str))


if __name__=="__main__":
    main()
