"""Acquire dated positioning, macro, reference and disclosure sidecars."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, UTC
from itertools import batched
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qsl, quote, urlsplit
import json
import math

import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from massive_acceptance import frozen, json_gzip, key_cik, load, report_atomic_gzip
from massive_archive import file_hash
from massive_enrichment import (DATA, END, FILINGS, IPO, LOCK, MACRO, RAW, REPORT, SHORT, START,
                                allowed_probe, budget, partition, query_digest)
from run_massive_developer import REST

FIRST_SHORT={"short_interest":date(2017,12,29),"short_volume":date(2024,2,6)}
FINRA_KNOWN={date(2026,11,13):date(2026,11,24)}
CAPTURE_END=date(2026,11,28)


def next_month(start):
    return date(start.year+(start.month==12),start.month%12+1,1)


def windows(start,end):
    while start<end:
        stop=min(end,next_month(start))
        yield start,stop
        start=stop


def pages(client,url,params,max_pages=150):
    next_params=dict(params)
    seen=set()
    for _ in range(max_pages):
        status,body,at=client.rest(url,next_params)
        if status!=200 or not isinstance(body.get("results",[]),list) or body.get("status") not in {None,"OK","DELAYED"}:
            raise ValueError("Reference provider payload is incomplete")
        yield body,at
        cursor=body.get("next_url")
        if not cursor:
            return
        dest=urlsplit(cursor)
        if dest.scheme!="https" or dest.netloc!=REST or dest.path!=url:
            raise ValueError("Unexpected cursor destination")
        fields=dict(parse_qsl(dest.query))
        fields={k:v for k,v in fields.items() if k.lower()!="apikey"}
        token=fields.get("cursor")
        if not token or token in seen:
            raise ValueError("Missing or repeated page cursor")
        seen.add(token)
        next_params=fields
    raise ValueError("Reference pagination exceeds the processing bound")


def next_day(date_):
    return date_+timedelta(days=1)


def positioning_clock(kind,observed):
    if kind=="short_interest":
        reported=FINRA_KNOWN.get(observed)
        return (reported, next_day(reported), "FINRA_scheduled_publication_next_day") if reported else (
                None,observed+timedelta(days=15),"15_calendar_day_conservative_proxy_unverified_vintage")
    return None, next_day(observed), "next_calendar_day_proxy_OFF_EXCHANGE_FINRA"


SHORT_FIELDS={
    "short_interest":{"short_interest":pa.int64(),"avg_daily_volume":pa.int64(),"days_to_cover":pa.float64()},
    "short_volume":{k:pa.int64() for k in ("adf_short_volume","adf_short_volume_exempt","exempt_volume",
                    "nasdaq_carteret_short_volume","nasdaq_carteret_short_volume_exempt","nasdaq_chicago_short_volume",
                    "nasdaq_chicago_short_volume_exempt","non_exempt_volume","nyse_short_volume","nyse_short_volume_exempt",
                    "short_volume","total_volume")} | {"short_volume_ratio":pa.float64()}
}


def short_path(kind,a):
    return DATA/partition(a.isoformat())/kind/(a.strftime("%Y-%m")+".parquet")


def short_batch(client,kind,a,b):
    url,field=SHORT[kind]
    path=short_path(kind,a)
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    receipt=path.with_suffix(".json")
    if path.exists() and receipt.exists():
        saved=load(receipt)
        if file_hash(path)!=saved["sha256"]:
            raise ValueError("Completed positioning partition changed")
        return saved
    schema=pa.schema([("observation_date",pa.date32()),("ticker",pa.string()),
        *SHORT_FIELDS[kind].items(),("publication_date",pa.date32()),("usable_on_or_after_date",pa.date32()),
        ("availability_basis",pa.string()),("retrieved_at",pa.timestamp("us",tz="UTC")),("page_id",pa.int32()),
        ("extra_provider_fields_json",pa.string())])
    tmp=path.with_suffix(".partial")
    seen=set()
    entries=[]
    dates=Counter()
    names=set()
    nulls=Counter()
    params={field+".gte":a.isoformat(),field+".lt":b.isoformat(),
            "sort":field+".asc,ticker.asc","limit":15000}
    with pq.ParquetWriter(tmp,schema,compression="zstd",compression_level=3) as writer:
        for i,(body,clock) in enumerate(pages(client,url,params)):
            rows=[]
            for r in body.get("results",[]):
                d=date.fromisoformat(r[field])
                ticker=r["ticker"]
                if not a<=d<b or not ticker or (d,ticker) in seen:
                    raise ValueError("Positioning page crossed its date range or repeated a key")
                seen.add((d,ticker))
                pub,min_date,clock_basis=positioning_clock(kind,d)
                extra={k:v for k,v in r.items() if k not in SHORT_FIELDS[kind] and k not in (field,"ticker")}
                values={k:r.get(k) for k in SHORT_FIELDS[kind]}
                for k,v in values.items():
                    nulls[k]+=v is None
                    if v is not None and (not math.isfinite(v) or v<0):
                        nulls[k+"_invalid_possible_vendor_sentinel"]+=1
                rows.append({"observation_date":d,"ticker":ticker,**values,"publication_date":pub,
                             "usable_on_or_after_date":min_date,"availability_basis":clock_basis,
                             "retrieved_at":datetime.fromisoformat(clock),"page_id":i,
                             "extra_provider_fields_json":json.dumps(extra,sort_keys=True) if extra else None})
                dates[d.isoformat()]+=1
                names.add(ticker)
            if rows:
                writer.write_table(pa.Table.from_pylist(rows,schema=schema))
            entries.append({"page_id":i,"request_id":body.get("request_id"),"retrieved_at":clock,
                            "response_sha256":query_digest(body),"rows":len(rows)})
    tmp.replace(path)
    result={"family":kind,"interval":[a.isoformat(),b.isoformat()],"days":dict(dates),"rows":len(seen),
            "ticker_count":len(names),"params":params,"path":str(path),"sha256":file_hash(path),
            "bytes":path.stat().st_size,"pages":entries,"missing_or_anomalous_fields":dict(nulls)}
    save_json(receipt,result)
    return result


def union_arrow(rows):
    keys=sorted({k for row in rows for k in row})
    return pa.table({k:[r.get(k) for r in rows] for k in keys})


def store_small_family(client,name,url,key,a,b,params):
    path=DATA/partition(a.isoformat())/name/(a.isoformat()+".parquet")
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    receipt=path.with_suffix(".json")
    if path.exists() and receipt.exists():
        saved=load(receipt)
        if saved["sha256"]!=file_hash(path):
            raise ValueError("A reference partition changed")
        return saved
    out=[]
    entries=[]
    for i,(body,clock) in enumerate(pages(client,url,params)):
        for obj in body.get("results",[]):
            val=obj.get(key)
            if not val or not a<=date.fromisoformat(val[:10])<b:
                raise ValueError("Reference response crossed its date envelope")
            out.append({**obj,"observation_date":date.fromisoformat(val[:10]),"retrieved_at":datetime.fromisoformat(clock),
                        "source_page_id":i,"first_public_availability_verified":False})
        entries.append({"request_id":body.get("request_id"),"retrieved_at":clock,"response_sha256":query_digest(body),
                        "rows":len(body.get("results",[]))})
    if out and name!="ipo" and len({r["observation_date"] for r in out})!=len(out):
        raise ValueError("Macro endpoint returned duplicate observation dates")
    table=union_arrow(out) if out else pa.table({"observation_date":pa.array([],type=pa.date32())})
    tmp=path.with_suffix(".partial")
    pq.write_table(table,tmp,compression="zstd",compression_level=3)
    tmp.replace(path)
    result={"family":name,"path":str(path),"sha256":file_hash(path),"bytes":path.stat().st_size,"rows":len(out),
            "date_range":[min((r[key] for r in out),default=None),max((r[key] for r in out),default=None)],
            "field_names":table.column_names,"pages":entries,"params":params}
    if name=="ipo":
        result["common_stock_records"]=sum(r.get("security_type")=="CS" for r in out)
        result["identifiers_returned"]=sum(bool(r.get("us_code")) for r in out)
    save_json(receipt,result)
    return result


def tiny_macro_ipo():
    bound=date(1900,1,1)
    for name,(url,key) in MACRO.items():
        for a,b in ((bound,LOCK),(LOCK,CAPTURE_END)):
            params={key+".gte":a.isoformat(),key+".lt":b.isoformat(),"sort":"date.asc","limit":5000}
            yield name,url,key,a,b,params
    name="ipo"
    url,key=IPO
    first=date(2008,1,1)
    bounds=[date(y,1,1) for y in range(first.year,END.year+1)] + [CAPTURE_END]
    for a,b in zip(bounds,bounds[1:]):
        params={key+".gte":a.isoformat(),key+".lt":b.isoformat(),"sort":key,"order":"asc","limit":1000}
        yield name,url,key,a,b,params


def run_compact(client):
    output=REPORT/"compact.json"
    if output.exists():
        return load(output)
    start=perf_counter()
    pilot=load(REPORT/"capability_probe.json")["tests"]
    if any(pilot[x+"_market_slice"]["status"]!=200 or pilot[x+"_market_slice"]["rows"]<1000 for x in SHORT):
        raise ValueError("Positioning pilot failed market-wide date filtering")
    opening=budget(640_000_000)
    client.rest_interval=.125
    client.rest_cap=2600
    work=list(tiny_macro_ipo())
    def meta(j):
        return store_small_family(client,*j)
    # The IPO API uses distinct order and sort parameters, unlike the v1 financial endpoints.
    status,_,_=allowed_probe(client,IPO[0],{"sort":"listing_date","order":"asc","limit":2})
    if status!=200:
        work=[x for x in work if x[0]!="ipo"]
    plan=[(kind,a,b) for kind in SHORT for a,b in windows(FIRST_SHORT[kind],CAPTURE_END)]
    frozen(REPORT/"compact_plan.json",{"positioning":[(k,a,b) for k,a,b in plan],
             "reference":[(k,a,b) for k,_,_,a,b,_ in work],"ipo_retry_status":status,"future_outcomes_read":0})
    result=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        aux=list(pool.map(meta,work))
        save_json(REPORT/"macro_ipo.json",{"datasets":aux,"ipo_probe_status":status})
        for part in batched(plan,8):
            budget(51_000_000)
            result.extend(pool.map(lambda j:short_batch(client,*j),part))
            cumulative=Counter()
            for x in result:
                cumulative[x["family"]]+=x["rows"]
            save_json(REPORT/"compact_progress.json",{"completed":len(result),"expected":len(plan),
                      "rows":dict(cumulative),"last":result[-1]["interval"],"requests":dict(client.count),
                      "runtime_seconds":round(perf_counter()-start,3)})
    final=budget()
    totals=Counter()
    for x in result:
        totals[x["family"]]+=x["rows"]
    info={"rows_by_family":dict(totals),"positioning":[{k:v for k,v in r.items() if k not in {"pages","days"}} for r in result],
          "macro_and_ipo":aux,"requests":dict(client.count),"response_bytes":dict(client.bytes),
          "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes(),
          "storage_and_free_start_end":[opening,final]}
    save_json(output,info)
    return info


def save_single(client,name,path,params,*,allow_errors=False,project=None):
    target=RAW/name
    if target.exists():
        return json_gzip(target)
    status,body,clock=(allowed_probe if allow_errors else lambda c,u,p:c.rest(u,p))(client,path,params)
    obj={"status":status,"path":path,"params":params,"retrieved_at":clock,"sha256":query_digest(body),
         "request_id":body.get("request_id") if isinstance(body,dict) else None}
    if status==200:
        obj["response"]=project(body) if project else body
    report_atomic_gzip(target,obj)
    return obj


def field_result(body, keep):
    found=body.get("results") or {}
    return {k:found[k] for k in keep if k in found}


DETAIL_FIELDS=("ticker","cik","name","list_date","market_cap","weighted_shares_outstanding",
               "share_class_shares_outstanding","share_class_figi","composite_figi","primary_exchange",
               "type","sic_code","sic_description","currency_name","active")
DETAIL_DATES=("2019-07-01","2020-03-02","2020-06-01","2020-09-01","2020-12-01","2021-03-01",
              "2021-06-01","2021-09-01","2021-12-01","2022-03-01","2022-06-01","2022-09-01","2022-12-01")


def dated_reference_plan():
    from hashlib import sha256
    from massive_reference import NORMAL
    from massive_archive import connect, sql_paths
    old=sorted(NORMAL.glob("membership_????.parquet"))
    with connect() as con:
        rows=con.execute(f"""SELECT ref_session,ticker,cik,share_class_figi FROM read_parquet({sql_paths(old)},union_by_name=true)
              WHERE active_snapshot AND ref_session IN (SELECT unnest(?::DATE[])) AND security_type='CS'
                AND cik IS NOT NULL AND share_class_figi IS NOT NULL
              QUALIFY count(*) OVER (PARTITION BY ref_session,ticker)=1
              ORDER BY ref_session,ticker""",[list(map(date.fromisoformat,DETAIL_DATES))]).fetchall()
    by_day=defaultdict(list)
    for d,t,cik,figi in rows:
        by_day[d.isoformat()].append({"date":d.isoformat(),"ticker":t,"cik":cik,"figi":figi})
    fixed={"AAPL","GOOG","GOOGL","AAON","CRS","ELF","MATX","GRPN","SPY","TWTR","WORK","META","FB"}
    results=[]
    for d,values in sorted(by_day.items()):
        refs=[r for r in values if r["ticker"] in fixed]
        ordinary=[r for r in values if r["ticker"] not in fixed]
        ordinary.sort(key=lambda r:sha256(("valuation-fixed-v1/"+r["figi"]).encode()).digest())
        results.extend(refs+ordinary[:44])
    seen={(r["date"],r["ticker"]) for r in results}
    for d,t,c in [("2019-06-28","AAPL",320193),("2019-06-29","AAPL",320193),("2019-07-31","AAPL",320193),
                  ("2020-08-28","AAPL",320193),("2020-08-31","AAPL",320193),("2022-10-27","TWTR",1418091),
                  ("2021-07-20","WORK",1764925),("2025-08-27","WBA",1618921),("2023-10-12","ATVI",718877)]:
        if (d,t) not in seen:
            results.append({"date":d,"ticker":t,"cik":c,"figi":None})
    return results


def dated_cusip_candidates():
    prior=load(REPORT.parent/"massive_developer"/"historical_cusip_audit.json")
    used={(r["quarter"],r["security_id"]) for r in prior["rows"]}
    original=load(REPORT.parent/"phase8b"/"mapping_ledger.json")
    already=load(REPORT.parent/"phase8b"/"mapping_audit.json")
    output=[]
    for q,prev in (("2020-06-30","2020-03-31"),("2020-09-30","2020-06-30")):
        for sid,row in sorted(original[q].items()):
            codes=set(row["advisory_codes"])
            if (q,sid) in used or not row.get("momentum") or not row.get("path_60") or len(codes)!=1:
                continue
            if already[q].get(sid,{}).get("classification")=="one_original_identifier":
                continue
            code=next(iter(codes))
            if row.get("action_cusip") not in (None,code):
                continue
            output.append({"quarter":q,"prior":prev,"security_id":sid,"ticker":row["ticker"],"cik":row["cik"],"cusip":code})
    return output


def compare_sec_shares(samples):
    from zoneinfo import ZoneInfo
    from alpha_engine.config import load_settings
    from alpha_engine.data.storage import Store
    cfg=load_settings(Path("config/settings.yaml"))
    ny=ZoneInfo("America/New_York")
    staged=[{"market_day":r["market_day"],"cik":r["cik"],"ticker":r["ticker"],
             "vendor_shares":float(r["share_class_shares_outstanding"]),
             "cutoff":datetime.combine(r["market_day"],datetime.min.time(),ny)} for r in samples
            if r.get("share_class_shares_outstanding") and r.get("cik") and r["market_day"]<LOCK
            and r.get("identity_consistent")]
    if not staged:
        return {"comparable":0,"new_strict_valuation_admissions":0}
    with Store(cfg.data_dir,cfg.batch_size,resources=cfg.storage,read_only=True) as store:
        store.db.register("valuation_requests",pa.Table.from_pylist(staged))
        records=store.db.execute("""WITH shares AS (
          SELECT v.market_day,v.cik,v.ticker,v.vendor_shares,q.period_end,p.acceptance_at,p.accession,
                 try_cast(q.value_raw AS DOUBLE) AS sec_shares
          FROM valuation_requests v JOIN fundamental_facts q ON v.cik=q.cik
          JOIN filings p ON (q.cik,q.accession,q.provider)=(p.cik,p.accession,p.provider)
          WHERE q.concept='EntityCommonStockSharesOutstanding'
            AND lower(q.unit)='shares' AND q.period_end<=v.market_day AND q.period_end>=v.market_day-400
            AND p.acceptance_at < v.cutoff AND try_cast(q.value_raw AS DOUBLE)>0
          QUALIFY count(DISTINCT q.value_raw) OVER (PARTITION BY v.ticker,v.market_day,p.accession,q.period_end)=1
          ), candidates AS (
          SELECT * FROM shares QUALIFY row_number() OVER(PARTITION BY ticker,market_day
                  ORDER BY period_end DESC,acceptance_at DESC,accession)=1)
          SELECT * FROM candidates ORDER BY ticker,market_day""").fetchall()
        published_all=store.db.execute("SELECT count(*) FROM verified_share_counts").fetchone()[0]
    differences=sum(abs(x[3]-x[7])/x[7]>.01 for x in records)
    controls=[x for x in records if x[2] in ("AAPL","GOOG","GOOGL")][:35]
    return {"matched_with_earlier_sec_acceptance_proxy":len(records),"inputs_with_vendor_share_class_count":len(staged),
            "greater_than_1pct_share_difference":differences,"existing_strict_share_count_rows":published_all,
            "class_and_issuer_counts_remain_distinct":True,"new_strict_valuation_admissions":0,"controls":controls}


def targeted_auction_controls(client):
    from zoneinfo import ZoneInfo
    from datetime import time
    from massive_gate_diagnostics import file_rows
    cases=[("DAN","2020-03-16",16,0),("MEC","2020-03-16",16,0),("LH","2020-03-16",16,0),
           ("AAPL","2025-11-28",9,30),("IWM","2025-11-28",9,30)]
    ny=ZoneInfo("America/New_York")
    results=[]
    for t,d,h,m in cases:
        anchor=datetime.combine(date.fromisoformat(d),time(h,m),ny)
        low=round((anchor-timedelta(seconds=1)).timestamp()*10**9)
        high=round((anchor+timedelta(seconds=8)).timestamp()*10**9)
        def project(body):
            results=body.get("results",[])
            interesting=[x for x in results if {15,16,38}.intersection(x.get("conditions",[]))]
            keep={"conditions","correction","exchange","price","size","sip_timestamp","participant_timestamp"}
            return {"hits":len(results),"truncated":bool(body.get("next_url")),
                    "marked_events":[{k:v for k,v in x.items() if k in keep} for x in interesting]}
        result=save_single(client,f"execution/{t}_{d}.json.gz",f"/v3/trades/{t}",
              {"timestamp.gte":low,"timestamp.lt":high,"sort":"timestamp","order":"asc","limit":100},
              allow_errors=True,project=project)
        source=file_rows(d).get(t,{})
        results.append({"ticker":t,"day":d,"target":"opening" if h==9 else "closing",
                        "raw_bar_open_or_close":source.get("o" if h==9 else "c"),
                        "response":result})
    return results


def run_reference(client):
    output=REPORT/"reference.json"
    if output.exists():
        return load(output)
    start=perf_counter()
    opening=budget(350_000_000)
    market=dated_reference_plan()
    cusips=dated_cusip_candidates()
    client.rest_interval=.13
    client.rest_cap=2250
    from massive_reference import NORMAL
    transition=pq.read_table(NORMAL/"observed_ticker_transitions.parquet",
                columns=["observed_ticker","first_new_snapshot","prior_ticker","share_class_figi"]).to_pylist()
    from hashlib import sha256
    transition=sorted((r for r in transition if r["first_new_snapshot"]<LOCK),
                      key=lambda r:sha256(r["share_class_figi"].encode()).digest())[:64]
    frozen(REPORT/"reference_plan.json",{"dated_reference":market,"new_cusips":cusips,"alias_controls":transition})
    def detail(record):
        d,t=record["date"],record["ticker"]
        saved=save_single(client,f"reference/{partition(d)}/{d}_{quote(t,safe='')}.json.gz",
                         f"/v3/reference/tickers/{quote(t,safe='')}",{"date":d},allow_errors=True,
                         project=lambda body:field_result(body,DETAIL_FIELDS))
        obj=saved.get("response") or {}
        cleaned={k:obj.get(k) for k in DETAIL_FIELDS}
        cleaned["cik"]=key_cik(obj)
        cleaned.update(market_day=date.fromisoformat(d),requested_ticker=t,request_status=saved["status"],
                       request_id=saved["request_id"],provider_observed_at=datetime.fromisoformat(saved["retrieved_at"]),
                       response_sha256=saved["sha256"],identity_consistent=bool(
                         cleaned["cik"]==record["cik"] and cleaned["ticker"]==t and
                         (record["figi"] is None or cleaned["share_class_figi"]==record["figi"])),
                       point_in_time_share_count_verified=False)
        return cleaned

    def cusip_fetch(q,code):
        old=Path("data/raw/massive_developer/historical_reference/cusips")/f"{q}_{code}.json.gz"
        if old.exists():
            return json_gzip(old)["response"]
        return save_single(client,f"cusip/{q}_{code}.json.gz","/v3/reference/tickers",
              {"date":q,"cusip":code,"market":"stocks","active":"true","limit":10}).get("response",{})

    points=sorted({(q,x["cusip"]) for x in cusips for q in (x["quarter"],x["prior"])})
    summaries=[]
    captured=[]
    with ThreadPoolExecutor(max_workers=7) as pool:
        # Requests for dated identity and the oldest historical report quarters take priority.
        packets={}
        for part in batched(points,32):
            budget(25_000_000)
            packets.update(zip(part,pool.map(lambda args:cusip_fetch(*args),part),strict=True))
        for row in cusips:
            exact=[]
            for q in (row["prior"],row["quarter"]):
                found=packets[q,row["cusip"]].get("results",[])
                r=found[0] if len(found)==1 else {}
                same=r.get("ticker")==row["ticker"] and key_cik(r)==row["cik"] and r.get("type")=="CS"
                exact.append(r.get("share_class_figi") if same else None)
            summaries.append({**row,"share_class_figi_each_date":exact,"both_dated_vendor_matches":bool(exact[0] and exact[0]==exact[1]),
                              "strict_original_verification":False})
        save_json(REPORT/"cusip_enrichment.json",{"rows":summaries})
        for part in batched(market,40):
            budget(25_000_000)
            captured.extend(pool.map(detail,part))
            save_json(REPORT/"reference_progress.json",{"reference_completed":len(captured),"planned":len(market),
                      "cusip_candidate_pairs":len(summaries),"requests":dict(client.count),
                      "runtime_seconds":round(perf_counter()-start,3)})
        def events(r):
            t=r["observed_ticker"]
            dst=f"ticker_events/{quote(t,safe='')}.json.gz"
            saved=save_single(client,dst,f"/vX/reference/tickers/{quote(t,safe='')}/events",{},allow_errors=True)
            return {"prior_ticker":r["prior_ticker"],"ticker":t,"status":saved["status"],
                    "raw_events":len(saved.get("response",{}).get("results",{}).get("events",[]))}
        aliases=list(pool.map(events,{r["observed_ticker"]:r for r in transition}.values()))
    keep={"market_cap","share_class_shares_outstanding","weighted_shares_outstanding"}
    paths=[]
    for split in ("development","locked"):
        rows=[r for r in captured if partition(r["market_day"].isoformat())==split]
        path=DATA/split/"company_reference"/"dated_snapshots.parquet"
        path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        tmp=path.with_suffix(".partial")
        pq.write_table(union_arrow(rows),tmp,compression="zstd")
        tmp.replace(path)
        paths.append({"partition":split,"path":str(path),"rows":len(rows),"sha256":file_hash(path),
                      "data_bytes":path.stat().st_size,
                      "distinct_ticker_strings":len({r["ticker"] for r in rows if r["ticker"]}),
                      "available_numeric_fields":{k:sum(r[k] is not None for r in rows) for k in sorted(keep)}})
    auc=targeted_auction_controls(client)
    dates=Counter((r["quarter"],r["both_dated_vendor_matches"]) for r in summaries)
    saves={"dated_company_snapshots":paths,"request_status_counts":dict(Counter(r["request_status"] for r in captured)),
           "historical_dates":[str(min(r["market_day"] for r in captured)),str(max(r["market_day"] for r in captured))],
           "identity_consistent":sum(r["identity_consistent"] for r in captured),"company_sample_total":len(captured),
           "new_cusip_corrob":[{"quarter":q,"corroborated":dates[q,True],"unconfirmed":dates[q,False]} for q in
                               sorted({r["quarter"] for r in summaries})],
           "strict_cusip_upgrades":0,"ticker_events":aliases,"targeted_auction_controls":auc,
           "sec_share_count_comparison":compare_sec_shares(captured),
           "requests":dict(client.count),"response_bytes":dict(client.bytes),"runtime_seconds":round(perf_counter()-start,3),
           "peak_rss_bytes":peak_rss_bytes(),"storage_and_free_start_end":[opening,budget()]}
    save_json(output,saves)
    return saves


def filing_depth_probes(client):
    findings={}
    groups={
        "annual_recent":(FILINGS["annual_sections"],{"ticker":"AAPL","section":"risk_factors","limit":2,"sort":"filing_date.desc"}),
        "annual_old":(FILINGS["annual_sections"],{"cik":"0000320193","filing_date.gte":"2020-01-01",
                                                 "filing_date.lt":"2023-01-01","limit":2}),
        "business_recent":(FILINGS["annual_sections"],{"ticker":"AAPL","section":"business","limit":2}),
        "annual_unfiltered_floor":(FILINGS["annual_sections"],{"limit":3,"sort":"filing_date.asc"}),
        "text_floor":(FILINGS["material_event_text"],{"limit":3,"sort":"filing_date.asc"}),
        "text_ceiling":(FILINGS["material_event_text"],{"limit":3,"sort":"filing_date.desc"}),
        "disclosure_floor":(FILINGS["event_disclosures"],{"limit":3,"sort":"filing_date.asc"}),
        "risk_floor":(FILINGS["risk_factors"],{"limit":3,"sort":"filing_date.asc"}),
        "risk_ceiling":(FILINGS["risk_factors"],{"limit":3,"sort":"filing_date.desc"}),
    }
    for name,(path,q) in groups.items():
        status,body,at=allowed_probe(client,path,q)
        present=body.get("results",[])
        dates=sorted(r.get("filing_date","") for r in present if r.get("filing_date"))
        findings[name]={"http_status":status,"rows":len(present),"first":dates[0] if dates else None,
                        "latest":dates[-1] if dates else None,
                        "sections":dict(Counter(r.get("section","") for r in present)),
                        "retrieved_at":at,"request_id":body.get("request_id"),"path":path,"params":q,
                        "error":str(body.get("error") or body.get("message") or "")[:320] if status!=200 else None}
    return findings


def sec_accession(row):
    import re
    acc=row.get("accession_number")
    if isinstance(acc,str) and re.fullmatch(r"\d{10}-\d{2}-\d{6}",acc):
        return acc
    url=row.get("filing_url","") or ""
    match=re.search(r"(?<!\d)(\d{10})-?(\d{2})-?(\d{6})(?!\d)",url)
    return "-".join(match.groups()) if match else None


def filing_batch(client,name,url,cik,a,b):
    root=DATA/partition(a.isoformat())/"sec_extracts"/name
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    path=root/(f"{int(cik):010d}_{a}.parquet")
    receipt=path.with_suffix(".json")
    if path.exists() and receipt.exists():
        item=load(receipt)
        if file_hash(path)!=item["sha256"]:
            raise ValueError("Completed filing capture changed")
        return item
    params={"cik":f"{int(cik):010d}","filing_date.gte":a.isoformat(),"filing_date.lt":b.isoformat(),"limit":75}
    if name=="edgar_index":
        params["form_type"]="8-K"
    outputs=[]
    index=[]
    hashes=set()
    for i,(body,clock) in enumerate(pages(client,url,params,max_pages=45)):
        for r in body.get("results",[]):
            d=date.fromisoformat(r["filing_date"])
            if not a<=d<b:
                raise ValueError("Filing date crosses its capture partition")
            canon=query_digest(r)
            if canon in hashes:
                continue
            hashes.add(canon)
            main=r.get("items_text") or r.get("text") or r.get("supporting_text")
            rest={k:v for k,v in r.items() if k not in {"items_text","text","supporting_text","filing_date","filing_url","section"}}
            outputs.append({"cik":int(cik),"filing_date":d,"accession":sec_accession(r),"sec_url":r.get("filing_url"),
                            "section":r.get("section"),"text":main,"endpoint_fields_json":json.dumps(rest,sort_keys=True),
                            "row_sha256":canon,"page_id":i,"retrieved_at":datetime.fromisoformat(clock),
                            "retrospective_vendor_classification":name in {"event_disclosures","risk_factors"},
                            "historical_vendor_release_verified":False})
        index.append({"request_id":body.get("request_id"),"retrieved_at":clock,"sha256":query_digest(body),
                      "rows":len(body.get("results",[]))})
    schema=pa.schema([("cik",pa.int64()),("filing_date",pa.date32()),("accession",pa.string()),
                       ("sec_url",pa.string()),("section",pa.string()),("text",pa.string()),
                       ("endpoint_fields_json",pa.string()),("row_sha256",pa.string()),("page_id",pa.int32()),
                       ("retrieved_at",pa.timestamp("us",tz="UTC")),("retrospective_vendor_classification",pa.bool_()),
                       ("historical_vendor_release_verified",pa.bool_())])
    tmp=path.with_suffix(".partial")
    pq.write_table(pa.Table.from_pylist(outputs,schema=schema),tmp,compression="zstd",compression_level=3)
    tmp.replace(path)
    result={"cik":int(cik),"family":name,"path":str(path),"date_bounds":[a.isoformat(),b.isoformat()],
            "date_range":[min((str(r["filing_date"]) for r in outputs),default=None),
                          max((str(r["filing_date"]) for r in outputs),default=None)],
            "rows":len(outputs),"sha256":file_hash(path),"bytes":path.stat().st_size,"pages":index,
            "sections":dict(Counter(r["section"] for r in outputs if r["section"])),
            "with_accessions":sum(bool(r["accession"]) for r in outputs),
            "text_rows":sum(bool(r["text"]) for r in outputs),"params":params}
    save_json(receipt,result)
    return result


def compare_sec_captures(captures):
    from alpha_engine.config import load_settings
    from alpha_engine.data.storage import Store
    cfg=load_settings(Path("config/settings.yaml"))
    eligible=[c for c in captures if c["rows"] and c["date_bounds"][1]<=LOCK.isoformat()]
    if not eligible:
        return {"existing_sec_match":0}
    with Store(cfg.data_dir,cfg.batch_size,resources=cfg.storage,read_only=True) as store:
        counts=store.db.execute("""WITH extract AS (
            SELECT accession,cik,filing_date FROM read_parquet(?) WHERE accession IS NOT NULL),
            source AS (SELECT x.*,f.acceptance_at,f.filed_date AS local_date
                       FROM extract x LEFT JOIN filings f ON x.cik=f.cik AND x.accession=f.accession AND f.provider='sec')
            SELECT count(*),count(acceptance_at),count_if(filing_date=local_date)
            FROM source""",[[x["path"] for x in eligible]]).fetchone()
    return {"extract_rows_with_accession":counts[0],"prior_local_sec_acceptance_proxy_matches":counts[1],
            "local_filing_date_agrees":counts[2],"authoritative_document_replacements":0}


def run_filings(client):
    output=REPORT/"filings.json"
    if output.exists():
        return load(output)
    opening=budget(350_000_000)
    start=perf_counter()
    client.rest_interval=.14
    client.rest_cap=1200
    depth=filing_depth_probes(client)
    save_json(REPORT/"filing_depth.json",depth)
    from hashlib import sha256
    roster=sorted(set(pq.read_table(REPORT.parent/"phase9"/"text_scored_roster.parquet",columns=["cik"])
                            .column(0).to_pylist()),
                  key=lambda x:sha256(f"sec-vendor-comparison-v1/{x}".encode()).digest())[:36]
    civ=sorted(set(roster)|{320193,789019,19617,1652044,1418091,1764925})
    jobs=[]
    dev=date(2020,1,1)
    recent=date(2024,1,1)
    for cik in civ:
        jobs.extend((name,FILINGS[name],cik,dev,LOCK) for name in ("material_event_text","edgar_index","event_disclosures"))
        if depth["annual_old"]["http_status"]==200 and (depth["annual_old"]["rows"] or
           (depth["annual_unfiltered_floor"]["first"] or "9999")<LOCK.isoformat()):
            jobs.append(("annual_sections",FILINGS["annual_sections"],cik,dev,LOCK))
    if depth["annual_recent"]["http_status"]==200 and depth["annual_recent"]["rows"] or depth["business_recent"]["rows"]:
        jobs.extend(("annual_sections",FILINGS["annual_sections"],cik,recent,date(2025,1,1)) for cik in civ[:20])
    for cik in civ[:18]:
        jobs.append(("risk_factors",FILINGS["risk_factors"],cik,recent,date(2025,1,1)))
    frozen(REPORT/"filings_plan.json",{"cohort_ciks":civ,"batches":jobs,"bulk_13f_requests":0,
                                      "taxonomy_evidence_is_retrospective":True})
    collected=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for part in batched(jobs,12):
            budget(35_000_000)
            collected.extend(pool.map(lambda args:filing_batch(client,*args),part))
            save_json(REPORT/"filings_progress.json",{"batches":len(collected),"target":len(jobs),
                       "rows":sum(x["rows"] for x in collected),"requests":dict(client.count)})
    by_group={}
    for k in sorted({r["family"] for r in collected}):
        matched=[r for r in collected if r["family"]==k and r["rows"]]
        by_group[k]={"rows":sum(r["rows"] for r in matched),"ciks":len({r["cik"] for r in matched}),
                     "date_range":[min((r["date_range"][0] for r in matched),default=None),
                                   max((r["date_range"][1] for r in matched),default=None)],
                     "development":sum(r["rows"] for r in matched if r["date_bounds"][1]<=LOCK.isoformat()),
                     "locked":sum(r["rows"] for r in matched if r["date_bounds"][0]>=LOCK.isoformat()),
                     "with_accession":sum(r["with_accessions"] for r in matched)}
    result={"families":by_group,"archive":collected,"overlap_with_local_sec":compare_sec_captures(collected),
            "depth_probes":depth,"md_and_a_historical_support_verified":False,"requests":dict(client.count),
            "response_bytes":dict(client.bytes),"runtime_seconds":round(perf_counter()-start,3),
            "peak_rss_bytes":peak_rss_bytes(),"storage_and_free_start_end":[opening,budget()]}
    save_json(output,result)
    return result


def finra_volume_crosscheck():
    """Read three official daily summaries to identify an independent archive route."""
    from urllib.request import Request, build_opener
    from urllib.error import HTTPError, URLError
    from alpha_engine.data.providers.transport import NoRedirect
    out=[]
    for day in ("2020-03-16","2022-12-13","2024-02-06"):
        suffix=day.replace("-","")
        url=f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{suffix}.txt"
        try:
            with build_opener(NoRedirect()).open(Request(url,headers={"User-Agent":"AlphaEngine research"}),
                                                timeout=12) as f:
                status=f.status
                data=f.read(3_000_001)
        except HTTPError as error:
            status,data=error.code,b""
        except (URLError,OSError):
            status,data=0,b""
        result={"date":day,"url":url,"status":status,"retrieved_at":datetime.now(UTC).isoformat()}
        if status==200 and len(data)<=3_000_000:
            rows=[r.split("|") for r in data.decode("utf-8-sig").splitlines()
                  if r.startswith(suffix+"|")]
            controls={t:[{"short_volume":int(r[2]),"short_exempt_volume":int(r[3]),"total_volume":int(r[4])}
                      for r in rows if r[1]==t] for t in ("AAPL","IWM","SPY")}
            result.update(rows=len(rows),sha256=query_digest(data.decode("utf-8-sig")),
                          bytes=len(data),ticker_controls=controls)
        out.append(result)
    return out


def run_supplement(client):
    dest=REPORT/"supplement.json"
    if dest.exists():
        return load(dest)
    start=perf_counter()
    budget(140_000_000)
    client.rest_cap=250
    client.rest_interval=.16
    jobs={
        "stock_snapshot":("/v2/snapshot/locale/us/markets/stocks/tickers/AAPL",{},"last"),
        "insider_holdings":("/stocks/insiders/vX/holdings",{"limit":2,"ticker":"AAPL"},"filing_date"),
        "esann_sorted_oldest":(FILINGS["annual_sections"],{"limit":3,"sort":"period_end.asc"},"filing_date"),
        "esann_sorted_latest":(FILINGS["annual_sections"],{"limit":3,"sort":"period_end.desc"},"filing_date"),
        "short_no_early_activity_check":(SHORT["short_volume"][0],{"ticker":"AAPL","date":"2022-12-13","limit":3},"date"),
        "company_exchange_codes":("/v3/reference/exchanges",{"asset_class":"stocks","locale":"us"},"date"),
    }
    statuses={}
    for name,(url,params,clock) in jobs.items():
        status,packet,when=allowed_probe(client,url,params)
        found=packet.get("results") or []
        d=sorted(r[clock] for r in found if r.get(clock))
        statuses[name]={"http_status":status,"results":len(found),"newest_returned_date":d[-1] if d else None,
                        "earliest_returned_date":d[0] if d else None,"retrieved_at":when,"field_names":sorted(packet),
                        "item_field_names":sorted({k for row in found for k in row})}
        if name=="company_exchange_codes" and status==200:
            report_atomic_gzip(RAW/"catalog/exchanges.json.gz",{"response":packet,"receipt":statuses[name],
                                  "sha256":query_digest(packet)})
    plan=load(REPORT/"filings_plan.json")["cohort_ciks"]
    captured=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        captured=list(pool.map(lambda cik:filing_batch(client,"risk_factors",FILINGS["risk_factors"],cik,
                                                      date(2020,1,1),LOCK),plan))
    independent=finra_volume_crosscheck()
    info={"supplemental_tests":statuses,"finra_daily_controls":independent,
          "retrospective_pre_2023_risk_factor_rows":sum(p["rows"] for p in captured),
          "distinct_risk_ciks_with_rows":len({p["cik"] for p in captured if p["rows"]}),
          "risk_has_mapped_accession_rows":sum(p["with_accessions"] for p in captured),
          "risk_sidecars":captured,"requests":dict(client.count),"outside_provider_http":len(independent),
          "response_bytes":dict(client.bytes),"runtime_seconds":round(perf_counter()-start,3),
          "peak_rss_bytes":peak_rss_bytes()}
    save_json(dest,info)
    return info
