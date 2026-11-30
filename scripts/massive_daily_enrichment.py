"""Capture only incremental fields from grouped Massive daily aggregates."""
from collections import Counter
from datetime import datetime, UTC
from zipfile import BadZipFile
import math

from massive_gate_diagnostics import file_rows


def compare_grouped(day,rows):
    try:
        raw=file_rows(day)
    except (FileNotFoundError,BadZipFile):
        return {}
    result=Counter()
    for r in rows:
        p=raw.get(r["T"])
        if p is None:
            continue
        result["paired_raw_symbol_sessions"]+=1
        result["open_within_cent"]+=abs(p["o"]-r["o"])<=.010000001
        result["close_within_cent"]+=abs(p["c"]-r["c"])<=.010000001
        result["volume_equal"]+=p["v"]==r.get("v")
        result["transaction_count_equal"]+=p["n"]==r.get("n")
        result["file_zero_grouped_positive"]+=p["n"]==0 and (r.get("v") or 0)>0 and (r.get("n") or 0)>0
        if r.get("vw") and math.isfinite(r["vw"]):
            result["vwap_outside_print_ohlc"]+=not r["l"]<=r["vw"]<=r["h"]
    return dict(result)


def daily_fields(rows, raw, day):
    """Keep incremental fields; S3 remains the canonical OHLCV source."""
    from datetime import date
    from zoneinfo import ZoneInfo
    result=[]
    symbols=set()
    ny=ZoneInfo("America/New_York")
    session=date.fromisoformat(day)
    for r in rows:
        ticker=r["T"]
        if not ticker or ticker in symbols:
            raise ValueError("Grouped result has a repeated or blank ticker")
        symbols.add(ticker)
        stamp=int(r["t"])
        clock=datetime.fromtimestamp(stamp/1000,UTC)
        if clock.astimezone(ny).date()!=session:
            raise ValueError("Grouped result has the wrong New York date")
        source=raw.get(ticker)
        volume=r.get("v")
        count=r.get("n")
        vwap=r.get("vw")
        if vwap is not None and not math.isfinite(vwap):
            raise ValueError("Non-finite grouped VWAP")
        result.append({"session":session,"ticker":ticker,"vwap":float(vwap) if vwap is not None else None,
                       "grouped_volume_if_different":float(volume) if volume is not None and
                           (source is None or source["v"]!=volume) else None,
                       "grouped_transactions_if_different":int(count) if count is not None and
                           (source is None or source["n"]!=count) else None,
                       "has_flat_file_symbol":source is not None,"positive_grouped_activity":bool(volume and count and volume>0 and count>0),
                       "grouped_close_conflict":bool(source and abs(source["c"]-r["c"])>.010000001),
                       "grouped_open_conflict":bool(source and abs(source["o"]-r["o"])>.010000001),
                       "grouped_bar_time_utc":clock})
    return sorted(result,key=lambda e:e["ticker"])


def evidence_schema():
    import pyarrow as pa
    return pa.schema([
        ("session",pa.date32()),("ticker",pa.string()),("vwap",pa.float64()),
        ("grouped_volume_if_different",pa.float64()),("grouped_transactions_if_different",pa.int64()),
        ("has_flat_file_symbol",pa.bool_()),("positive_grouped_activity",pa.bool_()),
        ("grouped_close_conflict",pa.bool_()),("grouped_open_conflict",pa.bool_()),
        ("grouped_bar_time_utc",pa.timestamp("ms",tz="UTC")),
    ])


def run_daily(client):
    from concurrent.futures import ThreadPoolExecutor
    from collections import defaultdict
    from time import perf_counter
    import pyarrow as pa
    import pyarrow.parquet as pq

    from alpha_engine.data.ingestion import peak_rss_bytes
    from alpha_engine.features.conditional_paths import save_json
    from massive_archive import archive_listing, connect, file_hash, literal, sql_paths
    from massive_acceptance import load, frozen
    from massive_enrichment import DATA, REPORT, GROUPED, budget, partition, query_digest

    dest=REPORT/"daily.json"
    if dest.exists():
        return load(dest)
    start=perf_counter()
    pilot=load(REPORT/"capability_probe.json")["tests"]
    good=[r for k,r in pilot.items() if k.startswith("grouped_") and r["status"]==200]
    if len(good)<6 or any(r.get("vwap_positive_count",0)<.9*r["sample_rows"] for r in good):
        raise RuntimeError("The daily enrichment pilot did not demonstrate broad VWAP coverage")
    client.rest_interval=.115
    client.rest_cap=2650
    indexed=archive_listing()
    frozen(REPORT/"grouped_plan.json",{"start":indexed[0]["day"],"end":indexed[-1]["day"],
         "sessions":len(indexed),"exclude_otc":True,"adjusted":False,
         "persist_only_incremental_fields":True,"estimated_growth_ceiling_bytes":1_400_000_000})
    usage,free=budget(1_400_000_000)
    # November 28 returned HTTP 403 while the other requests in the same
    # three-session batch succeeded. Continue with the entitled range.
    denied={"2016-11-28":{"http_status":403,"reason":"earliest grouped REST date outside observed entitlement"}}
    frozen(REPORT/"grouped_entitlement_exceptions.json",denied)
    indexed=[item for item in indexed if item["day"] not in denied]
    by_month=defaultdict(list)
    for entry in indexed:
        by_month[entry["day"][:7]].append(entry["day"])
    progress=DATA/"_work_grouped"
    progress.mkdir(parents=True,exist_ok=True,mode=0o700)
    def fetch(day):
        local=progress/(day+".parquet")
        receipt=progress/(day+".json")
        if local.exists() and receipt.exists():
            old=load(receipt)
            if old["projected_parquet_sha256"]!=file_hash(local):
                raise ValueError("Staged daily field digest changed")
            return old
        params={"adjusted":"false","include_otc":"false"}
        status,body,at=client.rest(f"{GROUPED}/{day}",params)
        rows=body.get("results",[])
        if not rows or body.get("resultsCount",len(rows))!=len(rows):
            raise ValueError("Incomplete grouped daily response")
        raw=file_rows(day)
        projected=daily_fields(rows,raw,day)
        table=pa.Table.from_pylist(projected,schema=evidence_schema())
        tmp=local.with_suffix(".partial")
        pq.write_table(table,tmp,compression="zstd")
        tmp.replace(local)
        item={"day":day,"rows":len(projected),"request_id":body.get("request_id"),"retrieved_at":at,
              "http_status":status,"response_sha256":query_digest(body),"projected_parquet_sha256":file_hash(local),
              "vwap_positive":sum(bool(r["vwap"] is not None and r["vwap"]>0) for r in projected),
              "without_flat_symbol":sum(not r["has_flat_file_symbol"] for r in projected),
              "grouped_open_conflict":sum(r["grouped_open_conflict"] for r in projected),
              "grouped_close_conflict":sum(r["grouped_close_conflict"] for r in projected),
              "grouped_volume_distinct":sum(r["grouped_volume_if_different"] is not None for r in projected),
              "grouped_tx_count_distinct":sum(r["grouped_transactions_if_different"] is not None for r in projected),
              "execution_basis":"vendor_grouped_daily_not_auction",
              "publication_observed":None}
        save_json(receipt,item)
        return item
    batches=[]
    with connect() as con, ThreadPoolExecutor(max_workers=14) as pool:
        for month,days in sorted(by_month.items()):
            folder=DATA/partition(days[0])/"daily_vwap"
            folder.mkdir(parents=True,exist_ok=True,mode=0o700)
            target=folder/(month+".parquet")
            rec=target.with_suffix(".json")
            budget(35_000_000)
            if target.exists() and rec.exists():
                unit=load(rec)
                if unit["sha256"]!=file_hash(target) or [r["day"] for r in unit["sessions"]]!=days:
                    raise ValueError("Monthly grouped output or session count changed")
            else:
                sessions=list(pool.map(fetch,days))
                files=sql_paths([progress/(d+".parquet") for d in days])
                tmp=target.with_suffix(".partial")
                con.execute(f"""COPY (SELECT * FROM read_parquet({files}) ORDER BY ticker,session)
                    TO {literal(tmp)} (FORMAT parquet,COMPRESSION zstd,COMPRESSION_LEVEL 3,ROW_GROUP_SIZE 32768)""")
                count,distinct=con.execute(f"""SELECT count(*),count(distinct (session,ticker))
                                        FROM read_parquet({literal(tmp)})""").fetchone()
                if count!=distinct or count!=sum(r["rows"] for r in sessions):
                    raise ValueError("Monthly grouped projection is incomplete")
                unit={"sessions":sessions,"rows":count,"size":tmp.stat().st_size,"sha256":file_hash(tmp),"path":str(target)}
                tmp.replace(target)
                save_json(rec,unit)
            # Staging files are generated by this command and are superseded by the checked monthly output.
            for d in days:
                (progress/(d+".parquet")).unlink(missing_ok=True)
                (progress/(d+".json")).unlink(missing_ok=True)
            batches.append(unit)
            save_json(REPORT/"daily_progress.json",{"monthly_partitions":len(batches),"last_month":month,
                       "sessions":sum(len(x["sessions"]) for x in batches),"rows":sum(x["rows"] for x in batches),
                       "requests":dict(client.count),"runtime_seconds":round(perf_counter()-start,3)})
    summaries=Counter()
    keys=("rows","vwap_positive","without_flat_symbol","grouped_open_conflict","grouped_close_conflict",
          "grouped_volume_distinct","grouped_tx_count_distinct")
    for unit in batches:
        for s in unit["sessions"]:
            summaries.update({k:s[k] for k in keys})
    indices=[{"month":x["sessions"][0]["day"][:7],"path":x["path"],"bytes":x["size"],
              "rows":x["rows"],"sha256":x["sha256"],"days":len(x["sessions"])} for x in batches]
    final,space=budget()
    result={"date_range":[indexed[0]["day"],indexed[-1]["day"]],"totals":dict(summaries),"months":indices,
            "denied_dates":denied,"cached_first_attempt_successes":2,
            "data_bytes":sum(x["size"] for x in batches),"requests":dict(client.count),"response_bytes":dict(client.bytes),
            "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes(),
            "storage_and_free_start_end":[[usage,free],[final,space]],"queued_after_final_date":0}
    save_json(dest,result)
    return result


def run_open_close(client):
    """Capture sparse before/after-session marks without a second OHLCV history."""
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from datetime import date
    from itertools import batched
    from time import perf_counter
    from urllib.parse import quote
    import pyarrow.parquet as pq

    from alpha_engine.data.ingestion import peak_rss_bytes
    from alpha_engine.features.conditional_paths import save_json
    from massive_acceptance import frozen, load
    from massive_archive import file_hash
    from massive_enrichment import DATA, RAW, REPORT, budget, partition
    from massive_compact_enrichment import save_single, union_arrow

    dest=REPORT/"open_close.json"
    if dest.exists():
        return load(dest)
    start=perf_counter()
    client.rest_interval=.15
    client.rest_cap=270
    days=("2016-12-02","2017-06-30","2018-12-24","2019-07-22","2020-03-19","2020-08-31",
          "2021-07-20","2022-10-26","2022-12-13","2025-10-31","2026-11-24")
    tickers=("AAPL","MSFT","AMZN","NVDA","JPM","IBM","SPY","IWM","XLF","XLK","AAON","MATX","CRS","ELF",
             "TSLA","GOOG","GOOGL","WORK","TWTR","GRPN","WBA")
    reference={d:file_rows(d) for d in days}
    pairs=[(d,t) for d in days for t in tickers if t in reference[d]]
    frozen(REPORT/"open_close_plan.json",{"date_symbols":pairs,"raw_prices":"unadjusted","source":"vendor daily summary"})
    opening=budget(20_000_000)
    def fetch(item):
        day,tick=item
        symbol=quote(tick,safe='')
        stage=f"_open_work/{day}_{symbol}.json.gz"
        keep={"symbol","from","open","close","preMarket","afterHours","volume"}
        response=save_single(client,stage,f"/v1/open-close/{symbol}/{day}",{"adjusted":"false"},
                            allow_errors=True,project=lambda r:{k:v for k,v in r.items() if k in keep})
        o=response.get("response") or {}
        source=reference[day][tick]
        if o and (o["from"]!=day or o["symbol"]!=tick):
            raise ValueError("Open-close response crosses its dated identity")
        result={"observation_date":date.fromisoformat(day),"ticker":tick,"http_status":response["status"],
                "pre_market_mark":o.get("preMarket"),"after_hours_mark":o.get("afterHours"),
                "open_if_differs":o.get("open") if o.get("open")!=source["o"] else None,
                "close_if_differs":o.get("close") if o.get("close")!=source["c"] else None,
                "volume_if_differs":o.get("volume") if o.get("volume")!=source["v"] else None,
                "retrieved_at":datetime.fromisoformat(response["retrieved_at"]),"request_id":response["request_id"],
                "response_sha256":response["sha256"],"historical_publication_verified":False}
        return result,stage
    records=[]
    staged=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for part in batched(pairs,24):
            for r,tmp in pool.map(fetch,part):
                records.append(r)
                staged.append(tmp)
    outputs=[]
    for split in ("development","locked"):
        sub=[x for x in records if partition(x["observation_date"].isoformat())==split]
        if not sub:
            continue
        p=DATA/split/"open_close"/"sparse_panel.parquet"
        p.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        tmp=p.with_suffix(".partial")
        pq.write_table(union_arrow(sub),tmp,compression="zstd")
        tmp.replace(p)
        outputs.append({"path":str(p),"rows":len(sub),"sha256":file_hash(p),"bytes":p.stat().st_size,
            "dates":[min(str(x["observation_date"]) for x in sub),max(str(x["observation_date"]) for x in sub)],
            "distinct_tickers":len({r["ticker"] for r in sub}),"request_status":dict(Counter(r["http_status"] for r in sub)),
            "pre_market_rows":sum(bool(r["pre_market_mark"]) for r in sub),
            "after_hours_rows":sum(bool(r["after_hours_mark"]) for r in sub),
            "open_differs":sum(r["open_if_differs"] is not None for r in sub),
            "close_differs":sum(r["close_if_differs"] is not None for r in sub),
            "volume_differs":sum(r["volume_if_differs"] is not None for r in sub)})
    result={"outputs":outputs,"requests":dict(client.count),"response_bytes":dict(client.bytes),
            "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes(),
            "storage_and_free_start_end":[opening,budget()]}
    save_json(dest,result)
    for p in staged:
        (RAW/p).unlink(missing_ok=True)
    return result
