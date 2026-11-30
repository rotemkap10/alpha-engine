"""Build read-only DuckDB views of isolated Massive Parquet partitions."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from hashlib import sha256
from itertools import batched
from time import perf_counter
from zoneinfo import ZoneInfo

import duckdb
import pyarrow as pa

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.source import grid
from massive_acceptance import LOCK, load, path_for
from run_massive_developer import PROCESSED, RAW, REPORT, check_space, fetch_object

FIRST = "2016-11-28"
LAST = "2026-11-25"
NY = ZoneInfo("America/New_York")


def archive_listing():
    entries = [r for r in load(REPORT/"s3_listing.json") if FIRST<=r["day"]<=LAST]
    if not entries or entries[0]["day"]!=FIRST or entries[-1]["day"]!=LAST:
        raise ValueError("The listing does not cover both verified endpoints")
    return entries


def connect():
    con=duckdb.connect()
    tmp=PROCESSED/"tmp"
    tmp.mkdir(parents=True,exist_ok=True)
    con.execute("SET threads = 2")
    con.execute("SET memory_limit = '550MiB'")
    con.execute("SET max_temp_directory_size = '768MiB'")
    con.execute("SET preserve_insertion_order = false")
    con.execute("SET temp_directory = "+literal(tmp))
    return con


def literal(x):
    return "'"+str(x).replace("'","''")+"'"


def sql_paths(paths):
    return "["+",".join(literal(p) for p in paths)+"]"


def daily_paths(*, development):
    base = PROCESSED/("development" if development else "locked")/"daily"
    paths = sorted(base.glob("????-??.parquet"))
    if development and any(p.stem>=LOCK.isoformat()[:7] for p in paths):
        raise ValueError("Strategy-facing market paths cross the frozen holdout")
    return paths


def write_month(con, month, receipts):
    days=[r["day"] for r in receipts]
    if not days or any(day[:7]!=month for day in days) or len(set(days))!=len(days):
        raise ValueError("The input receipts do not describe distinct sessions in one month")
    is_development=month<LOCK.isoformat()[:7]
    root=PROCESSED/("development" if is_development else "locked")/"daily"
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    parquet=root/(month+".parquet")
    receipt=parquet.with_suffix(".json")
    expected=sum(r["rows"] for r in receipts)
    input_digest=sha256("".join(r["sha256"] for r in receipts).encode()).hexdigest()
    if parquet.exists() and receipt.exists():
        saved=load(receipt)
        if saved["input_sha256"]!=input_digest or saved["normalized_sha256"]!=file_hash(parquet):
            raise ValueError("Monthly Parquet or its recorded source membership changed")
        return saved
    rows=[]
    for r in receipts:
        day=date.fromisoformat(r["day"])
        rows.append({"filename":str(path_for(r["day"])),"session":day,
                     "expected_window_start":int(datetime.combine(day,datetime.min.time(),NY).timestamp())*10**9,
                     "source_sha256":r["sha256"],"retrieved_at":datetime.fromisoformat(r["received_at"])})
    con.register("files",pa.Table.from_pylist(rows))
    paths=sql_paths([r["filename"] for r in rows])
    columns="{'ticker':'VARCHAR','volume':'DOUBLE','open':'DOUBLE','close':'DOUBLE','high':'DOUBLE','low':'DOUBLE','window_start':'BIGINT','transactions':'BIGINT'}"
    source=f"read_csv({paths}, header=true, delim=',', auto_detect=false, compression='gzip', columns={columns}, filename=true)"
    con.execute(f"""CREATE OR REPLACE TEMP VIEW block AS
        SELECT session,ticker,open,high,low,close,volume,transactions AS transaction_count,
               window_start,source_sha256,retrieved_at,
               COALESCE(isfinite(open) AND isfinite(high) AND isfinite(low) AND isfinite(close)
                   AND isfinite(volume) AND low>0 AND volume>0 AND transactions>0
                   AND low<=least(open,close) AND high>=greatest(open,close),false) AS valid_ohlcv,
               coalesce(window_start=expected_window_start,false) AS valid_window_start
        FROM {source} JOIN files USING (filename)""")
    temp=parquet.with_suffix(".partial")
    con.execute(f"""COPY (SELECT * FROM block ORDER BY ticker,session) TO {literal(temp)}
                   (FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL 3, ROW_GROUP_SIZE 32768)""")
    totals=con.execute(f"""SELECT count(*),count(DISTINCT (session,ticker)),count(*) FILTER(WHERE NOT valid_ohlcv),
                          count(*) FILTER(WHERE NOT valid_window_start),count(DISTINCT session),
                          count(DISTINCT session) FILTER(WHERE ticker='SPY' AND valid_ohlcv AND valid_window_start),
                          count(DISTINCT session) FILTER(WHERE ticker='IWM' AND valid_ohlcv AND valid_window_start)
                          FROM read_parquet({literal(temp)})""").fetchone()
    source_hash=con.execute("SELECT bit_xor(hash(r)) FROM block AS r").fetchone()[0]
    normalized_hash=con.execute(f"SELECT bit_xor(hash(r)) FROM read_parquet({literal(temp)}) AS r").fetchone()[0]
    if expected!=totals[0] or source_hash!=normalized_hash or totals[4]!=len(rows):
        raise ValueError(f"Source equivalence or receipt membership failed for {month}")
    timing_exceptions=[]
    if totals[3]:
        timing_exceptions=[[day.isoformat(),window,n] for day,window,n in con.execute(f"""
            SELECT session,window_start,count(*) FROM read_parquet({literal(temp)})
            WHERE NOT valid_window_start GROUP BY 1,2 ORDER BY 1,2""").fetchall()]
    temp.replace(parquet)
    con.unregister("files")
    report={"month":month,"partition":"development" if is_development else "locked","rows":expected,
            "invalid_ohlcv":totals[2],"misaligned_daily_rows":totals[3],"sessions":totals[4],
            "duplicate_extra_rows":totals[0]-totals[1],"timestamp_exceptions":timing_exceptions,
            "spy_valid_sessions":totals[5],"iwm_valid_sessions":totals[6],"source_row_hash_xor":source_hash,
            "input_sha256":input_digest,"normalized_sha256":file_hash(parquet),"parquet_bytes":parquet.stat().st_size}
    save_json(receipt,report)
    return report


def file_hash(path):
    with path.open("rb") as f:
        from hashlib import file_digest
        return file_digest(f,"sha256").hexdigest()


def bulk(client):
    start=perf_counter()
    requalified=REPORT/"requalification.json"
    first_gate=REPORT/"acceptance.json"
    gate=load(requalified if requalified.exists() else first_gate)
    if not gate["acquisition_accepted"]:
        raise RuntimeError("Paid daily archive intake did not pass the acceptance gate")
    if requalified.exists():
        from massive_requalification import REGISTRY, SAMPLE
        seal=load(REPORT/"requalification_precommit.json")
        if (sha256(REGISTRY.read_bytes()).hexdigest()!=seal["registry_sha256"]
                or list(SAMPLE)!=gate["fresh_days"] or not all(gate["gates"].values())):
            raise ValueError("Requalification evidence disagrees with the frozen protocol")
    indexed=archive_listing()
    listed_days={r["day"] for r in indexed}
    first,last=date.fromisoformat(FIRST),date.fromisoformat(LAST)
    days,_,_=grid(first,last+timedelta(days=1))
    expected={d.isoformat() for d in days}
    if expected-listed_days or listed_days-expected:
        save_json(REPORT/"calendar_differences.json",{"missing": sorted(expected-listed_days),
                                                      "extra":sorted(listed_days-expected)})
        raise ValueError("The signed listing differs from the XNYS calendar")
    initial,free=check_space()
    unseen=sum(r["bytes"] for r in indexed if not path_for(r["day"]).exists())
    check_space(unseen+2_000_000_000)
    records=[]
    def fetch(row):
        result=fetch_object(client,row["day"])
        if result["bytes"]!=row["bytes"] or (row["etag"] and result["etag"] and
            row["etag"].strip('"')!=result["etag"].strip('"')):
            raise ValueError("Downloaded object differs from the frozen S3 listing")
        return result
    with ThreadPoolExecutor(max_workers=12) as pool:
        for batch in batched(indexed,48):
            check_space(sum(r["bytes"] for r in batch))
            records.extend(pool.map(fetch,batch))
            save_json(REPORT/"bulk_progress.json",{"sessions_received":len(records),"sessions_planned":len(indexed),
                       "last_verified":records[-1]["day"],"compressed_bytes":sum(r["bytes"] for r in records),
                       "s3_requests":client.count["s3"],"seconds":round(perf_counter()-start,3)})
    save_json(REPORT/"daily_source_manifest.json",records)
    acquired=perf_counter()
    grouped=defaultdict(list)
    for r in records:
        grouped[r["day"][:7]].append(r)
    with connect() as con:
        months=[write_month(con,month,rec) for month,rec in sorted(grouped.items())]
        names=set()
        for selected in (True,False):
            for month_paths in batched(daily_paths(development=selected),12):
                names.update(r[0] for r in con.execute(
                    f"SELECT DISTINCT ticker FROM read_parquet({sql_paths(month_paths)})").fetchall())
    final,free_after=check_space()
    output={"range":[FIRST,LAST],"source_days":len(records),"sessions_in_xnys_calendar":len(expected),
            "missing_calendar_dates":sorted(expected-listed_days),"extra_file_dates":sorted(listed_days-expected),
            "daily_rows":sum(m["rows"] for m in months),"symbol_strings":len(names),
            "rows_by_partition":dict(Counter({p:sum(m["rows"] for m in months if m["partition"]==p)
                                              for p in ("development","locked")})),
            "invalid_ohlcv_rows_preserved":sum(m["invalid_ohlcv"] for m in months),
            "misaligned_time_rows_preserved":sum(m["misaligned_daily_rows"] for m in months),
            "duplicate_extra_rows_preserved":sum(m.get("duplicate_extra_rows",0) for m in months),
            "benchmark_valid_sessions":{"SPY":sum(m["spy_valid_sessions"] for m in months),
                                        "IWM":sum(m["iwm_valid_sessions"] for m in months)},
            "source_compressed_bytes":sum(r["bytes"] for r in records),
            "normalized_parquet_bytes":sum(m["parquet_bytes"] for m in months),
            "month_partitions":len(months),"source_and_month_hashes":"verified",
            "phase_bytes_at_start_and_end":[initial,final],"free_bytes_at_start_and_end":[free,free_after],
            "runtime_seconds":round(perf_counter()-start,3),"acquisition_seconds":round(acquired-start,3),
            "peak_rss_bytes":peak_rss_bytes(),"provider_requests":client.count,
            "no_outcome_evaluation":True}
    save_json(REPORT/"bulk.json",output)
    return output
