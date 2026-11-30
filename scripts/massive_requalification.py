"""Requalify the independent daily sample and retain both sources for discrepancies."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from urllib.parse import quote, urlencode
from urllib.request import Request, build_opener
from urllib.error import HTTPError, URLError
from zoneinfo import ZoneInfo
import math
import csv
import gzip

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.alpaca import URL as ALPACA_BARS, parse_bar, read_headers
from alpha_engine.data.providers.transport import NoRedirect
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.phase6a_inputs import cited_universe
from audit_massive_probe import alpaca_day, comparison
from massive_acceptance import capture_pages, frozen, json_gzip, key_cik, load, report_atomic_gzip, snapshot
from massive_gate_diagnostics import file_rows, reasons
from run_massive_developer import RAW, REPORT, check_space, fetch_object, object_key, sanitize
import json

REGISTRY=Path("docs/MASSIVE_DEVELOPER_REQUALIFICATION_PROTOCOL.md")
SAMPLE=("2016-12-02","2017-06-30","2018-12-24","2019-07-22","2020-03-19","2020-08-28",
        "2020-08-31","2021-07-20","2022-10-26","2022-12-13","2025-10-31","2026-11-24")
NY=ZoneInfo("America/New_York")
VENUES={"XNAS","XNYS","XASE","ARCX","BATS","XCHI","IEXG","MEMX","LTSE","XPSX","XPHL","XCIS"}
BENCH={"SPY","IWM"}
TEST_SYMBOLS={"ZBZX","ZTEST","ZTST"}


def capture(client,name,path,params):
    dst=RAW/"requalification"/(name+".json.gz")
    if not dst.exists():
        status,packet,when=client.rest(path,params)
        report_atomic_gzip(dst,{"status":status,"params":params,"path":path,"retrieved_at":when,"data":packet})
    return json_gzip(dst)["data"]


def trade_value(row):
    if not row or not row.get("c") or not row.get("v"):
        return 0.
    return row["c"]*row["v"] if math.isfinite(row["c"]*row["v"]) else 0.


def has_activity(row):
    return bool(row and row.get("v",0)>0 and row.get("n",0)>0)


def explain_original(client):
    day="2020-09-01"
    original=file_rows(day)
    old=json_gzip(RAW/"diagnostics"/f"grouped_{day}.json.gz")["packet"]
    rest={r["T"]:r for r in old["results"] if r["T"] in original and
          reasons(original[r["T"]])=="zero_volume_and_transactions" and (r.get("v",0) or r.get("n",0))}
    status,head,_,when=client.entry(object_key(day),method="HEAD")
    exact_controls=[]
    def lookup(ticker):
        q={"ticker":ticker,"date":day,"limit":10}
        active=capture(client,"old_ref_active_"+ticker,"/v3/reference/tickers",{**q,"active":"true"}).get("results",[])
        inactive=[] if active else capture(client,"old_ref_inactive_"+ticker,"/v3/reference/tickers",
                                            {**q,"active":"false"}).get("results",[])
        path=f"/v2/aggs/ticker/{quote(ticker,safe='')}/range/1/day/{day}/{day}"
        per=capture(client,"old_range_"+ticker,path,{"adjusted":"false"}).get("results",[])
        return {"ticker":ticker,"file":original[ticker],"grouped":rest[ticker],"raw_daily_range":per,
                "exact_same_date_active_ref":active,"exact_same_date_inactive_ref":inactive,
                "any_active_common":any(r.get("ticker")==ticker and r.get("type")=="CS" and
                    r.get("primary_exchange") in VENUES for r in active)}
    with ThreadPoolExecutor(max_workers=5) as pool:
        exact_controls=list(pool.map(lookup,sorted(rest)))
    conditions=capture(client,"equity_trade_condition_rules","/v3/reference/conditions",
                       {"asset_class":"stocks","data_type":"trade","limit":1000})
    target=date.fromisoformat(day)
    aligned=all(datetime.fromtimestamp(x["grouped"]["t"]/1000,UTC).astimezone(NY).date()==target
                and all(datetime.fromtimestamp(r["t"]/1000,UTC).astimezone(NY).date()==target
                        for r in x["raw_daily_range"]) for x in exact_controls)
    pinned=load(RAW/"daily/2020/09/2020-09-01.csv.json")
    return {"records":exact_controls,"signed_head":{"status":status,"etag":head.get("ETag"),
            "last_modified":head.get("Last-Modified"),"retrieved_at":when},
            "pinned_original":pinned,"dates_aligned":aligned,
            "file_revision_visible":head.get("ETag")!=pinned["etag"] or head.get("Last-Modified")!=pinned["last_modified"],
            "condition_definitions":len(conditions.get("results",[])),
            "single_daily_range_with_activity":sum(any(has_activity(r) for r in x["raw_daily_range"]) for x in exact_controls),
            "active_common":sum(x["any_active_common"] for x in exact_controls)}


def inspect_sample(day,rows,daily,ref,independent):
    active={t for t,r in ref.items() if r.get("primary_exchange") in VENUES}
    file_active={t for t,r in rows.items() if has_activity(r)}
    grouped_active={t for t,r in daily.items() if has_activity(r)}
    qualified={t for t in active&(file_active|grouped_active)
               if max(trade_value(rows.get(t)),trade_value(daily.get(t)))>=1_000_000}
    valid={t for t,r in rows.items() if reasons(r)=="trade_activity"}
    misses=sorted(qualified-valid)
    comparable=supported=0
    only_group=active&grouped_active-valid
    diff_close=[t for t in sorted(active&valid&grouped_active) if abs(rows[t]["c"]-daily[t]["c"])>.01000001]
    for t in independent:
        if t in active or t in BENCH:
            supported+=1
            comparable+=t in valid
    prices={"USD_lt_100k":0,"USD_100k_to_1m":0,"USD_ge_1m":0,"no_observed_activity":0}
    for t in active:
        v=max(trade_value(rows.get(t)),trade_value(daily.get(t)))
        prices["USD_ge_1m" if v>=1_000_000 else "USD_100k_to_1m" if v>=100_000 else
               "USD_lt_100k" if v>0 else "no_observed_activity"]+=1
    return {"raw_rows":len(rows),"raw_categories":dict(Counter(reasons(r) for r in rows.values())),
            "active_primary_venue_common_reference":len(active),"active_common_dollar_turnover_strata":prices,
            "active_common_valid_activity_file":len(active&valid),"active_common_positive_file":len(active&file_active),
            "active_common_zero_file":sorted(t for t in active&rows.keys() if reasons(rows[t])=="zero_volume_and_transactions"),
            "independent_tradable_controls":supported,"independent_tradable_controls_valid":comparable,
            "liquid_common_activity_union":len(qualified),"liquid_missing_or_invalid_file":misses,
            "all_active_common_positive_rest_invalid_or_missing_file":sorted(only_group),
            "active_common_file_grouped_close_conflicts":diff_close,
            "figi_available":sum(bool(ref[t].get("share_class_figi")) for t in active),
            "ciK_available":sum(bool(key_cik(ref[t])) for t in active),
            "benchmarks_valid":BENCH<=valid}


def run(client):
    start=perf_counter()
    output=REPORT/"requalification.json"
    if output.exists():
        return load(output)
    original=load(REPORT/"acceptance.json")
    if set(SAMPLE)&set(original["source_quality_by_day"]):
        raise ValueError("The requalification sample overlaps the original intake")
    precommit=REPORT/"requalification_precommit.json"
    frozen(precommit,{"registry_sha256":sha256(REGISTRY.read_bytes()).hexdigest(),"fresh_days":SAMPLE,
                      "maximum_initial_rest_calls":220,"outcome_access":False})
    check_space(50_000_000)
    client.rest_cap=220
    with ThreadPoolExecutor(max_workers=8) as pool:
        receipts=dict(zip(SAMPLE,pool.map(lambda d:fetch_object(client,d),SAMPLE),strict=True))
        fresh_refs=dict(zip(SAMPLE,pool.map(lambda d:snapshot(client,d)[0],SAMPLE),strict=True))
        rest=dict(zip(SAMPLE,pool.map(lambda d:capture(client,"grouped_"+d,
               f"/v2/aggs/grouped/locale/us/market/stocks/{d}",{"adjusted":"false","include_otc":"false"}),SAMPLE),strict=True))
    settings=load_settings(Path("config/settings.yaml"))
    universe=cited_universe(settings)
    files={d:file_rows(d) for d in SAMPLE}
    grouped={}
    for d,packet in rest.items():
        records=packet.get("results",[])
        grouped[d]={r["T"]:r for r in records}
        if not records or len(grouped[d])!=len(records):
            raise ValueError("Grouped daily data is incomplete or has repeated symbols")
        parsed=date.fromisoformat(d)
        raw=RAW/f"daily/{d[:4]}/{d[5:7]}/{d}.csv.gz"
        ns=int(datetime.combine(parsed,datetime.min.time(),NY).timestamp())*10**9
        with gzip.open(raw,"rt",newline="") as f:
            if len(files[d])!=receipts[d]["rows"] or any(not r["ticker"] or int(r["window_start"])!=ns for r in csv.DictReader(f)):
                raise ValueError("Raw session or unique ticker validation failed")
        if any(datetime.fromtimestamp(r["t"]/1000,UTC).astimezone(NY).date()!=parsed for r in records):
            raise ValueError("Grouped daily timestamp does not match sample date")
    matches=[]; stats={}; close_conflicts=[]
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        for d in SAMPLE:
            local=alpaca_day(store,date.fromisoformat(d))[0]
            ref=fresh_refs[d]
            independent={}
            for t,r in local.items():
                s=universe.identity(r["security_id"],date.fromisoformat(d),date.fromisoformat(d))
                if r["volume"] and r["volume"]>0 and r["close"]>0 and (t in BENCH or
                    (t in ref and s and s.symbol==t and key_cik(ref[t])==r["cik"])):
                    independent[t]=r
            stats[d]=inspect_sample(d,files[d],grouped[d],ref,independent)
            for t,r in sorted(independent.items()):
                if t in files[d] and reasons(files[d][t])=="trade_activity":
                    found=files[d][t]
                    matches.append((found,r,t,d))
                    if abs(found["c"]-r["close"])>0.010000001:
                        close_conflicts.append({"session":d,"ticker":t,"file_close":found["c"],"alpaca_close":r["close"]})
    actions={}
    for ticker, ratio in (("AAPL",4),("TSLA",5)):
        found=capture(client,"split_"+ticker,"/stocks/v1/splits",
                      {"execution_date":"2020-08-31","ticker":ticker}).get("results",[])
        marks=files["2020-08-28"][ticker]["c"],files["2020-08-31"][ticker]["o"]
        actions[ticker]={"records":found,"raw_close_and_next_open":marks,"passed":any(
            row["split_to"]/row["split_from"]==ratio for row in found) and .8<marks[1]*ratio/marks[0]<1.2}
    figs=[fresh_refs["2020-08-31"].get(t,{}) for t in ("GOOG","GOOGL")]
    compared=comparison(matches)
    independent_c=compared.get("close",{})
    gates={"raw_archive_structure_valid":True,"benchmark_trade_valid":all(r["benchmarks_valid"] for r in stats.values()),
           "liquid_common_intake_per_session":all(1-len(r["liquid_missing_or_invalid_file"])/max(r["liquid_common_activity_union"],1)>=.999
                                                  for r in stats.values()),
           "positive_common_ohlcv_per_session":all(r["active_common_valid_activity_file"]/max(r["active_common_positive_file"],1)>=.999
                                                   for r in stats.values()),
           "independent_close_within_cent":bool(independent_c and independent_c["within_one_cent"]/independent_c["paired"]>=.99),
           "independent_tradable_control_presence":sum(r["independent_tradable_controls_valid"] for r in stats.values())>=
                       .99*sum(r["independent_tradable_controls"] for r in stats.values()),
           "known_splits_and_class_separation":all(r["passed"] for r in actions.values()) and
                       all(r.get("share_class_figi") for r in figs) and figs[0]["share_class_figi"]!=figs[1]["share_class_figi"]
                       and key_cik(figs[0])==key_cik(figs[1])}
    result={"acquisition_accepted":all(gates.values()),"gates":gates,"fresh_days":SAMPLE,
            "sample_rows":sum(r["raw_rows"] for r in stats.values()),"days":stats,"receipts":receipts,
            "raw_alpaca_comparison":compared,"unresolved_alpaca_close_comparisons":close_conflicts,
            "alphabet_class_references":figs,"split_controls":actions,"original_gate_preserved":True,
            "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes(),"provider_requests":dict(client.count)}
    save_json(output,result)
    return result


def diagnose(client):
    dest=REPORT/"requalification_disagreements.json"
    if dest.exists():
        return load(dest)
    start=perf_counter()
    client.rest_cap=55
    ans=explain_original(client)
    ans.update(runtime_seconds=round(perf_counter()-start,3),peak_rss_bytes=peak_rss_bytes(),
               provider_requests=dict(client.count))
    save_json(dest,ans)
    return ans


def zero_census(client):
    """Classify all original zero-activity file rows against exact dated source metadata."""
    start=perf_counter()
    output=REPORT/"original_zero_activity_census.json"
    if output.exists():
        return load(output)
    client.rest_cap=190
    requal=load(REPORT/"requalification.json")
    if not requal["acquisition_accepted"]:
        raise RuntimeError("The fresh gate must be evaluated before the full zero-activity census")
    check_space(75_000_000)
    previous=load(REPORT/"acceptance.json")
    days=[d for d,receipt in previous["source_quality_by_day"].items() if receipt["invalid_positive_ordered_ohlcv"]]
    frozen(REPORT/"original_zero_activity_census_plan.json",
           {"days":days,"kind":"exact dates, active stocks catalog","rest_cap":client.rest_cap})
    def classify(day):
        dated_members=RAW/"historical_reference"/"membership"/f"active_{day}.json.gz"
        if dated_members.exists():
            pages=json_gzip(dated_members)
        else:
            pages=capture_pages(client,"/v3/reference/tickers",
                 {"date":day,"active":"true","market":"stocks","limit":1000,"sort":"ticker"},
                 RAW/"requalification"/f"all_types_{day}.json.gz")
        refs={}
        for p in pages:
            for r in p["results"]:
                refs.setdefault(r["ticker"],[]).append(r)
        all_rows=file_rows(day)
        output=[]
        for t,r in sorted(all_rows.items()):
            if reasons(r)!="zero_volume_and_transactions":
                continue
            found=refs.get(t,[])
            kind=("exchange_test_symbol" if t in TEST_SYMBOLS else
                  "no_active_stocks_catalog_match" if not found else
                  "ambiguous_active_reference" if len(found)!=1 else
                  found[0].get("type") or "missing_type_in_active_reference")
            output.append({"date":day,"ticker":t,"classification":kind,"references":found})
        return output
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows=[r for subset in pool.map(classify,days) for r in subset]
    result={"counts":dict(Counter(r["classification"] for r in rows)),
            "eligible_common_discrepancies":[r for r in rows if r["classification"]=="CS"],
            "classified_rows":len(rows),"provider_requests":dict(client.count),
            "peak_rss_bytes":peak_rss_bytes(),"runtime_seconds":round(perf_counter()-start,3)}
    report_atomic_gzip(RAW/"requalification"/"old_zero_classifications.json.gz",rows)
    save_json(output,result)
    return result


def independent_controls(client):
    dest=REPORT/"requalification_independent_controls.json"
    if dest.exists():
        return load(dest)
    start=perf_counter()
    day="2020-09-01"
    old=load(REPORT/"requalification_disagreements.json")
    etfs=sorted(r["ticker"] for r in old["records"] if any(
        y.get("type")=="ETF" and y.get("active") for y in r["exact_same_date_active_ref"]))
    caps={"AAON":"2020-08-31","CRS":"2020-08-31","ELF":"2020-08-31","MATX":"2020-08-31"}
    frozen(REPORT/"requalification_independent_controls_plan.json",
           {"etfs":etfs,"dated_market_cap_checks":caps,"alpaca_calls":1})
    controls={t:capture(client,"market_cap_"+t,f"/v3/reference/tickers/{t}",{"date":day_}).get("results",{})
              for t,day_ in caps.items()}
    hdr=read_headers(Path(".env"))
    url=ALPACA_BARS+"?"+urlencode({"symbols":",".join(etfs),"feed":"sip","timeframe":"1Day",
                                    "adjustment":"raw","start":day,"end":day,"asof":day,"limit":100})
    try:
        with build_opener(NoRedirect()).open(Request(url,headers=hdr),timeout=18) as response:
            status=response.status
            raw=response.read(150_000)
    except HTTPError as error:
        status,raw=error.code,b"{}"
    except (URLError,OSError):
        status,raw=0,b"{}"
    packet=sanitize(json.loads(raw),tuple(hdr.values()))
    if status==200 and packet.get("next_page_token"):
        raise ValueError("Unexpected pagination in bounded Alpaca control")
    parsed=date.fromisoformat(day)
    bars={}
    from datetime import timedelta
    for ticker,rows in packet.get("bars",{}).items():
        if ticker not in etfs or len(rows)!=1:
            raise ValueError("Unexpected ticker or session in Alpaca control")
        bar=parse_bar(rows[0],parsed,parsed+timedelta(days=1))
        bars[ticker]={"volume":bar.volume,"open":bar.open,"close":bar.close,"txn":rows[0].get("n")}
    report_atomic_gzip(RAW/"requalification"/"alpaca_etf_daily_control.json.gz",
                       {"url":url,"status":status,"packet":packet,"retrieved_at":datetime.now(UTC).isoformat()})
    outcome={"alpaca_status":status,"etfs_requested":len(etfs),"alpaca_positive_volume":sum(
        r["volume"]>0 for r in bars.values()),"alpaca_bars":bars,
        "massive_controls_market_cap":{t:{"dated_query":caps[t],"market_cap":r.get("market_cap"),"name":r.get("name")}
                                       for t,r in controls.items()},
        "provider_requests":{"massive":client.count["rest"],"alpaca":1},
        "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}
    save_json(dest,outcome)
    return outcome
