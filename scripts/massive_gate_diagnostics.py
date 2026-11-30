"""Explain a failed daily archive gate within the original request budget."""
from collections import Counter
from time import perf_counter
import csv
import gzip
import math

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from massive_acceptance import frozen, json_gzip, key_cik, load, path_for, report_atomic_gzip, rows_from_pages
from massive_archive import archive_listing
from run_massive_developer import RAW, REPORT, check_space

GROUPED_DAYS = ("2020-09-01", "2022-10-27", "2025-08-27")
CUSIPS = (
    ("SXC", 1514705, "86722A103", ("2020-03-31", "2020-06-30", "2020-09-30")),
    ("SEDG", 1419612, "83417M104", ("2020-03-31", "2020-06-30", "2020-09-30")),
    ("FOX", 1754301, "35137L204", ("2020-06-30", "2020-09-30")),
)
FIELD_PAIRS = (("open","o"),("high","h"),("low","l"),("close","c"),("volume","v"),("transactions","n"))


def file_rows(day):
    with gzip.open(path_for(day),"rt",newline="") as f:
        return {r["ticker"]:{short:float(r[field]) for field,short in FIELD_PAIRS}
                for r in csv.DictReader(f)}


def reasons(r):
    if not all(math.isfinite(r[k]) for k in "ohlcvn"):
        return "nonfinite"
    if min(r["o"],r["h"],r["l"],r["c"])<=0 or r["l"]>min(r["o"],r["c"]) or r["h"]<max(r["o"],r["c"]):
        return "price_bounds"
    if r["v"]==0 and r["n"]==0:
        return "zero_volume_and_transactions"
    if min(r["v"],r["n"])<=0:
        return "other_nonpositive_activity"
    return "trade_activity"


def grouped_comparison(raw, grouped):
    zeros={ticker for ticker,r in raw.items() if reasons(r)=="zero_volume_and_transactions"}
    all_shared=set(raw)&set(grouped)
    trading=sorted(all_shared-zeros)
    exact={f:sum(raw[t][f]==grouped[t].get(f) for t in trading) for f in "ohlcvn"}
    return {"file_rows":len(raw),"grouped_rows":len(grouped),"file_zero_activity":len(zeros),
            "zero_rows_also_grouped":sorted(zeros&set(grouped)),
            "grouped_zero_rows":sum(not r.get("v",0) and not r.get("n",0) for r in grouped.values()),
            "positive_file_rows_absent_grouped":len(set(raw)-set(grouped)-zeros),
            "grouped_symbols_absent_file":len(set(grouped)-set(raw)),
            "nonzero_shared":len(trading),"exact_field_agreement":exact}


def diagnostics(client):
    destination=REPORT/"gate_diagnostics.json"
    if destination.exists():
        return load(destination)
    start=perf_counter()
    acquisition=load(REPORT/"acceptance.json")
    pre=load(REPORT/"preflight.json")
    prior=pre["externally_observed_requests"]["rest"]+acquisition["rest_requests_this_stage"]
    client.rest_cap=120-prior
    plan={"grouped_dates":GROUPED_DAYS,"quarter_controls":CUSIPS,
          "selection":"Unresolved Phase 8B momentum-and-path rows with exact advisory code. Include CUSIP continuity, action and multiple-class controls.",
          "gate_unchanged":acquisition["gate"],"mode":"integrity_and_reference_only"}
    frozen(REPORT/"gate_diagnostics_precommit.json",plan)
    check_space(12_000_000)
    def capture(name,path,params):
        dst=RAW/"diagnostics"/(name+".json.gz")
        if not dst.exists():
            status,packet,when=client.rest(path,params)
            report_atomic_gzip(dst,{"status":status,"packet":packet,"received_at":when,"params":params})
        return json_gzip(dst)["packet"]
    focus, classifications, zero_symbols, unusual, ref_details = {},Counter(),set(),[],{}
    for day in acquisition["source_quality_by_day"]:
        raw=file_rows(day)
        if day in GROUPED_DAYS:
            focus[day]=raw
        c=Counter(reasons(r) for r in raw.values())
        classifications.update(c)
        zero={t for t,r in raw.items() if reasons(r)=="zero_volume_and_transactions"}
        zero_symbols.update(zero)
        unusual.extend({"day":day,"ticker":t,"values":raw[t]} for t in sorted(zero)
                       if len({raw[t][k] for k in "ohlc"})>1)
        snap=RAW/"reference"/f"common_{day}.json.gz"
        if snap.exists():
            members=rows_from_pages(json_gzip(snap))
            symbols={r["ticker"] for r in members}
            identities={r.get("share_class_figi") for r in members if r.get("share_class_figi")}
            ref_details[day]={"active_common_symbols":len(symbols),"priced_with_activity":sum(
                t in raw and reasons(raw[t])=="trade_activity" for t in symbols),
                "file_zero_activity_common":sorted(zero&symbols),
                "members_with_cik":sum(bool(key_cik(r)) for r in members),
                "members_with_share_class_figi":sum(bool(r.get("share_class_figi")) for r in members),
                "members_with_composite_figi":sum(bool(r.get("composite_figi")) for r in members),
                "distinct_share_class_figis":sorted(identities)}
    grouped={}
    for d in GROUPED_DAYS:
        response=capture("grouped_"+d,f"/v2/aggs/grouped/locale/us/market/stocks/{d}",
                         {"adjusted":"false","include_otc":"true"})
        bars={r["T"]:r for r in response.get("results",[])}
        if not bars or len(bars)!=len(response["results"]):
            raise ValueError("Daily grouped diagnostic has missing or repeated results")
        grouped[d]=grouped_comparison(focus[d],bars)
    remap=[]
    audit=load(REPORT.parent/"phase8b"/"mapping_audit.json")
    ledger=load(REPORT.parent/"phase8b"/"mapping_ledger.json")
    for ticker,cik,code,quarters in CUSIPS:
        original=[]
        for q in quarters:
            for key,row in ledger.get(q,{}).items():
                if row["cik"]==cik and row["ticker"]==ticker and code in row.get("advisory_codes",[]):
                    result=audit[q].get(key,{})
                    if result.get("classification")=="unresolved_original_bridge" and result["momentum_and_path"]:
                        original.append({"date":q,"security_id":key})
        if not original:
            raise ValueError("The CUSIP roster drifted from actual unresolved Phase 8B rows")
        quarters_found={}
        for q in quarters:
            packet=capture(f"cusip_{ticker}_{q}","/v3/reference/tickers",
                           {"date":q,"cusip":code,"active":"true","market":"stocks"})
            rows=packet.get("results",[])
            exact=[r for r in rows if r["ticker"]==ticker and key_cik(r)==cik and r["type"]=="CS"]
            quarters_found[q]={"raw_count":len(rows),"matching_rows":exact,"exact":len(exact)==len(rows)==1}
        figs={r["matching_rows"][0].get("share_class_figi") for r in quarters_found.values() if r["exact"]}
        remap.append({"ticker":ticker,"cik":cik,"cusip":code,"frozen_unresolved_rows":original,
                      "vendor_quarters":quarters_found,"consistent_vendor_share_class":len(figs)==1 and None not in figs
                      and all(r["exact"] for r in quarters_found.values()),
                      "provenance_grade":"retrospective_vendor_corroboration_only"})
    refs_union=len({f for row in ref_details.values() for f in row.pop("distinct_share_class_figis")})
    indexed=archive_listing()
    result={"original_gate":acquisition["gate"],"classification":dict(classifications),
            "paired_zero_activity_ticker_strings":len(zero_symbols),"nonflat_zero_activity_rows":unusual,
            "reference_match":ref_details,"sample_active_distinct_share_class_figis":refs_union,
            "grouped_comparison":grouped,"cusip_controls":remap,"strict_13f_promotions":0,
            "available_listing_objects_in_confirmed_interval":len(indexed),
            "listing_compressed_bytes_in_confirmed_interval":sum(x["bytes"] for x in indexed),
            "prior_rest_attempts":prior,"rest_attempts_this_call":client.count["rest"],
            "holdout_strategy_outcome_reads":0,"peak_rss_bytes":peak_rss_bytes(),
            "runtime_seconds":round(perf_counter()-start,3)}
    save_json(destination,result)
    return result
