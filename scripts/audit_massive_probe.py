"""Compare the Massive diagnostic with archived vendor marks and SEC identity evidence."""
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo
import gzip
import json
import math
import shutil

import numpy as np

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.source import MARKET_PROVIDER, RAW_BASIS, grid
from probe_massive import ROOT

FIELDS = dict(o="open",h="high",l="low",c="close",v="volume")
NY = ZoneInfo("America/New_York")
SEC_CASES = {"AAPL":320193,"GOOG":1652044,"GOOGL":1652044,"FB":1326801,"META":1326801,
             "WBA":1618921,"NFLX":1065280,"SQ":1512673,"XYZ":1512673,"DD":1666700,
             "Q":2058873,"TWTR":1418091,"GRPN":1490281}
CONFIRMED_RENAMES = {"ARIS":("ARMN",1964504,"2026-02-19"),
                     "CASK":("MGPI",835011,"2026-11-02"),
                     "BNY":("BK",1390777,"2026-05-21")}


def read_json(path):
    return json.loads(path.read_bytes())


def results():
    receipts = [json.loads(line) for line in (ROOT/"requests.jsonl").read_text().splitlines()]
    data = {}
    for r in receipts:
        if "file" not in r:
            continue
        with gzip.open(ROOT/r["file"],"rb") as f:
            payload = f.read()
        if sha256(payload).hexdigest() != r["sha256"]:
            raise ValueError("Retained Massive receipt changed")
        data[r["id"]] = json.loads(payload)
    return receipts,data


def group_table(packet):
    rows = packet["results"]
    result = {r["T"]:r for r in rows}
    if len(result)!=len(rows):
        raise ValueError("Duplicate symbol in one Massive grouped day")
    return result


def alpaca_day(store, day):
    # The matched comparison is a symbol/date provider diagnostic, not a security admission.
    rows = store.query("""
          SELECT s.ticker, s.security_id, s.cik, p.open,p.high,p.low,p.close,p.volume
          FROM daily_prices p JOIN securities_master s USING (security_id)
          WHERE session=? AND provider=? AND adjustment=? AND currency='USD' AND p.payload_sha256 IS NOT NULL
        """,[day,MARKET_PROVIDER,RAW_BASIS])
    counts = Counter(r["ticker"] for r in rows)
    return {r["ticker"]:r for r in rows if counts[r["ticker"]]==1},sum(n>1 for n in counts.values())


def finite(n):
    return isinstance(n,(int,float)) and math.isfinite(n)


def valid_ohlcv(row):
    return (all(finite(row.get(f)) and row[f]>0 for f in FIELDS)
            and row["l"]<=min(row["o"],row["c"])<=max(row["o"],row["c"])<=row["h"])


def comparison(rows):
    output = {}
    for k,name in FIELDS.items():
        pairs = [(m[k],a[name],ticker,day) for m,a,ticker,day in rows
                 if finite(m.get(k)) and finite(a.get(name)) and a[name]>0]
        if not pairs:
            continue
        diffs = np.array([m-a for m,a,_,_ in pairs],dtype=float)
        relative = np.array([(m-a)/a for m,a,_,_ in pairs])
        unit = 100 if k=="v" else 10000
        output[name] = {
            "paired":len(pairs),"equal":int((abs(diffs)<1e-7).sum()),"within_one_cent":int((abs(diffs)<=0.010000001).sum()) if k!="v" else None,
            "within_10bp":int((abs(relative)<=.001).sum()) if k!="v" else None,
            "median_signed_relative":float(np.median(relative)*unit),
            "median_absolute_relative":float(np.median(abs(relative))*unit),
            "p95_absolute_relative":float(np.quantile(abs(relative),.95)*unit),
            "p99_absolute_relative":float(np.quantile(abs(relative),.99)*unit),
            "relative_unit":"percent" if k=="v" else "basis_points",
            "largest_discrepancies":[{"ticker":pairs[i][2],"day":pairs[i][3],"difference":float(relative[i]*unit)}
                                     for i in np.argsort(-abs(relative),kind="stable")[:3]],
        }
    return output


def auction_controls(groups,alpaca,archive):
    ledgers = []
    for row in archive["sessions"]:
        day = row["date"]
        ticker = row["symbol"]
        m = groups.get(day,{}).get(ticker)
        a = alpaca.get(day,{}).get(ticker)
        if not m or not a:
            continue
        item = {"day":day,"ticker":ticker}
        for code,key in (("o","open"),("c","close")):
            control = {r["p"] for r in row[key+"_auction"]["primary_exchange_records"]}
            if len(control)!=1:
                continue
            px = next(iter(control))
            regular = a[key]-row["daily_research_bar_vs_regular_minutes"]["daily_minus_regular"][code]
            item[key] = {"massive_auction_difference_dollars":round(m[code]-px,8),
                         "alpaca_auction_difference_dollars":round(a[key]-px,8),
                         "massive_regular_minutes_difference_dollars":round(m[code]-regular,8)}
        base_v = a["volume"]-row["daily_research_bar_vs_regular_minutes"]["daily_minus_regular"]["v"]
        if base_v>0 and finite(m.get("v")):
            item["massive_volume_vs_alpaca_regular_pct"] = 100*(m["v"]/base_v-1)
        ledgers.append(item)
    return ledgers


def alias_controls(groups,alpaca):
    checked = []
    for new,(previous,cik,cutover) in CONFIRMED_RENAMES.items():
        for day,group in sorted(groups.items()):
            current = alpaca[day].get(new)
            if day>=cutover or not current or current["cik"]!=cik or previous not in group:
                continue
            has_reused_symbol = new in group
            checked.append({"day":day,"current_label":new,"dated_label":previous,"cik":cik,
                            "both_symbols_present_in_massive":has_reused_symbol,
                            "same_price_ohlc_as_massive_dated_label":all(abs(current[v]-group[previous][k])<1e-7
                                   for k,v in FIELDS.items() if k!="v"),
                            "misjoined_current_label_close_relative":(
                                group[new]["c"]/current["close"]-1 if has_reused_symbol else None)})
    return checked


def open_close_controls(data,groups):
    output = []
    for label,packet in data.items():
        if not label.startswith("open_close_"):
            continue
        ticker,day = label.removeprefix("open_close_").split("_",1)
        m = groups.get(day,{}).get(ticker)
        if not m:
            continue
        output.append({"ticker":ticker,"day":day,"open_diff_vs_grouped":packet["open"]-m["o"],
                       "close_diff_vs_grouped":packet["close"]-m["c"],
                       "volume_diff_vs_grouped":packet["volume"]-m["v"],
                       "has_separate_pre_market":any(k in packet for k in ("preMarket","premarket")),
                       "has_separate_after_hours":any(k in packet for k in ("afterHours","afterhours"))})
    return output


def point_in_time(data):
    """Reference measurements are deliberately separate from the numeric QA packet summaries."""
    output = {}
    for label,packet in data.items():
        if label.startswith(("group_","open_close_")) or any(k in packet for k in ("adjusted","queryCount","resultsCount")):
            continue
        raw = packet.get("results",[])
        if isinstance(raw,dict):
            if "events" in raw:
                output[label] = {"name":raw.get("name"),"event_types":sorted({x.get("type","") for x in raw["events"]}),
                                 "events":raw["events"]}
                continue
            raw = [raw]
        if label in {"NFLX_split","GRPN_historical_split","AAPL_dividend_recent","IBM_historical_cash_dividends",
                     "DD_post_spinoff_cash_dividends"}:
            output[label] = {"rows":len(raw),"events":raw}
            continue
        def present(key):
            return sum(bool(r.get(key)) for r in raw)
        fields = ("ticker","name","active","type","cik","primary_exchange","market","delisted_utc",
                  "list_date","composite_figi","share_class_figi","last_updated_utc")
        data_rows = [{k:r[k] for k in fields if k in r} for r in raw] if len(raw)<100 else []
        matches = {r.get("ticker"):int(r["cik"])==SEC_CASES[r["ticker"]] for r in raw
                   if r.get("ticker") in SEC_CASES and str(r.get("cik","")).isdecimal()}
        output[label] = {"rows":len(raw),"with_cik":present("cik"),"with_share_class_figi":present("share_class_figi"),
                         "with_composite_figi":present("composite_figi"),"with_delisted_utc":present("delisted_utc"),
                         "with_returned_cusip":sum(any(k.startswith("cusip") for k in r) for r in raw),
                         "sec_cik_matches":matches,"identified_rows":data_rows}
    return output


def split_summary(data,alpaca):
    unadjusted = data.get("NFLX_split_raw",{}).get("results",[])
    adjusted = data.get("NFLX_split_adjusted",{}).get("results",[])
    if not unadjusted or not adjusted:
        return []
    def session(bar):
        return datetime.fromtimestamp(bar["t"]/1000, UTC).astimezone(NY).date().isoformat()
    comparison = []
    for left,right in zip(unadjusted,adjusted,strict=True):
        d = session(left)
        if session(right)!=d:
            raise ValueError("Split sample date mismatch")
        a = alpaca.get(d,{}).get("NFLX")
        comparison.append({"date":d,"adjusted_to_raw_close":right["c"]/left["c"],
                           "adjusted_to_raw_volume":right["v"]/left["v"],
                           "massive_raw_to_alpaca_raw_close":left["c"]/a["close"] if a and a["close"]>0 else None})
    return comparison


def storage_experiment(groups):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tempfile import TemporaryDirectory
    import duckdb
    # Measure a lean append-only market sidecar with simulated issue keys and daily object provenance.
    table = pa.Table.from_pylist([
        {"issue_key":symbol,"session":date.fromisoformat(day),**{v:row[k] for k,v in FIELDS.items()},
         "object_sha256":sha256(day.encode()).hexdigest()}
        for day,group in sorted(groups.items()) for symbol,row in group.items() if valid_ohlcv(row)
    ]).sort_by([("issue_key","ascending"),("session","ascending")])
    if not table.num_rows:
        return {}
    with TemporaryDirectory(prefix="alpha-massive-sizing-") as folder:
        tmp = Path(folder)
        path = tmp/"market.parquet"
        pq.write_table(table,path,compression="zstd",compression_level=3)
        db_path = tmp/"sandbox_sample.duckdb"
        with duckdb.connect(str(db_path), config={"threads":1,"memory_limit":"512MB"}) as db:
            db.register("market_input",table)
            db.execute("CREATE TABLE market AS SELECT * FROM market_input")
            db.execute("CREATE UNIQUE INDEX issue_session ON market(issue_key,session)")
            db.execute("CHECKPOINT")
        return {"sample_rows":table.num_rows,"zstd_bytes":path.stat().st_size,"duckdb_indexed_bytes":db_path.stat().st_size,
                "bytes_per_row_zstd":path.stat().st_size/table.num_rows,
                "bytes_per_row_duckdb_with_index":db_path.stat().st_size/table.num_rows}


def main():
    start = perf_counter()
    receipts,data = results()
    config = load_settings(Path("config/settings.yaml"))
    group_raw = {k[6:16]:group_table(v) for k,v in data.items() if k.startswith("group_") and k.endswith("_raw")}
    stats = {}
    pairs = []
    alpaca = {}
    extras = {"2025-11-"+str(x) for x in range(12,21)}
    with Store(config.data_dir,config.batch_size,resources=config.storage,read_only=True) as store:
        for d in sorted(set(group_raw)|extras):
            alpaca[d],ambiguous = alpaca_day(store,date.fromisoformat(d))
            if d not in group_raw:
                continue
            group = group_raw[d]
            marks = alpaca[d]
            selected = [(group[t],marks[t],t,d) for t in sorted(group.keys() & marks.keys())]
            pairs.extend(selected)
            packet = next(v for k,v in data.items() if k == f"group_{d}_raw")
            stamps = Counter(datetime.fromtimestamp(r["t"]/1000,UTC).astimezone(NY).date().isoformat()
                             for r in group.values() if finite(r.get("t")))
            stats[d] = {"Massive_rows":len(group),"Massive_positive_ordered_ohlcv":sum(valid_ohlcv(r) for r in group.values()),
                        "Massive_result_count_matches":packet.get("resultsCount")==len(group),
                        "Massive_timezone_aligned_rows":stamps[d],"Alpaca_unambiguous_symbols":len(marks),
                        "matched_symbols":len(selected),"ambiguous_Alpaca_symbol_keys":ambiguous,
                        "comparisons":comparison(selected)}
    all_types = [set(g) for g in group_raw.values()]
    sample_union = len(set.union(*all_types)) if all_types else 0
    archive = read_json(config.data_dir/"reports/phase1d_alpaca_sessions.json")
    output = {"requests":len(receipts),"daily_cross_sections":stats,"pooled_comparison":comparison(pairs),
              "all_types_symbol_union":sample_union,
              "all_types_symbol_intersection":len(set.intersection(*all_types)) if all_types else 0,
              "auction_controls":auction_controls(group_raw,alpaca,archive),
              "dated_alias_controls":alias_controls(group_raw,alpaca),
              "open_close_controls":open_close_controls(data,group_raw),
              "point_in_time_identity":point_in_time(data),"split_price_and_volume_factors":split_summary(data,alpaca),
              "read_only_vendor_data_quality":True,"research_labels_projected":0}
    recent="2025-11-28"
    if recent in group_raw and "group_2025-11-28_otc" in data:
        g = group_table(data["group_2025-11-28_otc"])
        output["otc_additions"]={"full_coverage":len(g),"additional_symbols":len(set(g)-set(group_raw[recent])),
                                 "marked_otc":sum(r.get("otc",False) for r in g.values())}
    if recent in group_raw and "group_2025-11-28_adjusted" in data:
        g = group_table(data["group_2025-11-28_adjusted"])
        output["grouped_adjusted"]={"matched_symbols":len(g.keys() & group_raw[recent].keys()),
                                   "different_close_count":sum(abs(g[s]["c"]-group_raw[recent][s]["c"])>1e-6
                                               for s in g.keys() & group_raw[recent].keys())}
    if "WBA_last_mark" in data:
        rows = data["WBA_last_mark"].get("results",[])
        terminal = rows[-1] if rows else None
        output["WBA_tradable_endpoint"] = {"bars":len(rows),"last_date":datetime.fromtimestamp(terminal["t"]/1000,UTC)
                                          .astimezone(NY).date().isoformat() if terminal else None,
                                          "discloses_settlement_field_separate_from_print":
                                               any(k in (terminal or {}) for k in ("delisting_return","consideration","settlement_amount"))}
    output["ten_year_trading_sessions"] = len(grid(date(2016,11,27),date(2026,11,27))[0])
    output["scratch_storage_measurement"] = storage_experiment(group_raw)
    output["independent_receipts_verified"] = len(data)
    output["wall_seconds"] = round(perf_counter()-start,3)
    output["peak_rss_bytes"] = peak_rss_bytes()
    output["available_disk_bytes"] = shutil.disk_usage(config.data_dir).free
    save_json(ROOT/"comparison.json",output)
    print(json.dumps({"requests":output["requests"],"verified_payloads":len(data),"overlap_rows":len(pairs),
                      "wall_seconds":output["wall_seconds"],"peak_rss_bytes":output["peak_rss_bytes"]}))


if __name__=="__main__":
    main()
