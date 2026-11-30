"""Paid Massive acceptance and archive production on the isolated data sidecar."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from hashlib import sha256
from itertools import batched
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qsl, quote, urlsplit
from zoneinfo import ZoneInfo
import csv
import gzip
import json
import math

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.phase6a_inputs import cited_universe
from alpha_engine.features.research_universe import action_terms, covering_action_window
from alpha_engine.features.source import MARKET_PROVIDER, RAW_BASIS, grid
from audit_massive_probe import alpaca_day, auction_controls, alias_controls, comparison, valid_ohlcv
from run_massive_developer import REPORT, RAW, REST, fetch_object, check_space

NY=ZoneInfo("America/New_York")
REGISTRY=Path("docs/MASSIVE_DEVELOPER_ACCEPTANCE.md")
LOCK=date(2023,1,1)
DAYS=("2017-12-29","2020-03-16","2020-06-05","2020-09-01","2020-10-02","2021-11-04","2022-06-08",
      "2022-06-10","2022-10-27","2025-08-27","2025-11-17","2025-11-28")
KNOWN=("AAPL","MSFT","IBM","GE","SPY","IWM","ASO","ELF","MATX","AAON","CRS","TWTR","WORK","FB","META",
       "GOOG","GOOGL","GRPN","NVDA","ATVI","WBA","NFLX","KD","T","WBD","ARIS","ARMN","CASK","MGPI","BNY","BK","DD","Q",
       "FIS","FISV","SHOP","SIRI","CVX","GILD","WOLF")
ALIASES={"ARIS":("ARMN","2026-02-19"),"CASK":("MGPI","2026-11-02"),"BNY":("BK","2026-05-21")}


def load(path):
    return json.loads(path.read_text())


def report_atomic_gzip(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    staged=path.with_suffix(".partial")
    staged.write_bytes(gzip.compress(json.dumps(obj,separators=(",",":"),default=str).encode(),mtime=0))
    staged.replace(path)


def json_gzip(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def path_for(day):
    return RAW/"daily"/day[:4]/day[5:7]/f"{day}.csv.gz"


def quality_day(day):
    source=path_for(day)
    rows,broken,misaligned={},0,0
    midpoint=int(datetime.combine(date.fromisoformat(day),datetime.min.time(),NY).timestamp())*10**9
    with gzip.open(source,"rt",newline="") as file:
        for record in csv.DictReader(file):
            bar={k:float(record[field]) for k,field in zip("ohlcv",("open","high","low","close","volume"),strict=True)}
            symbol=record["ticker"]
            if symbol in rows:
                raise ValueError(f"Duplicate symbol in daily file {day}")
            rows[symbol]=bar
            if not valid_ohlcv(bar) or int(record["transactions"])<=0:
                broken+=1
            if int(record["window_start"])!=midpoint:
                misaligned+=1
    return rows,{"rows":len(rows),"invalid_positive_ordered_ohlcv":broken,"timestamp_mismatches":misaligned}


def paginated(client,path,params):
    pages=[]; cursors=set()
    for _ in range(120):
        status,body,when=client.rest(path,params)
        if status!=200 or body.get("status") not in {"OK","DELAYED"}:
            raise ValueError("Provider reference response could not be reconciled")
        nxt=body.pop("next_url",None)
        pages.append({"retrieved_at":when,"path":path,"request_id":body.get("request_id"),"results":body.get("results",[])})
        if not nxt:
            return pages
        dest=urlsplit(nxt)
        if dest.scheme!="https" or dest.netloc!=REST or dest.path!=path:
            raise ValueError("Unexpected reference pagination destination")
        params=dict(parse_qsl(dest.query))
        params={k:v for k,v in params.items() if k.lower()!="apikey"}
        cursor=params.get("cursor")
        if not cursor or cursor in cursors:
            raise ValueError("Missing or repeated provider cursor")
        cursors.add(cursor)
    raise ValueError("Unexpected reference page count")


def capture_pages(client,path,params,dest):
    if dest.exists():
        return json_gzip(dest)
    found=paginated(client,path,params)
    report_atomic_gzip(dest,found)
    return found


def rows_from_pages(pages):
    return [r for p in pages for r in p["results"]]


def snapshot(client,day,mode="common"):
    target=RAW/"reference"/f"{mode}_{day}.json.gz"
    opts={"market":"stocks","date":day,"active":"false" if mode=="inactive" else "true","limit":1000,"sort":"ticker"}
    if mode=="common":
        opts["type"]="CS"
    pages=capture_pages(client,"/v3/reference/tickers",opts,target)
    rows=rows_from_pages(pages)
    key={r["ticker"]:r for r in rows}
    if len(key)!=len(rows):
        raise ValueError("Duplicate dated reference rows for a symbol")
    return key,len(pages)


def frozen(path,value):
    if path.exists() and load(path)!=json.loads(json.dumps(value,default=str)):
        raise ValueError("Frozen acceptance protocol or sample has changed")
    if not path.exists():
        save_json(path,value)


def acceptance_sample(group,membership):
    possible=[(v["v"]*v["c"],t) for t,v in group.items() if t in membership and t not in KNOWN and valid_ohlcv(v)]
    possible.sort()
    chosen=[]
    for index, band in enumerate(batched(possible,math.ceil(len(possible)/3))):
        batch=sorted(band,key=lambda pair:sha256(("massive-paid-cohort-v1:"+pair[1]).encode()).digest())[:20]
        chosen.extend({"ticker":ticker,"stratum":("low","middle","high")[index]} for _,ticker in batch)
    return [{"ticker":ticker,"stratum":"named_control"} for ticker in KNOWN]+chosen


def key_cik(r):
    value=str(r.get("cik",""))
    return int(value) if value.isdigit() and int(value)>0 else None


def same_issue(a,b):
    if not a or not b or a.get("ticker")!=b.get("ticker") or a.get("type")!=b.get("type"):
        return False
    if a.get("primary_exchange")!=b.get("primary_exchange"):
        return False
    ci,cj=key_cik(a),key_cik(b)
    if ci and cj and ci!=cj:
        return False
    f,g=a.get("share_class_figi"),b.get("share_class_figi")
    if f and g:
        return f==g
    return bool(ci and ci==cj and a.get("name") and a.get("name")==b.get("name")
                and a.get("composite_figi") and a.get("composite_figi")==b.get("composite_figi"))


def raw_range_frame(rows):
    return {datetime.fromtimestamp(x["t"]/1000,UTC).astimezone(NY).date():x
            for x in rows if valid_ohlcv(x)}


def short_windows(data, anchored, plans, splits, store, universe, day_refs):
    """Count path readiness only. The same 60-return and nominal liquidity inputs apply to both feeds."""
    days,_,idx=grid(date(2019,10,1),LOCK)
    day=date(2020,9,1)
    i=idx[day]
    first=days[i-61]; stop=days[i+22]
    warm=days[i-61:i+1]
    windows={h:days[i+1:i+2+h] for h in (5,10,21)}
    refs=[day_refs[k] for k in (str(first),str(day),str(stop))]
    ticker_ids=defaultdict(list)
    for r in store.query("SELECT ticker,security_id,cik FROM securities_master WHERE ticker IN (SELECT unnest(?::VARCHAR[]))",
                         [list(plans)]):
        ticker_ids[r["ticker"]].append(r)
    names=[i for matches in ticker_ids.values() for i in matches]
    ids={r["security_id"] for r in names}|{"seed-iwm"}
    arrays=defaultdict(dict)
    for r in store.query("""SELECT security_id,session,open AS o,high AS h,low AS l,close AS c,volume AS v FROM daily_prices
            WHERE security_id IN (SELECT unnest(?::VARCHAR[])) AND session BETWEEN ? AND ?
              AND currency='USD' AND provider=? AND adjustment=? AND payload_sha256 IS NOT NULL""",
            [sorted(ids),first,stop,MARKET_PROVIDER,RAW_BASIS]):
        if valid_ohlcv(r):
            arrays[r["security_id"]][r["session"]]=r
    benchmark = (arrays["seed-iwm"], data.get("IWM",{}))
    clocks=Counter(); counts={str(h):Counter() for h in windows}
    def stable_prices(rows, marks):
        from alpha_engine.features.phase9_price import model
        import numpy as np
        if not all(d in rows and d in marks for d in warm):
            return False
        dollar=np.median([rows[d]["v"]*rows[d]["c"] for d in warm[-21:-1]])
        a=np.diff(np.log([rows[d]["c"] for d in warm]))
        b=np.diff(np.log([marks[d]["c"] for d in warm]))
        fit=model(a[:-1][None,:],b[:-1][None,:],a[-1:],b[-1:])
        return bool(rows[day]["c"]>=5 and dollar>=1_000_000 and fit[-1][0])
    for t in plans:
        if t=="IWM":
            continue
        a,b,c=(r.get(t) for r in refs)
        bridge=same_issue(a,b) and same_issue(b,c)
        if bridge:
            clocks["vendor_dated_bridge"]+=1
        ms=data[t]
        shift=any(first<d<=stop for d in splits.get(t,()))
        selected=[x for x in ticker_ids[t] if key_cik(b or {}) and x["cik"]==key_cik(b or {})]
        idx_pk=selected[0]["security_id"] if len(selected)==1 else None
        alp=arrays[idx_pk]
        cover=universe.identity(idx_pk,first,day)
        vendor_support=(bridge and not shift and stable_prices(ms,benchmark[1]) and
                        not universe.official.get(key_cik(b or {}),[]))
        if vendor_support:
            clocks["massive_formation"]+=1
        old_formation=False
        if cover and stable_prices(alp,benchmark[0]):
            action=covering_action_window(universe.actions.get(cover.symbol,()),first,day)
            old_formation=not action_terms(action,universe.official.get(cover.cik,()),first,day,formation=True)[1]
        if old_formation:
            clocks["alpaca_formation"]+=1
        for h,w in windows.items():
            if vendor_support and all(d in ms and d in benchmark[1] for d in w):
                counts[str(h)]["massive_supported"]+=1
            if old_formation and cover.brackets(day,w[-1]) and all(d in alp and d in benchmark[0] for d in w):
                scope=covering_action_window(universe.actions.get(cover.symbol,()),w[0],w[-1])
                if not action_terms(scope,universe.official.get(cover.cik,()),w[0],w[-1],formation=False)[1]:
                    counts[str(h)]["alpaca_supported"]+=1
    return {"decision":str(day),"daily_scope_sample_issues":len(plans)-1,"clocks":dict(clocks),
            "structural_vendor_screen_is_conditional":True,
            "horizons":{h:{**dict(x),"net_gain":(x["massive_supported"]/x["alpaca_supported"]-1)
                           if x["alpaca_supported"] else None} for h,x in counts.items()},
            "numeric_return_labels":0}


def acceptance(client):
    destination=REPORT/"acceptance.json"
    if destination.exists():
        return acceptance_summary(load(destination))
    start=perf_counter()
    pre=load(REPORT/"preflight.json")
    if pre["rest_status"]["earliest_developer_control"]!=200:
        raise ValueError("Paid history entitlement failed")
    check_space(30_000_000)
    client.rest_cap=120-pre["externally_observed_requests"]["rest"]
    seal={"registry_sha256":sha256(REGISTRY.read_bytes()).hexdigest(),"extra_s3_days":list(DAYS),
          "reference_days":["2016-11-28","2020-06-05","2020-09-01","2020-10-02"],
          "numeric_outcomes_permitted":False}
    frozen(REPORT/"acceptance_precommit.json",seal)
    with ThreadPoolExecutor(max_workers=5) as pool:
        certificates=list(pool.map(lambda d:fetch_object(client,d),DAYS))
    pre_day=[r["day"] for r in pre["s3_control_objects"] if r["status"]==200]
    scoped=sorted(set(pre_day)|set(DAYS))
    if len(scoped)>18:
        raise ValueError("The bounded sample exceeded 18 day files")
    market,qualities={},{}
    for d in scoped:
        market[d],qualities[d]=quality_day(d)
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipt=list(pool.map(lambda d:snapshot(client,d),seal["reference_days"]))
    refs=dict(zip(seal["reference_days"],[x[0] for x in receipt],strict=True))
    pairs, alias_markets, local, memberships=[],{}, {}, {}
    settings=load_settings(Path("config/settings.yaml"))
    universe=cited_universe(settings)
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        for d in scoped:
            local[d]=alpaca_day(store,date.fromisoformat(d))[0]
            stocks=market[d]
            dated=refs.get(d,{})
            reliable={}
            for label,row in local[d].items():
                old,cut=ALIASES.get(label,(label,d))
                t=old if d<cut else label
                s=universe.identity(row["security_id"],date.fromisoformat(d),date.fromisoformat(d))
                bench=label in {"IWM","SPY"}
                ci=key_cik(dated.get(t,{}))
                verified=bool(bench or s and s.symbol==t and (not ci or row["cik"]==ci)
                              or t!=label and ci and row["cik"]==ci)
                if verified and row["volume"] and row["volume"]>0 and row["close"] and row["close"]>0:
                    reliable[t]=row
            alias_markets[d]=reliable
            pairs.extend((stocks[t],r,t,d) for t,r in sorted(reliable.items()) if t in stocks)
            memberships[d]={"wider_list":len(dated),"wider_list_priced":sum(t in stocks for t in dated),
                            "reliable_tradable_controls":len(reliable),"reliable_controls_priced":sum(t in stocks for t in reliable)}
    chosen=acceptance_sample(market["2020-09-01"],refs["2020-09-01"])
    frozen(REPORT/"acceptance_symbol_sample.json",chosen)
    wanted={x["ticker"]:x["stratum"] for x in chosen}
    summary=[{**r,"observed_sample_sessions":sum(r["ticker"] in m for m in market.values()),
              "observed_reference_snapshots":sum(r["ticker"] in m for m in refs.values())} for r in chosen]
    controls=RAW/"acceptance"
    action=rows_from_pages(capture_pages(client,"/stocks/v1/splits",{"execution_date.gte":"2020-06-05",
                            "execution_date.lte":"2020-10-02","limit":1000},controls/"window_splits.json.gz"))
    by_splits=defaultdict(set)
    for e in action:
        by_splits[e["ticker"]].add(date.fromisoformat(e["execution_date"]))
    detail_jobs={"TWTR_traded_2022":("/v2/aggs/ticker/TWTR/range/1/day/2022-10-25/2022-10-31",{"adjusted":"false"}),
                 "WORK_inactive":("/v3/reference/tickers",{"ticker":"WORK","active":"false","market":"stocks"}),
                 "SIRI_special_dividend":("/stocks/v1/dividends",{"ticker":"SIRI","limit":100}),
                 "WBA_inactive":("/v3/reference/tickers",{"ticker":"WBA","active":"false","market":"stocks"}),
                 "FB_before_rename":("/v3/reference/tickers/FB",{"date":"2022-06-08"}),
                 "META_after_rename":("/v3/reference/tickers/META",{"date":"2022-06-10"}),
                 "Groupon_old_wrong_quarter":("/v3/reference/tickers",{"cusip":"399473107","date":"2020-06-30","active":"true","market":"stocks"}),
                 "Groupon_new_wrong_quarter":("/v3/reference/tickers",{"cusip":"399473206","date":"2020-03-31","active":"true","market":"stocks"}),
                 "Groupon_old_right_quarter":("/v3/reference/tickers",{"cusip":"399473107","date":"2020-03-31","active":"true","market":"stocks"}),
                 "Groupon_new_right_quarter":("/v3/reference/tickers",{"cusip":"399473206","date":"2020-06-30","active":"true","market":"stocks"}),
                 "alphabet_c_2020":("/v3/reference/tickers",{"cusip":"02079K107","date":"2020-09-30","active":"true","market":"stocks"}),
                 "NFLX_raw":("/v2/aggs/ticker/NFLX/range/1/day/2025-11-14/2025-11-17",{"adjusted":"false"}),
                 "NFLX_split_adjusted":("/v2/aggs/ticker/NFLX/range/1/day/2025-11-14/2025-11-17",{"adjusted":"true"})}
    def simple(name,job):
        p=controls/(name+".json.gz")
        if not p.exists():
            status,body,at=client.rest(*job)
            report_atomic_gzip(p,{"status":status,"received_at":at,"packet":body})
        return json_gzip(p)
    with ThreadPoolExecutor(max_workers=5) as pool:
        controls_saved=dict(zip(detail_jobs,pool.map(lambda xy:simple(*xy),detail_jobs.items()),strict=True))
    path_roster=["IWM"]+[x["ticker"] for x in chosen if x["stratum"]!="named_control"]+[
        t for t in ("AAPL","MSFT","GOOG","GOOGL","TWTR","WORK","GRPN","IBM") if t in wanted]
    path_roster=path_roster[:max(1,client.rest_cap-client.count["rest"])]
    frozen(REPORT/"acceptance_path_roster.json",path_roster)
    def track(t):
        r=simple("path_"+t,(f"/v2/aggs/ticker/{quote(t,safe='')}/range/1/day/2020-06-05/2020-10-02",
                          {"adjusted":"false","limit":500}))
        return t,raw_range_frame(r["packet"].get("results",[]))
    with ThreadPoolExecutor(max_workers=6) as pool:
        read=dict(pool.map(track,path_roster))
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        path_counts=short_windows(read,alias_markets,path_roster,by_splits,store,universe,refs)
    bench=Counter()
    for d in scoped:
        for t in ("IWM","SPY"):
            bench[t]+=t in market[d] and valid_ohlcv(market[d][t])
    tradable=sum(x["reliable_tradable_controls"] for x in memberships.values())
    priced=sum(x["reliable_controls_priced"] for x in memberships.values())
    checks=comparison(pairs)
    total=sum(x["rows"] for x in qualities.values())
    good=total-sum(x["invalid_positive_ordered_ohlcv"] for x in qualities.values())
    decisions={
       "raw_positive_quality":good/max(total,1)>=.999,
       "ny_daily_sessions":not any(x["timestamp_mismatches"] for x in qualities.values()),
       "unambiguous_close_agreement":bool(checks.get("close") and checks["close"]["within_one_cent"]/checks["close"]["paired"]>=.99),
       "independent_tradable_control_coverage":bool(tradable and priced/tradable>=.99),
       "benchmark_coverage":all(bench[t]==len(scoped) for t in ("IWM","SPY")),
       "settlement_excluded_from_raw_bar_contract":True}
    established=[p for p in path_counts["horizons"].values() if p["net_gain"] is not None and p["net_gain"]>=.10]
    info={"acquisition_accepted":all(decisions.values()),"gate":decisions,"sample_size":len(chosen),
          "retained_s3_days":len(scoped),"source_quality_by_day":qualities,"s3_receipts":certificates,
          "data_rows":total,"valid_rows":good,"benchmarks":dict(bench),
          "raw_close_comparison":checks,"reference_join":memberships,
          "ref_page_counts":dict(zip(refs,[n for _,n in receipt],strict=True)),
          "representative_validation":summary,"corporate_controls":controls_saved,
          "path_trial":path_counts,"two_horizons_10_percent_gain_in_sample":len(established)>=2,
          "auction_controls":auction_controls(market,local,load(settings.data_dir/"reports/phase1d_alpaca_sessions.json")),
          "dated_alias_controls":alias_controls(market,local),"numeric_strategy_outcomes_read":0,
          "rest_requests_this_stage":client.count["rest"],"s3_requests_this_stage":client.count["s3"],
          "resource_bytes":client.bytes,"runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}
    save_json(destination,info)
    return acceptance_summary(info)


def acceptance_summary(info):
    return {k:v for k,v in info.items() if k not in {"representative_validation","corporate_controls","s3_receipts","dated_alias_controls","auction_controls"}}
