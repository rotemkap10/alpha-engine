"""Capture dated membership, original action records and scoped 13F identity evidence."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from hashlib import sha256
from itertools import batched
from time import perf_counter
from urllib.parse import quote

import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from massive_acceptance import capture_pages, frozen, json_gzip, key_cik, load, report_atomic_gzip, rows_from_pages
from massive_archive import archive_listing, connect, file_hash, literal, sql_paths
from run_massive_developer import PROCESSED, RAW, REPORT, check_space

REFERENCE=RAW/"historical_reference"
NORMAL=PROCESSED/"reference"
TICKERS="/v3/reference/tickers"
CASES={"facebook":"BBG001SQCQC5","slack":"WORK","twitter":"TWTR","groupon":"GRPN","arism":"ARMN",
       "netflix":"NFLX","wyndryl":"IBM","dupont":"DD","walgreens":"WBA","hertz":"HTZ",
       "atvi":"ATVI","warner":"WBD","sirius":"SIRI","block":"XYZ"}
START=date(2016,11,28)
END=date(2026,11,25)


def ref_roster():
    months={}
    years={}
    for item in archive_listing():
        d=item["day"]
        months.setdefault(d[:7],d)
        years[d[:4]]=d
    extra={"2020-09-01","2020-12-01","2022-10-26",END.isoformat()}
    active=sorted(set(months.values())|extra)
    inactive=sorted(set(years.values()))
    return active,inactive


def range_batches():
    starts=[START]+[date(y,m,1) for y in range(START.year,END.year+1) for m in (1,4,7,10)
                    if START<date(y,m,1)<=END]+[END+timedelta(days=1)]
    return [(a.isoformat(),b.isoformat()) for a,b in zip(starts,starts[1:])]


def cusip_roster():
    ledger=load(REPORT.parent/"phase8b"/"mapping_ledger.json")
    audit=load(REPORT.parent/"phase8b"/"mapping_audit.json")
    planned=[]
    for quarter,prior in (("2020-06-30","2020-03-31"),("2020-09-30","2020-06-30")):
        use=[]
        for sid,item in ledger[quarter].items():
            codes=set(item.get("advisory_codes") or [])
            from_action=item.get("action_cusip")
            if len(codes)!=1 or (from_action and from_action not in codes) or not item.get("cik"):
                continue
            baseline=audit[quarter].get(sid,{})
            if baseline.get("classification")=="one_original_identifier":
                continue
            audited=baseline.get("classification")=="unresolved_original_bridge" and baseline.get("momentum_and_path",False)
            if not (audited or item.get("momentum") and item.get("path_60")):
                continue
            use.append({"quarter":quarter,"prior":prior,"security_id":sid,"ticker":item["ticker"],
                        "cik":item["cik"],"cusip":next(iter(codes)),"previously_audited_compatible":bool(audited)})
        use.sort(key=lambda x:(not x["previously_audited_compatible"],sha256(x["security_id"].encode()).digest()))
        planned.extend(use[:60])
    return planned


def single(client,dst,path,params,*,allowed=frozenset()):
    if not dst.exists():
        status,payload,at=client.rest(path,params,allowed=allowed)
        report_atomic_gzip(dst,{"status":status,"path":path,"params":params,"retrieved_at":at,"response":payload})
    return json_gzip(dst)


def fetch_member(client,style,d):
    path=REFERENCE/"membership"/f"{style}_{d}.json.gz"
    pages=capture_pages(client,TICKERS,{"date":d,"active":str(style=="active").lower(),
                     "market":"stocks","sort":"ticker","limit":1000},path)
    return {"kind":style,"date":d,"file":str(path),"pages":len(pages),"rows":sum(len(p["results"]) for p in pages)}


def fetch_action(client,kind,a,b):
    path=REFERENCE/"actions"/f"{kind}_{a}.json.gz"
    key="execution_date" if kind=="splits" else "ex_dividend_date"
    pages=capture_pages(client,f"/stocks/v1/{kind}",{f"{key}.gte":a,f"{key}.lt":b,"limit":5000},path)
    for line in rows_from_pages(pages):
        if not a<=line[key]<b:
            raise ValueError("Corporate action response does not follow its dated bounds")
    return {"kind":kind,"start":a,"stop_exclusive":b,"file":str(path),"pages":len(pages),
            "rows":sum(len(p["results"]) for p in pages)}


def check_cusip(client,q,cusip):
    path=REFERENCE/"cusips"/f"{q}_{cusip}.json.gz"
    return single(client,path,TICKERS,{"date":q,"cusip":cusip,"active":"true","market":"stocks","limit":10})


def atomic_parquet(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    tmp=path.with_suffix(".partial")
    pq.write_table(pa.Table.from_pylist(rows),tmp,compression="zstd",row_group_size=32768)
    tmp.replace(path)


def normalize_membership(receipts):
    by_year=defaultdict(list)
    counts=Counter()
    classes=set()
    exited=set()
    venue_counts=Counter()
    for r in receipts:
        by_year[r["date"][:4]].append(r)
    manifest=[]
    for year,group in sorted(by_year.items()):
        exports=[]
        for r in group:
            path=REFERENCE/"membership"/r["file"].split("/")[-1]
            pages=json_gzip(path)
            digest=file_hash(path)
            for page in pages:
                for row in page["results"]:
                    active=r["kind"]=="active"
                    common=row.get("type")=="CS"
                    figi=row.get("share_class_figi")
                    counts["active_rows" if active else "inactive_rows"]+=1
                    if common and active and figi:
                        classes.add(figi)
                    if common and not active and figi and str(row.get("delisted_utc",""))[:10]>=START.isoformat():
                        exited.add(figi)
                    if common and active:
                        venue_counts[str(row.get("primary_exchange"))]+=1
                    exports.append({"ref_session":date.fromisoformat(r["date"]),"ticker":row["ticker"],"active_snapshot":active,
                                    "name":row.get("name"),"security_type":row.get("type"),"venue":row.get("primary_exchange"),
                                    "cik":key_cik(row),"share_class_figi":figi,"composite_figi":row.get("composite_figi"),
                                    "listing_date_raw":row.get("list_date"),"delisted_at_raw":row.get("delisted_utc"),
                                    "vendor_row_updated_at":row.get("last_updated_utc"),"retrieved_at":page["retrieved_at"],
                                    "request_id":page["request_id"],"source_blob_sha256":digest})
        out=NORMAL/f"membership_{year}.parquet"
        ordered=sorted(exports,key=lambda x:(x["ticker"],x["ref_session"],x["active_snapshot"]))
        atomic_parquet(out,ordered)
        manifest.append({"year":year,"rows":len(ordered),"sha256":file_hash(out),"file":str(out),"bytes":out.stat().st_size})
    return {"rows":dict(counts),"active_common_share_classes":len(classes),"inactive_common_share_classes_delisted_in_window":len(exited),
            "active_common_classes_also_inactive":len(classes&exited),"active_common_venues":dict(venue_counts),"parquet":manifest}


def normalize_actions(receipts):
    counts=Counter()
    output=[]
    for kind in ("splits","dividends"):
        actions={}
        input_rows=0
        for item in receipts:
            if item["kind"]!=kind:
                continue
            path=REFERENCE/"actions"/item["file"].split("/")[-1]
            digest=file_hash(path)
            for page in json_gzip(path):
                for term in page["results"]:
                    input_rows+=1
                    is_split=kind=="splits"
                    d=date.fromisoformat(term["execution_date" if is_split else "ex_dividend_date"])
                    detail=term.get("split_type") or term.get("distribution_type")
                    old,new=term.get("split_from"),term.get("split_to")
                    if is_split:
                        detail=detail or ("forward_split" if new>old else "reverse_split")
                    counts[str(detail or kind)]+=1
                    record={"provider_id":term["id"],"ticker":term["ticker"],"effective_session":d,"action_kind":kind,
                            "detail":detail,"split_from":float(old) if old is not None else None,
                            "split_to":float(new) if new is not None else None,
                            "cash_amount":term.get("cash_amount"),"currency":term.get("currency"),
                            "declaration_date_raw":term.get("declaration_date"),
                            "payment_date_raw":term.get("pay_date"),"record_date_raw":term.get("record_date"),
                            "vendor_factor":term.get("historical_adjustment_factor"),"retrieved_at":page["retrieved_at"],
                            "source_blob_sha256":digest}
                    if term["id"] in actions:
                        raise ValueError("Repeated corporate-action ID")
                    actions[term["id"]]=record
        path=NORMAL/(kind+".parquet")
        atomic_parquet(path,sorted(actions.values(),key=lambda x:(x["ticker"],x["effective_session"])))
        output.append({"kind":kind,"rows":input_rows,"file":str(path),"sha256":file_hash(path),"bytes":path.stat().st_size})
    return {"details":dict(counts),"parquet":output}


def audit_cusips(roster,packets):
    cohorts=defaultdict(Counter)
    rows=[]
    for item in roster:
        info=dict(item)
        exact=[]
        for q in (item["prior"],item["quarter"]):
            results=packets[q,item["cusip"]]["response"].get("results",[])
            line=results[0] if len(results)==1 else {}
            matches=(line.get("ticker")==item["ticker"] and key_cik(line)==item["cik"] and line.get("type")=="CS")
            exact.append(line.get("share_class_figi") if matches else None)
        corroborated=bool(exact[0] and exact[0]==exact[1])
        info.update(vendor_corroborated=corroborated,matched_share_class_figis=exact,new_strict_admission=False)
        group=cohorts[item["quarter"]]
        group["queried"]+=1
        group["vendor_corroborated"]+=corroborated
        group["already_compatible_audited_rows"]+=item["previously_audited_compatible"] and corroborated
        rows.append(info)
    save_json(REPORT/"historical_cusip_audit.json",{"rows":rows,"report_quarters":dict(cohorts),
              "strict_admissions":0,"strict_paths_before_and_after":[[59,76],[59,76]],"stats_outcomes_read":0})
    return dict(cohorts)


def observed_ticker_transitions():
    """Record bounded ticker changes, keeping the actual effective session unknown."""
    dest=REPORT/"historical_ticker_transitions.json"
    if dest.exists():
        return load(dest)
    captures=sorted(NORMAL.glob("membership_????.parquet"))
    if not captures or not (REPORT/"historical_reference.json").exists():
        raise RuntimeError("Completed reference capture is required for alias bounds")
    out=NORMAL/"observed_ticker_transitions.parquet"
    with connect() as con:
        con.execute(f"""CREATE TEMP VIEW symbols AS
          WITH active AS (
              SELECT * FROM read_parquet({sql_paths(captures)},union_by_name=true) WHERE active_snapshot),
          days AS (
              SELECT ref_session,row_number() OVER(ORDER BY ref_session) AS ix
              FROM (SELECT DISTINCT ref_session FROM active)),
          stable AS (
              SELECT ref_session,ticker,cik,venue,share_class_figi,source_blob_sha256,ix
              FROM active JOIN days USING(ref_session) WHERE security_type='CS' AND share_class_figi IS NOT NULL
                  AND venue IS NOT NULL AND cik IS NOT NULL
              QUALIFY count(*) OVER(PARTITION BY ref_session,share_class_figi)=1),
          pairs AS (
              SELECT *,lag(ix) OVER issue AS old_ix,lag(ticker) OVER issue AS prior_ticker,
                  lag(ref_session) OVER issue AS last_prior_snapshot,
                  lag(source_blob_sha256) OVER issue AS prior_reference_sha256
              FROM stable WINDOW issue AS (PARTITION BY share_class_figi,cik,venue ORDER BY ref_session))
          SELECT share_class_figi,cik,venue,prior_ticker,ticker AS observed_ticker,
                 last_prior_snapshot,ref_session AS first_new_snapshot,
                 prior_reference_sha256,source_blob_sha256 AS new_reference_sha256
          FROM pairs WHERE prior_ticker<>ticker AND old_ix+1=ix""")
        total,classes,early=con.execute("""SELECT count(*),count(DISTINCT share_class_figi),
                           count_if(first_new_snapshot<DATE '2023-01-01') FROM symbols""").fetchone()
        control=con.execute("""SELECT prior_ticker,observed_ticker,last_prior_snapshot,first_new_snapshot
                               FROM symbols WHERE cik=1326801 AND prior_ticker='FB'""").fetchall()
        tmp=out.with_suffix(".partial")
        con.execute(f"COPY (SELECT * FROM symbols ORDER BY first_new_snapshot,share_class_figi) TO {literal(tmp)} "
                    "(FORMAT parquet,COMPRESSION zstd)")
        tmp.replace(out)
    result={"observed_ticker_transition_pairs":total,"distinct_common_share_classes":classes,
            "pre_2023_observed_transitions":early,"facebook_control":control,"file":str(out),
            "sha256":file_hash(out),"effective_date_inferred":False,"used_for_historical_research_selection":False}
    save_json(dest,result)
    return result


def run(client):
    start=perf_counter()
    output=REPORT/"historical_reference.json"
    if output.exists():
        return load(output)
    if not load(REPORT/"requalification.json")["acquisition_accepted"]:
        raise RuntimeError("Requalification required before bulk reference capture")
    before,free=check_space(3_000_000_000)
    client.rest_interval=.135
    client.rest_cap=2600
    act,inact=ref_roster()
    cases=cusip_roster()
    pairs=sorted({(q,row["cusip"]) for row in cases for q in (row["prior"],row["quarter"])})
    frozen(REPORT/"historical_reference_precommit.json",{"monthly_active":act,"annual_inactive":inact,
          "action_windows":range_batches(),"cusip_candidates":cases,"event_ids":CASES,
          "rest_budget":client.rest_cap,"strategy_outcomes_read":0})
    membership=[]; action=[]; data={}
    with ThreadPoolExecutor(max_workers=9) as pool:
        for part in batched(pairs,36):
            data.update(zip(part,pool.map(lambda x:check_cusip(client,*x),part),strict=True))
        cusips=audit_cusips(cases,data)
        event_jobs=list(CASES.items())
        def gather_event(case):
            name,ref=case
            saved=single(client,REFERENCE/"events"/(name+".json.gz"),
                         f"/vX/reference/tickers/{quote(ref,safe='')}/events",{},allowed={404})
            return {"name":name,"status":saved["status"],"events":len(saved["response"].get("results",{}).get("events",[]))}
        events=list(pool.map(gather_event,event_jobs))
        action_tasks=[(name,*bounds) for name in ("splits","dividends") for bounds in range_batches()]
        for part in batched(action_tasks,14):
            action.extend(pool.map(lambda args:fetch_action(client,*args),part))
        action_summary=normalize_actions(action)
        save_json(REPORT/"historical_actions.json",{"requests":action,"summary":action_summary,"ticker_events":events})
        queue=[("active",d) for d in act]+[("inactive",d) for d in inact]
        for part in batched(queue,9):
            check_space(420_000_000)
            membership.extend(pool.map(lambda args:fetch_member(client,*args),part))
            save_json(REPORT/"historical_reference_progress.json",{"completed":len(membership),"planned":len(queue),
                       "last":membership[-1]["date"],"rest_calls":client.count["rest"],
                       "elapsed":round(perf_counter()-start,3)})
    ref=normalize_membership(membership)
    after,new_free=check_space()
    result={"active_snapshots":len(act),"inactive_snapshots":len(inact),"membership":ref,"membership_manifest":membership,
            "action_summary":action_summary,"ticker_event_endpoints":events,"cusip_audit":cusips,"new_strict_13f_paths":0,
            "provider_requests":dict(client.count),"provider_response_bytes":dict(client.bytes),"phase_bytes_start_end":[before,after],
            "free_start_end":[free,new_free],"runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}
    save_json(output,result)
    return result
