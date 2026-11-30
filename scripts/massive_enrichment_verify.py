"""Reconcile enriched artifacts and count predictor inputs without labels."""
from collections import Counter
from datetime import date, timedelta
from hashlib import sha256
from os import getuid
from pathlib import Path
from subprocess import check_output
from time import perf_counter
import gzip
import re
import shutil

import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from massive_archive import connect, daily_paths, file_hash, literal, sql_paths
from massive_enrichment import DATA, LOCK, RAW, REPORT, budget, load, size
from massive_reference import NORMAL
from run_massive_developer import Client
from verify_massive_requalification import verify_daily, verify_frozen

ETFS={
    "benchmarks":("SPY","IWM","QQQ","DIA","MDY","IJH","VTI"),
    "sectors":("XLB","XLC","XLE","XLF","XLI","XLK","XLP","XLRE","XLU","XLV","XLY"),
    "growth_value":("IWF","IWD","VUG","VTV"),
    "rates_inflation":("SHY","IEF","TLT","TIP","AGG"),
    "credit":("HYG","LQD","JNK"),
    "commodities":("GLD","SLV","DBC","USO","UNG"),
    "volatility":("VIXY","VXX","SVXY","UVXY"),
    "dollar":("UUP",),
}


def references(con):
    files=sql_paths(sorted(NORMAL.glob("membership_????.parquet")))
    con.execute(f"""CREATE TEMP TABLE membership_windows AS WITH m AS (
        SELECT * FROM read_parquet({files},union_by_name=true) WHERE active_snapshot),
      edges AS (
        SELECT ref_session AS first_observation,
               lead(ref_session,1,DATE '2026-11-28') OVER (ORDER BY ref_session) AS end_day
        FROM (SELECT DISTINCT ref_session FROM m))
      SELECT m.ref_session,edges.end_day,m.ticker,m.cik,m.security_type,m.venue,m.share_class_figi,
             m.composite_figi,m.source_blob_sha256 AS reference_sha256
      FROM m JOIN edges ON m.ref_session=edges.first_observation
      QUALIFY count(*) OVER(PARTITION BY ref_session,ticker)=1""")
    out=[]
    for part in ("development","locked"):
        folder=DATA/part/"identity"
        folder.mkdir(parents=True,exist_ok=True,mode=0o700)
        path=folder/"dated_windows.parquet"
        if part=="development":
            where=f"ref_session<DATE '{LOCK}'"
            end=f"least(end_day,DATE '{LOCK}')"
            begin="ref_session"
        else:
            where=f"end_day>DATE '{LOCK}'"
            end="end_day"
            begin=f"greatest(ref_session,DATE '{LOCK}')"
        tmp=path.with_suffix(".partial")
        con.execute(f"""COPY (SELECT *,{begin} AS start_in_partition,{end} AS end_in_partition
            FROM membership_windows WHERE {where} ORDER BY ticker,ref_session)
            TO {literal(tmp)} (FORMAT parquet,COMPRESSION zstd,COMPRESSION_LEVEL 3)""")
        if path.exists() and file_hash(path)==file_hash(tmp):
            tmp.unlink()
        else:
            tmp.replace(path)
        out.append({"partition":part,"file":str(path),"sha256":file_hash(path),
                    "rows":pq.ParquetFile(path).metadata.num_rows,"bytes":path.stat().st_size})
    return out


def verify_partition(item,date_col,shadow_path="path"):
    p=Path(item[shadow_path])
    if file_hash(p)!=item["sha256"] or pq.ParquetFile(p).metadata.num_rows!=item["rows"]:
        raise ValueError("Enrichment Parquet digest or row count disagrees with its receipt")
    if not item["rows"]:
        return
    available=pq.ParquetFile(p).metadata
    names=available.schema.names
    col=names.index(date_col)
    expected_lock="locked" in p.parts
    for i in range(available.num_row_groups):
        edge=available.row_group(i).column(col).statistics
        if not edge or not edge.has_min_max or (edge.min>=LOCK)!=expected_lock or (edge.max>=LOCK)!=expected_lock:
            raise ValueError("Observation crossed the locked/development partition boundary")


def compact_coverage(con,meta):
    results={}
    def switches(table,key):
        return dict(zip([x[0] for x in table.description],table.fetchone(),strict=True))
    for each in ("short_interest","short_volume"):
        for part in ("development","locked"):
            matching=[r for r in meta["positioning"] if r["family"]==each and part in Path(r["path"]).parts]
            if not matching:
                continue
            paths=sql_paths([r["path"] for r in matching])
            relation=f"read_parquet({paths})"
            valid_input=("short_interest>=0 AND avg_daily_volume>0 AND isfinite(days_to_cover) AND days_to_cover>=0"
                         if each=="short_interest" else
                         "total_volume>0 AND short_volume BETWEEN 0 AND total_volume AND short_volume_ratio BETWEEN 0 AND 100")
            result=switches(con.execute(f"""SELECT count(*) AS rows,count(DISTINCT ticker) AS unique_ticker_strings,
                      count(DISTINCT observation_date) AS dates,min(observation_date) AS first,max(observation_date) AS latest,
                      count_if(publication_date IS NOT NULL) AS rows_with_known_scheduled_day,
                      count_if({valid_input}) AS mechanically_valid_rows
                      FROM {relation}"""),each)
            con.execute("CREATE OR REPLACE TEMP TABLE classes (figi VARCHAR PRIMARY KEY)")
            totals=Counter()
            for r in matching:
                source=r["path"]
                a,b=r["interval"]
                con.execute(f"""CREATE OR REPLACE TEMP VIEW scope AS SELECT x.*,w.share_class_figi,
                    w.security_type FROM read_parquet({literal(source)}) x LEFT JOIN
                    (SELECT * FROM membership_windows WHERE ref_session<DATE '{b}' AND end_day>DATE '{a}') w
                    ON x.ticker=w.ticker AND x.observation_date>=w.ref_session AND x.observation_date<w.end_day""")
                keyswitch="""security_type='CS' AND share_class_figi IS NOT NULL"""
                date_basis=f" AND usable_on_or_after_date<DATE '{LOCK}'" if part=="development" else ""
                counts=switches(con.execute(f"""SELECT count(*) AS keys_verified,
                    count_if({keyswitch}) AS effective_dated_common_share_rows,
                    count_if({keyswitch} AND ({valid_input}){date_basis}) AS mechanically_valid_dated_common_rows,
                    count_if({keyswitch}{date_basis}) AS conditional_release_eligible_rows_in_partition
                    FROM scope"""),each)
                if counts["keys_verified"]!=r["rows"]:
                    raise ValueError("Dated identity join duplicated positioning rows")
                if part=="locked":
                    counts.pop("conditional_release_eligible_rows_in_partition")
                totals.update({k:v or 0 for k,v in counts.items()})
                con.execute(f"""INSERT OR IGNORE INTO classes SELECT DISTINCT share_class_figi
                               FROM scope WHERE {keyswitch}""")
            result.update(totals)
            result["effective_dated_common_share_classes"]=con.execute("SELECT count(*) FROM classes").fetchone()[0]
            results[f"{each}_{part}"]=result
    return results


def daily_coverage(con,summary):
    output=defaultdict_counter()
    raw={p.stem:p for dev in (True,False) for p in daily_paths(development=dev)}
    for item in summary["months"]:
        path=Path(item["path"])
        when="locked" if "locked" in path.parts else "development"
        receipt=load(path.with_suffix(".json"))
        a,b=receipt["sessions"][0]["day"],receipt["sessions"][-1]["day"]
        results=con.execute(f"""SELECT count(*),count_if(g.vwap>0),count_if(g.grouped_close_conflict),
            count_if(g.vwap>0 AND NOT g.grouped_close_conflict AND g.positive_grouped_activity AND p.valid_ohlcv
                 AND p.valid_window_start AND w.security_type='CS' AND w.share_class_figi IS NOT NULL),
            count_if(g.vwap>0 AND g.has_flat_file_symbol),count_if(NOT g.has_flat_file_symbol)
            FROM read_parquet({literal(path)}) g LEFT JOIN read_parquet({literal(raw[path.stem])}) p USING(session,ticker)
            LEFT JOIN (SELECT * FROM membership_windows WHERE ref_session<=DATE '{b}' AND end_day>DATE '{a}') w
              ON g.ticker=w.ticker AND g.session>=w.ref_session AND g.session<w.end_day""").fetchone()
        output[when].update(dict(zip(("rows","positive_vwap","close_conflicts_over_one_cent",
              "dated_common_same_close_positive_vwap_rows","positive_vwap_reconciled_symbol_date","grouped_only_rows"),
              [x or 0 for x in results],strict=True)))
    return dict(output)


def defaultdict_counter():
    from collections import defaultdict
    return defaultdict(Counter)


def etf_coverage(con):
    by_ticker={t:k for k,v in ETFS.items() for t in v}
    out={}
    for each in ("development","locked"):
        dev=each=="development"
        price=sql_paths(daily_paths(development=dev))
        rows=con.execute(f"""SELECT p.ticker,count(*), count_if(valid_ohlcv AND valid_window_start) AS valid,
              min(session),max(session),
              count_if(m.security_type IN ('ETF','ETN','ETV') AND m.share_class_figi IS NOT NULL),
              count(DISTINCT m.share_class_figi) FILTER(WHERE m.security_type IN ('ETF','ETN','ETV'))
             FROM read_parquet({price}) p LEFT JOIN membership_windows m
               ON p.ticker=m.ticker AND p.session>=m.ref_session AND p.session<m.end_day
             WHERE p.ticker IN (SELECT unnest(?::VARCHAR[])) GROUP BY p.ticker ORDER BY p.ticker""",
             [sorted(by_ticker)]).fetchall()
        out[each]=[{"ticker":t,"mechanism":by_ticker[t],"raw_sessions":raw,"positive_sessions":good,
                    "first":a,"last":b,"typed_dated_class_sessions":verified,"classes":n}
                   for t,raw,good,a,b,verified,n in rows]
    return out


def macro_inputs(con,datasets):
    result=[]
    k={"treasury_yields":("yield_10_year","yield_2_year","yield_3_month"),
       "inflation":("cpi","pce","cpi_year_over_year"),
       "labor_market":("unemployment_rate","labor_force_participation_rate")}
    for name,opts in k.items():
        for item in datasets:
            if item["family"]!=name:
                continue
            columns=[c for c in opts if c in item["field_names"]]
            if not columns:
                continue
            columns=list(columns)
            parts=",".join(f'count("{col}")' for col in columns)
            both=con.execute(f"SELECT {parts}, count(*) FILTER(WHERE "+ " AND ".join(
                f'"{c}" IS NOT NULL' for c in columns)+f") FROM read_parquet({literal(item['path'])})").fetchone()
            result.append({"series":name,"partition":"locked" if "locked" in Path(item["path"]).parts else "development",
                           "fields":dict(zip(columns,both[:-1],strict=True)),"co_available":both[-1],
                           "vintages_verified":0})
    return result


def annual_original_comparison(filing_output):
    from alpha_engine.features.phase6b_text import parse_original
    base=REPORT.parent/"phase9"/"text_capture.jsonl"
    import json
    with base.open() as source:
        originals={r["accession"]:r for s in source if (r:=json.loads(s)).get("status")=="observed"
                   and r.get("form")=="10-K" and r["filed_date"]<LOCK.isoformat()}
    samples=[]
    for item in filing_output["archive"]:
        if item["family"]!="annual_sections" or "development" not in Path(item["path"]).parts:
            continue
        records=pq.ParquetFile(item["path"]).read(columns=["accession","section","text"]).to_pylist()
        samples.extend(r for r in records if r["section"]=="risk_factors" and r["text"] and r["accession"] in originals)
    candidates=sorted(samples,key=lambda r:sha256(("local-risk-section-audit/"+r["accession"]).encode()).digest())[:20]
    ok=[]
    def grams(text):
        tokens=re.findall(r"[a-z0-9]+",text.lower())
        return set(zip(tokens,tokens[1:],tokens[2:],tokens[3:],tokens[4:]))
    for r in candidates:
        source=originals[r["accession"]]
        original=gzip.decompress((Path("data/raw/phase9_text")/source["file"]).read_bytes())
        if sha256(original).hexdigest()!=source["payload_sha256"]:
            raise ValueError("Retained SEC original changed")
        _,tree,cover=parse_original(original,source)
        sec=tree.get("risk_factors",{})
        if not cover or sec.get("status")!="extracted":
            ok.append({"accession":r["accession"],"official_original_sha256":source["payload_sha256"],
                       "cover_validated":cover,"local_section_status":sec.get("status"),"overlap":None})
            continue
        vendor=grams(r["text"])
        local=grams(" ".join(x.text for x in sec["blocks"]))
        overlap=len(vendor&local)/max(len(vendor),1)
        ok.append({"accession":r["accession"],"official_original_sha256":source["payload_sha256"],
                   "cover_validated":cover,"local_section_status":"extracted","overlap":overlap})
    return {"intersection_before_sampling":len(samples),"audited_originals":len(ok),
            "passed_local_cover_and_section":sum(r["overlap"] is not None for r in ok),"records":ok}


def schema_index(groups):
    output={}
    for family,items in groups:
        fields_by_partition={}
        for item in items:
            p=Path(item.get("path") or item["file"])
            key="locked" if "locked" in p.parts else "development"
            allowed=fields_by_partition.setdefault(key,{})
            for f in pq.ParquetFile(p).schema_arrow:
                values=allowed.setdefault(f.name,set())
                values.add(str(f.type))
        output[family]={where:{name:sorted(types) for name,types in sorted(fields.items())}
                        for where,fields in sorted(fields_by_partition.items())}
    return output


def run():
    start=perf_counter()
    results={x:load(REPORT/(x+".json")) for x in ("capability_probe","daily","compact","reference","filings","supplement","open_close")}
    datasets=(results["compact"]["positioning"]+results["compact"]["macro_and_ipo"])
    for item in datasets:
        verify_partition(item,"observation_date")
    for item in results["daily"]["months"]:
        verify_partition(item,"session")
    for item in results["filings"]["archive"]+results["supplement"]["risk_sidecars"]:
        verify_partition(item,"filing_date")
    for item in results["reference"]["dated_company_snapshots"]:
        verify_partition(item,"market_day")
    for item in results["open_close"]["outputs"]:
        verify_partition(item,"observation_date")
    if any(x.get("articles_retained") for k,x in results["capability_probe"]["tests"].items() if k.startswith("news_")):
        raise ValueError("Unresolved source rights were bypassed")
    with connect() as con:
        windows=references(con)
        positioning=compact_coverage(con,results["compact"])
        daily=daily_coverage(con,results["daily"])
        etfs=etf_coverage(con)
        baseline=macro_inputs(con,results["compact"]["macro_and_ipo"])
    by_family={}
    for item in datasets+results["filings"]["archive"]+results["supplement"]["risk_sidecars"]:
        by_family.setdefault(item["family"],[]).append(item)
    by_family.update(daily_vwap=results["daily"]["months"],identity=windows,
                     company_reference=results["reference"]["dated_company_snapshots"],
                     open_close=results["open_close"]["outputs"])
    save_json(REPORT/"schemas.json",schema_index(sorted(by_family.items())))
    prior=verify_daily()
    enabled=check_output(["launchctl","print-disabled",f"gui/{getuid()}"],text=True)
    if not re.search(r'"com\.alpha-engine\.shadow-research"\s*=>\s*enabled',enabled):
        raise ValueError("The collector is disabled")
    secrets=[secret.encode() for secret in Client().secrets]
    for source in (RAW,REPORT):
        for p in source.rglob("*"):
            if not p.is_file():
                continue
            body=gzip.decompress(p.read_bytes()) if p.suffix==".gz" else p.read_bytes()
            if any(s in body for s in secrets):
                raise ValueError("Retained artifacts contain a credential value")
    testlog=(REPORT/"offline_tests.log").read_text()
    match=re.search(r"\d+ passed, \d+ deselected",testlog)
    if not match:
        raise ValueError("Successful offline test receipt is missing")
    used,free=budget()
    cfg=load_settings(Path("config/settings.yaml"))
    pairs={"verified_old_archive":[*prior],"availability_boundary":LOCK,"old_frozen_digests":verify_frozen(cfg),
           "news_items_persisted":0,"trained_models":0,"strategy_labels_read":0,"collector_enabled":True,
           "data_directory_bytes":size(Path("data")),"enrichment_component_bytes":[size(RAW),size(DATA),size(REPORT)],
           "enrichment_total_persistent_bytes":used,"free_at_final_verification_bytes":free,
           "financial_cost_increment_usd":0,"offline_test_results":match.group(),
           "identity_windows":windows,"short_coverage":positioning,"daily_coverage":daily,"etf_qa":etfs,
           "massive_rest_requests_successful_stages_plus_initial_grouped_attempt":3+sum(
               stage["requests"]["rest"] for stage in results.values()),
           "macro_input_coverage":baseline,"annual_original_parser_comparison":annual_original_comparison(results["filings"]),
           "peak_rss_bytes":peak_rss_bytes(),"runtime_seconds":round(perf_counter()-start,3)}
    save_json(REPORT/"verification.json",pairs)
    return pairs
