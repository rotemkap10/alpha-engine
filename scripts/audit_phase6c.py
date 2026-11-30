"""Read-only footprint, exact duplicate verification and cloud warmup sizing."""
from collections import Counter, defaultdict
from datetime import date, timedelta
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import csv
import json
import os
import shutil

from audit_storage import database_inventory
from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.alpaca import ADJUSTMENT
from alpha_engine.data.storage import Store
from alpha_engine.features.source import grid
from alpha_engine.insider.operations import publish
from alpha_engine.insider.prospective_market import previous_session

ROOT=Path.cwd()


def classify(path):
    p=path.parts
    if p[0]==".git":
        return "git_history","B"
    if p[0]==".venv":
        return "python_environment","C"
    if path.suffix==".wal" or any(x.endswith((".tmp",".partial",".part")) for x in p):
        return "live_wal_or_temporary","D"
    if path.suffix==".log":
        return "logs","B"
    if p[0]=="build" and len(p)>1 and p[1] in {"phase4c","phase4d","phase4e"}:
        return "deployment_seed_artifacts","B"
    if p[0]=="deploy":
        return "deployment_source","B"
    if "rollback" in path.name or any("backup" in x for x in p):
        return "backups","B"
    if "__pycache__" in p or p[0]==".pytest_cache" or p[0]=="build" or any(x.endswith(".egg-info") for x in p):
        return "generated_build_and_test_cache","D"
    if path==Path("data/processed/alpha.duckdb"):
        return "authoritative_market_and_financial_database","A"
    if path==Path("data/event_intelligence/insider.duckdb"):
        return "insider_ledger_database","A"
    if p[:3] in (("data","raw","sec_bulk"),("data","raw","phase5d_sec_notes")):
        return "official_sec_bulk_and_notes","A"
    if p[:3]==("data","raw","sec_insider"):
        return "historical_insider_archives","A"
    if p[:3] in (("data","raw","sec_original"),("data","raw","phase5d_cover_originals"),("data","raw","phase4c_identity")):
        return "sec_originals_and_identity","A"
    if p[:3]==("data","raw","phase4d_text"):
        return "sec_text_originals","A"
    if p[:3]==("data","raw","sec_insider_live"):
        return "prospective_sec_receipts_and_originals","A"
    if p[:3]==("data","event_intelligence","prospective_momentum") and path.suffix!="lock":
        return "prospective_market_features_and_decisions","A" if path.name!="recomputation.json" else "B"
    if p[:2]==("data","raw"):
        untouched="phase4d_yahoo" not in p and "market_history" not in p
        return "provider_cache_or_reference", "B" if untouched else "C"
    if p[:2]==("data","reports"):
        if path.suffix==".parquet":
            return "frozen_feature_or_prediction_matrices","B"
        if "phase6b" in p or "text" in path.name:
            return "text_reports_and_passage_evidence","B"
        return "research_outputs","B"
    if p[0]=="data" and path.suffix==".duckdb":
        return "earlier_reference_and_dev_databases","B"
    return ("other_data" if p[0]=="data" else "project_source"),"B"


def sample_files():
    seen=set()
    totals=defaultdict(Counter)
    directory=defaultdict(Counter)
    entries=[]
    for base, dirs, files in os.walk(ROOT):
        here=Path(base)
        for leaf in files:
            p=here/leaf
            if p.is_symlink() or not p.is_file():
                continue
            rel=p.relative_to(ROOT)
            info=p.stat()
            key = info.st_dev,info.st_ino
            bucket, cls=classify(rel)
            row={"path":str(rel),"category":bucket,"class":cls,"files":1,"logical":info.st_size,
                 "allocated":0 if key in seen else info.st_blocks*512,"hardlink_alias":key in seen}
            seen.add(key)
            entries.append(row)
            counter={k:row[k] for k in ("files","logical","allocated")}
            totals[bucket].update(counter)
            for depth in range(1,min(len(rel.parts),4)):
                directory[str(Path(*rel.parts[:depth]))].update(counter)
    return entries,totals,directory


def duplicate_artifacts(entries):
    nominal=defaultdict(list)
    eligible={"deployment_seed_artifacts","earlier_reference_and_dev_databases","other_data",
              "sec_originals_and_identity","sec_text_originals","prospective_sec_receipts_and_originals",
              "provider_cache_or_reference"}
    for r in entries:
        if r["category"] in eligible and 512<=r["logical"]<=32*1024**2 and not r["hardlink_alias"]:
            nominal[r["logical"]].append(r)
    matched=[]
    for level in nominal.values():
        if len(level)<2:
            continue
        digests=defaultdict(list)
        for r in level:
            with open(ROOT/r["path"],"rb") as f:
                digests[file_digest(f,"sha256").hexdigest()].append(r)
        for digest, rows in digests.items():
            if len(rows)>1:
                matched.append({"sha256":digest,"byte_identical":True,"paths":[r["path"] for r in rows],
                                "logical_bytes_each":rows[0]["logical"],
                                "logical_savings_if_one_kept":sum(r["logical"] for r in rows[1:])})
    return sorted(matched,key=lambda r:-r["logical_savings_if_one_kept"])


def warmup(settings, output):
    from datetime import UTC, datetime
    from alpha_engine.features.source import resolve_targets
    clock=datetime.now(UTC)
    anchor=previous_session(clock)
    axis=grid(anchor-timedelta(days=420),anchor+timedelta(days=1))[0][-253:]
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store, TemporaryDirectory(prefix="phase6c-window-") as folder:
        targets,_=resolve_targets(store,settings.data_dir)
        ids=[s.security_id for s in targets]
        projection="""SELECT security_id,session,open,high,low,close,volume,currency,adjustment,
             source_url,payload_sha256,retrieved_at,last_seen_at,ingested_at FROM daily_prices
             WHERE provider='alpaca' AND adjustment=? AND security_id IN (SELECT unnest(?::VARCHAR[]))
             AND session IN (SELECT unnest(?::DATE[]))"""
        arguments=[ADJUSTMENT, ids,list(axis)]
        base=store.db.execute(f"SELECT count(*), count(DISTINCT security_id), count(*) FILTER (WHERE volume>0), max(session) FROM ({projection})",arguments).fetchone()
        latest=settings.data_dir/"event_intelligence/prospective_momentum"/str(anchor)/"daily_bars.parquet"
        observed=0
        if latest.is_file():
            observed=store.db.execute(f"SELECT count(*) FROM read_parquet(?) AS o WHERE NOT EXISTS (SELECT 1 FROM ({projection}) h WHERE h.security_id=o.security_id AND h.session=o.session)",[str(latest),*arguments]).fetchone()[0]
        trials=[]
        for codec, order, level in (("snappy","session,security_id",None),("zstd","session,security_id",3),
                                     ("zstd","security_id,session",3),("zstd","security_id,session",9)):
            p=Path(folder)/f"{len(trials)}.parquet"
            t=perf_counter()
            options=f"FORMAT PARQUET, COMPRESSION {codec}, ROW_GROUP_SIZE 32768"
            if level is not None:
                options+=f", COMPRESSION_LEVEL {level}"
            store.db.execute(f"COPY ({projection} ORDER BY {order}) TO '{p}' ({options})",arguments)
            export=perf_counter()-t
            same=store.db.execute(f"""SELECT count(*) FROM (
                (SELECT * FROM ({projection}) EXCEPT ALL SELECT * FROM read_parquet(?)) UNION ALL
                (SELECT * FROM read_parquet(?) EXCEPT ALL SELECT * FROM ({projection})))""",
                [*arguments,str(p),str(p),*arguments]).fetchone()[0]
            if same:
                raise ValueError("Parquet warmup export changed source rows")
            t=perf_counter()
            for _ in range(3):
                store.db.execute("SELECT count(volume) FROM read_parquet(?) WHERE security_id IN (SELECT unnest(?::VARCHAR[]))",[str(p),ids[:24]]).fetchone()
            trials.append({"codec":codec,"order":order,"level":level,"bytes":p.stat().st_size,"export_s":round(export,3),
                           "query_ms_average":round((perf_counter()-t)*1000/3,3),"different_rows":same})
        projection_rel="""SELECT table_name,estimated_size FROM duckdb_tables()
         WHERE table_name IN ('market_revisions','corporate_actions','security_identifiers','data_quality_issues','securities_master') ORDER BY 1"""
        return {"target_names":len(ids),"sessions":len(axis),"from_session":axis[0],"through_session":axis[-1],
                "theoretical_rows":len(ids)*len(axis),"primary_rows":base[0],"target_issues_with_rows":base[1],
                "positive_volume_primary_rows":base[2],"latest_primary_session":base[3],"sidecar_only_rows":observed,
                "trials":trials,"bounded_auxiliary_source_table_rows":dict(store.db.execute(projection_rel).fetchall())}


def main():
    start=perf_counter()
    settings=load_settings(Path("config/settings.yaml"))
    output=settings.data_dir/"reports/phase6c"
    output.mkdir(exist_ok=True)
    entries,totals,directory=sample_files()
    exact=duplicate_artifacts(entries)
    active=database_inventory(settings.data_dir/"processed/alpha.duckdb")
    ledger=database_inventory(settings.data_dir/"event_intelligence/insider.duckdb")
    sample=warmup(settings,output)
    def pair(rows):
        return {k:sum(r[k] for r in rows) for k in ("allocated","logical","files")}
    result={"workspace":pair(entries),"data_directory":pair([r for r in entries if r["path"].startswith("data/")]),
            "largest_files":sorted(entries,key=lambda r:-r["logical"])[:30],
            "largest_directories":dict(sorted(directory.items(),key=lambda a:-a[1]["allocated"])[:60]),
            "categories":totals,"database":active,"insider":ledger,"duplicates":exact,"warmup":sample,
            "free_bytes":shutil.disk_usage(ROOT).free,"runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}
    publish(output/"storage.json",json.dumps(result,default=str,indent=2)+"\n")
    manifest=output/"file_inventory.csv"
    with manifest.open("w",newline="") as handle:
        order=("path","category","class","files","logical","allocated","hardlink_alias")
        writer=csv.DictWriter(handle,fieldnames=order)
        writer.writeheader()
        for row in sorted(entries,key=lambda r:r["path"]):
            writer.writerow(row)
    print(json.dumps({k:result[k] for k in ("workspace","data_directory","duplicates","warmup","free_bytes","runtime_seconds","peak_rss_bytes")},default=str,indent=2))


if __name__=="__main__":
    main()
