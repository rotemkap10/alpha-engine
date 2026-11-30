"""Read-only verification of Phase 9 registers, returned marks, and earlier phases."""
from argparse import ArgumentParser
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import gzip
import shutil

import numpy as np
import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.ownership_archive import digest_file
from alpha_engine.features.phase6a_inputs import cited_universe
from alpha_engine.features.research_universe import BENCHMARKS, LOCK, grid
from alpha_engine.features.source import MARKET_PROVIDER, RAW_BASIS


def load(path):
    return json.loads(path.read_text())


def check_history(data):
    reports=data/"reports"
    checks = {reports/p:sha for p,sha in load(reports/"phase7c/registration.json")["archive_sha256"].items()}
    checks.update({data/"processed/phase8a/pilot"/p:sha for p,sha in load(reports/"phase8a/replay.json")["digests"].items()})
    checks.update({data/"processed/phase8b/pilot"/p:sha for p,sha in load(reports/"phase8b/replay.json")["after_digests"].items()})
    matrix=data/"reports/phase5d/development_features_3000.parquet"
    checks[matrix]=load(Path("config/phase8b_13f_v1.json"))["market_matrix_sha256"]
    for path,expected in checks.items():
        if digest_file(path)!=expected:
            raise ValueError(f"Frozen artifact differs: {path}")
    return len(checks)


def raw_mark(store,sid,days):
    selected = store.query("""
        SELECT session,open,close,volume,payload_sha256 FROM daily_prices
        WHERE security_id=? AND provider=? AND adjustment=? AND currency='USD' AND session IN (SELECT unnest(?::DATE[]))
        AND session<?
    """,[sid,MARKET_PROVIDER,RAW_BASIS,days,LOCK])
    return {r["session"]:r for r in selected}


def verify_reversal(settings,reports,store):
    result=load(reports/"reversal_results.json")
    calibrated = pq.read_table(reports/"reversal_outcomes.parquet").to_pylist()
    pin=load(reports/"reversal_formation_pin.json")
    if pin["roster_sha256"]!=digest_file(reports/"reversal_roster.parquet"):
        raise ValueError("Frozen reversal roster differs")
    schedule=grid(date(2019,8,1),LOCK)
    days,_,ix=schedule
    by_arms={k:{} for k in "ABCD"}
    last={}
    for r in calibrated:
        q=ix[r["event"]]
        if r["arm"]=="A":
            if r["z"]>-2.5 or q-last.get(r["cik"],-20)<6:
                raise ValueError("Frozen threshold or issuer cooldown violated")
            last[r["cik"]]=q
        if r["arm"]=="B" and r["z"]<=-2.5:
            raise ValueError("Shock admitted as matched non-shock control")
        key=r["event"],r["matched_to"] or r["security_id"]
        if key in by_arms[r["arm"]]:
            raise ValueError("Repeated arm key")
        by_arms[r["arm"]][key]=r
        if r["outcome_status"]=="priced" and (r["entry"],r["exit"],r["maturity"]) != (days[q+1],days[q+6],days[q+7]):
            raise ValueError("Opening marks or maturity are shifted")
    matches = [set(k) for k in by_arms.values()]
    if matches[0]!=matches[1]:
        raise ValueError("Primary signal/control keys differ")
    by_date={}
    pairs=0
    for k,a in by_arms["A"].items():
        b=by_arms["B"][k]
        if a["cik"]==b["cik"]:
            raise ValueError("Self-matched issuer")
        if a["outcome_status"]==b["outcome_status"]=="priced":
            by_date.setdefault(k[0],[]).append(a["asset"]-b["asset"])
            pairs+=1
    point=np.mean([np.mean(v) for v in by_date.values()])
    main=result["primary_paired_A_minus_B"]
    if pairs!=main["paired"] or not np.isclose(point,main["difference"],atol=1e-14,rtol=0):
        raise ValueError("Independent reversal contrast differs")
    candidates=sorted(by_arms["A"].values(),key=lambda r:sha256(f"{r['event']}:{r['security_id']}".encode()).digest())[:64]
    u=cited_universe(settings)
    for r in candidates:
        sid=r["security_id"]
        t=ix[r["event"]]
        subset=days[t-61:t+1]
        price=raw_mark(store,sid,subset)
        index=raw_mark(store,BENCHMARKS["IWM"],subset)
        raw_v=[price[d]["close"]*price[d]["volume"] for d in subset[-21:-1]]
        x=np.diff(np.log([index[d]["close"] for d in subset]))
        y=np.diff(np.log([price[d]["close"] for d in subset]))
        design=np.stack((np.ones(60),x[:-1]),axis=1)
        alpha,beta=np.linalg.lstsq(design,y[:-1],rcond=None)[0]
        e=y[:-1]-alpha-beta*x[:-1]
        check=(y[-1]-alpha-beta*x[-1]-e.mean())/(np.linalg.norm(e)/np.sqrt(58))
        if not np.allclose([beta,check,np.log(np.median(raw_v))],[r["beta"],r["z"],r["log_dollar"]],rtol=0,atol=1e-10):
            raise ValueError("Independent OLS, price or liquidity differs")
        if r["outcome_status"]=="priced":
            from alpha_engine.features.return_labels import plan_window
            w=plan_window(schedule,r["event"],5)
            interval=u.identity(sid,subset[0],r["event"])
            changes=u.leg(sid,r["ticker"],w,interval=interval).adjustments
            marks=raw_mark(store,sid,[w.entry,w.exit])
            ret=marks[w.exit]["open"]/marks[w.entry]["open"] * np.prod([x.new_shares_per_old_share for x in changes])-1
            if not np.isclose(r["asset"],ret,rtol=0,atol=1e-12):
                raise ValueError("Independent opening-price return differs")
    return {"allocation_rows":len(calibrated),"primary_pairs":pairs,"recomputed_daily_shocks":len(candidates),
            "highest_maturity":result["maximum_maturity"]}


def verify_text(reports,raw):
    if not (reports/"text_coverage.json").exists():
        return None
    plan=load(reports/"text_plan.json")
    logs=[json.loads(line) for line in (reports/"text_capture.jsonl").read_text().splitlines()]
    if len({r["accession"] for r in logs})!=len(logs) or len(logs)>1200 or not {r["accession"] for r in logs}<={r["accession"] for r in plan["plan"]}:
        raise ValueError("Text acquisition exceeded its frozen scope")
    source_hashes = set()
    for row in logs:
        if row["status"]!="observed" or row["file"] in source_hashes:
            continue
        name = row["payload_sha256"]+".gz"
        if row["file"]!=name:
            raise ValueError("Text receipt filename and content identity disagree")
        hash_ = sha256()
        with gzip.open(raw/name,"rb") as stream:
            for block in iter(lambda: stream.read(256*1024),b""):
                hash_.update(block)
        if hash_.hexdigest()!=row["payload_sha256"]:
            raise ValueError("Retained SEC original does not match its content digest")
        source_hashes.add(name)
    rows=pq.read_table(reports/"text_scored_roster.parquet").to_pylist()
    metadata=load(reports/"text_formation.json")["metadata"]
    for r in rows:
        a,b=(date.fromisoformat(metadata[r[k]]["period_end"]) for k in ("prior_accession","current_accession"))
        prior=metadata[r["prior_accession"]]
        if not (datetime.fromisoformat(prior["acceptance_at"])<r["acceptance_at"]<r["cutoff"]<r["decision_at"]
                and 350<=(b-a).days<=380 and r["event"]<LOCK and r["availability_basis"]=="sec_acceptance_proxy"):
            raise ValueError("Filing pair is outside its as-of contract")
    outcome=reports/"text_outcomes.parquet"
    paths=0
    if outcome.exists():
        results=load(reports/"text_results.json")
        cols=pq.read_table(outcome).to_pylist()
        by_date={}
        for r in cols:
            if not r["maturity"]<LOCK:
                raise ValueError("Text outcome crosses the lock")
            if r["status"]=="observed":
                by_date.setdefault(r["event"],[]).append(r)
                paths+=1
        for day in {r["event"] for r in cols}:
            weights = [sum(r["weight_"+arm] for r in cols if r["event"]==day) for arm in "ABCD"]
            if not np.allclose(weights,1.,rtol=0.,atol=1e-12):
                raise ValueError("Formation basket weights differ before censoring")
        diffs=[]
        for xs in by_date.values():
            left=sum(r["weight_D"] for r in xs)
            right=sum(r["weight_B"] for r in xs)
            if left and right and all(sum(r["weight_"+a] for r in xs)>0 for a in "AC"):
                diffs.append(sum(r["relative"]*(r["weight_D"]/left-r["weight_B"]/right) for r in xs))
        if paths!=results["historical_outcome_observations"] or not np.isclose(np.mean(diffs),results["primary_D_minus_B"]["block_60"]["effect"]):
            raise ValueError("Independent text lift or sample differs")
    return {"retained_request_receipts":len(logs),"verified_unique_original_digests":len(source_hashes),
            "precutoff_text_observations":len(rows),"marked_text_observations":paths}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--price-only",action="store_true")
    opts=parser.parse_args()
    start=perf_counter()
    s=load_settings(Path("config/settings.yaml"))
    r=s.data_dir/"reports/phase9"
    with Store(s.data_dir,s.batch_size,resources=s.storage,read_only=True) as st:
        numeric=verify_reversal(s,r,st)
    result={"prior_frozen_content_digests":check_history(s.data_dir),"reversal":numeric}
    raw=s.data_dir/"raw/phase9_text"
    if not opts.price_only:
        result["text"]=verify_text(r,raw)
    folders=[r,raw]
    result.update({"available_disk_bytes":shutil.disk_usage(s.data_dir).free,
                   "phase_persistent_bytes":sum(f.stat().st_size for p in folders for f in p.rglob("*") if f.is_file()),
                   "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()})
    save_json(r/("reversal_independent_checks.json" if opts.price_only else "verification.json"),result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
