"""Run the bounded SEC Form 13F ownership pilot and retain private source receipts."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import fcntl
import json
import shutil
from urllib.parse import urlsplit

import acquire_sec_bulk as bulk
from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.features.ownership_archive import filing_url, normalize_archive, submissions_metadata, digest_file
from alpha_engine.features.ownership_evidence import control_cases, reconcile_identity_original, reconcile_original

POLICY=Path("config/phase8a_13f_v1.json")
REGISTRY=Path("docs/PHASE_8A_EXPERIMENT_REGISTRY.md")
IDENTITY_CONTROLS=Path("config/phase8a_identity_controls_v1.json")
LIST_BASE="https://www.sec.gov/files/divisions/investment/13f/"


def permitted(url):
    parsed=urlsplit(url)
    if parsed.scheme!="https" or parsed.netloc!="www.sec.gov" or not parsed.path.startswith((
        "/Archives/edgar/data/", "/files/divisions/investment/13f/","/files/structureddata/data/form-13f-data-sets/"
    )) or parsed.query or parsed.fragment:
        raise ValueError("Outside registered official SEC sources")
    return url


def load(path):
    return json.loads(path.read_text())


def usage(started):
    return {"seconds":round(perf_counter()-started,3),"peak_rss_bytes":peak_rss_bytes(),"financial_cost_usd":0}


def get_archive(root, quarter, contact, budget, policy, fetch):
    name=f"{quarter}_form13f"
    p=root/(name+".zip")
    meta=p.with_suffix(".json")
    if not p.is_file() or not meta.is_file():
        if not fetch:
            raise ValueError(f"Official SEC archive {quarter} has no local source receipt")
        if shutil.disk_usage(root).free<policy["minimum_free_bytes"]+policy["raw_archive_max_bytes"]:
            raise ValueError("Insufficient disk headroom for acquisition")
        bulk.ROOT=root
        bulk.MAX_BYTES=policy["raw_archive_max_bytes"]
        bulk.acquire(name,permitted(filing_url(quarter)),contact,budget)
    return p,load(meta)


def original_reconciliation(settings, policy, raw, reports, partition, started):
    cases=control_cases(partition,policy["control_seed"],policy["controls_per_filing_type"])
    save_json(reports/"control_registration.json",cases)
    relevant=defaultdict(set)
    for c in cases:
        relevant[c["manager_cik"]].add(c["accession"])
    clocks,_=submissions_metadata(settings.data_dir/"raw/sec_bulk/filings.zip",relevant,set(),
                                 min(c["filed_on"] for c in cases),max(c["filed_on"] for c in cases))
    budget=RequestBudget(.5,len(cases))
    client=HttpClient("sec",sec_contact(".env"),settings.http,budget,DiskCache(raw/"official_documents",36500,budget),max_bytes=12*1024**2)
    rows=[]
    error=None
    for case in cases:
        try:
            body,source=client.get(permitted(case["source_url"]))
        except ProviderError as issue:
            rows.append({**case,"error":issue.code,"matched":False})
            if issue.stop:
                error=issue.code
                break
            continue
        matched=reconcile_original(partition,case,body,clocks.get(case["accession"],{}).get("acceptance_at"))
        rows.append({**case,"source":asdict(source),**matched})
    report={"sample":rows,"successful":sum(r["matched"] for r in rows),"requested_sample":len(cases),
            "full_filing_types_covered":sorted({r["category"] for r in rows if r["matched"]}),
            "submissions_clock_matches":sum(bool(r.get("acceptance_matches_submissions")) for r in rows),
            "bulk_original_holding_rows_matched":sum(r.get("matched_rows",0) for r in rows),
            "network_issue":error,"network":asdict(budget.counters),**usage(started)}
    save_json(reports/"original_reconciliation.json",report)
    return {k:v for k,v in report.items() if k!="sample"}


def freeze(reports, processed):
    policy=load(POLICY)
    initial=load(reports/"initial_validation.json")
    originals=load(reports/"original_reconciliation.json")
    if not initial["holding_rows"] or initial["peak_rss_bytes"]>2_000_000_000 or initial["cover_period_mismatches"]:
        raise ValueError("First-archive structure or memory gate failed")
    required={"additions","combination","holdings","notice","restatement"}
    if (originals["network_issue"] or not required<=set(originals["full_filing_types_covered"])
        or originals["successful"]<len(required) or originals["submissions_clock_matches"]<len(required)):
        raise ValueError("Independent first-archive controls failed")
    checks={"policy_sha256":digest_file(POLICY),"registry_sha256":digest_file(REGISTRY),
            "initial_manifest_sha256":digest_file(processed/policy["first_archive"]/"manifest.json"),
            "first_archive_original_reconciliation_sha256":digest_file(reports/"original_reconciliation.json"),
            "pilot_filing_archives":policy["pilot_filing_archives"],"historical_price_outcomes_accessed":False}
    target=reports/"pilot_registration.json"
    if target.is_file() and load(target)!=checks:
        raise ValueError("Frozen pilot receipt differs")
    if not target.is_file():
        save_json(target,checks)
    return checks


def pilot_fetch(settings, policy, reports, raw, processed, started):
    freeze(reports,processed)
    if not (reports/"pilot_registration.json").is_file():
        raise ValueError("Freeze the pilot before source expansion")
    contact=sec_contact(".env")
    budget=RequestBudget(.5,len(policy["pilot_filing_archives"])+len(policy["reporting_quarters"]))
    client=HttpClient("sec",contact,settings.http,budget,DiskCache(raw/"official_documents",36500,budget),max_bytes=12*1024**2)
    results={"archives":[],"lists":[]}
    for q in policy["pilot_filing_archives"]:
        p,r=get_archive(raw,q,contact,budget,policy,True)
        results["archives"].append({"filing_archive":q,"bytes":p.stat().st_size,"sha256":r["sha256"],"url":r["source_url"]})
        save_json(reports/"acquisition.json",{**results,"network":asdict(budget.counters),**usage(started)})
    for reporting in policy["reporting_quarters"]:
        year,month,_=reporting.split("-")
        q=f"{year}q{int(month)//3}"
        url=permitted(LIST_BASE+f"13flist{q}.pdf")
        body,source=client.get(url)
        if not body.startswith(b"%PDF"):
            raise ValueError("Official 13(f) securities list was not a PDF")
        results["lists"].append({"reporting_period":reporting,"payload":asdict(source),"bytes":len(body)})
        save_json(reports/"acquisition.json",{**results,"network":asdict(budget.counters),**usage(started)})
    return {**results,"network":asdict(budget.counters),**usage(started)}


def identity_controls(settings, raw, reports, started):
    claims=load(IDENTITY_CONTROLS)
    budget=RequestBudget(.5,sum(len(c["observations"]) for c in claims))
    contact=sec_contact(".env")
    cache=DiskCache(raw/"official_documents",36500,budget)
    client=HttpClient("sec",contact,settings.http,budget,cache,max_bytes=4*1024**2)
    rows=[]
    for claim in claims:
        documents=[]
        for obs in claim["observations"]:
            body,source=client.get(permitted(obs["url"]))
            documents.append({**obs,**reconcile_identity_original(body,claim,obs),"source":asdict(source)})
        rows.append({**claim,"observations":documents})
    result={"cases":rows,"network":asdict(budget.counters),"source_registration_sha256":digest_file(IDENTITY_CONTROLS),**usage(started)}
    save_json(reports/"identity_controls.json",result)
    return {"controls_with_all_documents_reconciled":sum(all(d["passed"] for d in r["observations"]) for r in rows),
            "network":result["network"]}


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("first-fetch","first","originals","freeze","pilot-fetch","identity-controls","pilot"))
    args=cli.parse_args()
    policy=load(POLICY)
    settings=load_settings(Path("config/settings.yaml"))
    raw,processed,reports=(settings.data_dir/group/"phase8a" for group in ("raw","processed","reports"))
    for directory in (raw,processed,reports):
        directory.mkdir(parents=True,exist_ok=True)
    started=perf_counter()
    with (reports/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        q=policy["first_archive"]
        if args.stage in ("first-fetch","first"):
            fetch=args.stage=="first-fetch"
            budget=RequestBudget(.5,1)
            p,r=get_archive(raw,q,sec_contact(".env") if fetch else None,budget,policy,fetch)
            normalize_started=perf_counter()
            result={**normalize_archive(p,r,processed/q,settings,policy),**usage(started)}
            result["normalization_seconds"]=round(perf_counter()-normalize_started,3)
            result["network"]=asdict(budget.counters)
            recorded=reports/"initial_validation.json"
            if not recorded.exists():
                save_json(recorded,result)
        elif args.stage=="originals":
            result=original_reconciliation(settings,policy,raw,reports,processed/q,started)
        elif args.stage=="freeze":
            result=freeze(reports,processed)
        elif args.stage=="pilot-fetch":
            result=pilot_fetch(settings,policy,reports,raw,processed,started)
        elif args.stage=="identity-controls":
            freeze(reports,processed)
            result=identity_controls(settings,raw,reports,started)
        else:
            from alpha_engine.features.ownership_pilot import run_pilot
            freeze(reports,processed)
            result=run_pilot(settings,policy,raw,processed,reports,started)
    print(json.dumps(result,indent=2,default=str))


if __name__=="__main__":
    main()
