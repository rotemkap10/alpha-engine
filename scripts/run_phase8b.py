"""Run the registered Form 13F mapping recovery."""
from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit
import fcntl
import gzip
import json
import shutil

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, RequestBudget
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.features.ownership_archive import digest_file, normalize_archive
from alpha_engine.features.ownership_recovery import market_timing, registry_digest
from run_phase8a import get_archive, permitted

POLICY=Path("config/phase8b_13f_v1.json")
REGISTRY=Path("docs/PHASE_8B_EXPERIMENT_REGISTRY.md")
MAPPING_REGISTRY=Path("docs/PHASE_8B_MAPPING_CONTROLS.md")


def load(path):
    return json.loads(path.read_text())


def measure(started):
    return {"runtime_seconds":round(perf_counter()-started,3),"peak_rss_bytes":peak_rss_bytes(),"financial_cost_usd":0}


def phase_growth(*roots):
    return sum(p.stat().st_size for root in roots for p in root.rglob("*") if p.is_file())


def official_list_url(quarter):
    return f"https://www.sec.gov/files/investment/13flist{quarter}.txt"


def sec_url(url):
    check=urlsplit(url)
    if check.scheme=="https" and check.netloc=="www.sec.gov" and check.path.startswith("/files/investment/13flist") and not check.query and not check.fragment:
        return url
    return permitted(url)


def read_receipt(raw, source):
    url=source["source_url"]
    cache=raw/"official_documents"/f"{sha256(url.encode()).hexdigest()}.gz"
    with gzip.open(cache,"rb") as file:
        file.readline()
        body=file.read()
    if sha256(body).hexdigest()!=source["payload_sha256"]:
        raise ValueError("Official reference evidence failed SHA-256 verification")
    return body


def acquire(settings, policy, base, raw, processed, reports, start):
    contact=sec_contact(".env")
    budget=RequestBudget(policy["sec_requests_per_second"],len(policy["filing_archives"])+len(policy["reporting_quarters"]))
    client=HttpClient("sec",contact,settings.http,budget,DiskCache(raw/"official_documents",36500,budget),max_bytes=3*1024**2)
    result={"archives":[],"lists":[]}
    for quarter in policy["filing_archives"]:
        if phase_growth(raw,processed,reports)+base["raw_archive_max_bytes"]>policy["phase_persistent_max_bytes"]:
            raise ValueError("13F archive would exceed the phase's persistent cap")
        path,receipt=get_archive(raw,quarter,contact,budget,base,True)
        result["archives"].append({"quarter":quarter,"bytes":path.stat().st_size,"source":receipt})
        save_json(reports/"acquisition.json",{**result,"requests":asdict(budget.counters),**measure(start)})
    for period in policy["reporting_quarters"]:
        y,m,_=period.split("-")
        q=f"{y}q{int(m)//3}"
        body,source=client.get(sec_url(official_list_url(q)))
        if len(body)<100_000 or b"<html" in body[:300].lower():
            raise ValueError("The official 13(f) list was not the expected fixed-width listing")
        result["lists"].append({"period_end":period,"bytes":len(body),"source":asdict(source)})
        save_json(reports/"acquisition.json",{**result,"requests":asdict(budget.counters),**measure(start)})
    return {**result,"requests":asdict(budget.counters),**measure(start)}


def normalize_pilot(settings, policy, base, raw, processed, reports):
    results={}
    for q in policy["filing_archives"]:
        path=raw/f"{q}_form13f.zip"
        manifest=normalize_archive(path,load(path.with_suffix(".json")),processed/q,settings,base)
        results[q]=manifest
        if phase_growth(raw,processed,reports)>policy["phase_persistent_max_bytes"]:
            raise ValueError("13F normalized partitions exceeded the phase resource cap")
    return results


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("overlap","sources","plan","documents","analyze"))
    args=parser.parse_args()
    start=perf_counter()
    settings=load_settings(Path("config/settings.yaml"))
    policy=load(POLICY)
    base=load(Path(policy["phase8a_policy"]))
    raw,processed,reports=(settings.data_dir/folder/"phase8b" for folder in ("raw","processed","reports"))
    for directory in raw,processed,reports:
        directory.mkdir(parents=True,exist_ok=True)
    with (reports/"study.lock").open("a") as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        overlap,rows,clocks=market_timing(settings.data_dir,policy,base)
        exported=json.loads(json.dumps(overlap,default=str))
        overlap_receipt=reports/"market_overlap.json"
        if args.stage=="overlap":
            if overlap_receipt.exists() and load(overlap_receipt)!=exported:
                raise ValueError("The frozen market overlap changed")
            if not overlap_receipt.exists():
                save_json(overlap_receipt,overlap)
            result=overlap["dates"]
        else:
            if load(overlap_receipt)!=exported:
                raise ValueError("Freeze the predictor-only market overlap before acquiring evidence")
            pins={"policy":digest_file(POLICY),"registry":registry_digest(REGISTRY),
                  "phase8a_policy":digest_file(Path(policy["phase8a_policy"])),
                  "market_overlap":digest_file(overlap_receipt)}
            pin=reports/"registration.json"
            if pin.exists() and load(pin)!=pins:
                raise ValueError("The frozen Phase 8B scope changed")
            if args.stage=="sources":
                if not pin.exists():
                    save_json(pin,pins)
                source_receipt=reports/"acquisition.json"
                if (reports/"mapping_registration.json").exists():
                    if digest_file(source_receipt)!=load(reports/"mapping_registration.json")["acquisition"]:
                        raise ValueError("Frozen Phase 8B acquisition changed")
                    result=load(source_receipt)
                else:
                    result=acquire(settings,policy,base,raw,processed,reports,start)
            else:
                from alpha_engine.features import ownership_recovery as recovery
                sources=load(reports/"acquisition.json")
                lists={v["period_end"]:read_receipt(raw,v["source"]) for v in sources["lists"]}
                mapping_pin=reports/"mapping_registration.json"
                source_pins={"mapping_registry":digest_file(MAPPING_REGISTRY),"acquisition":digest_file(reports/"acquisition.json")}
                if args.stage=="plan" and not mapping_pin.exists():
                    result=recovery.prepare_plan(settings,policy,rows,clocks,lists,reports,start)
                    source_pins["sample"]=digest_file(reports/"mapping_plan.json")
                    save_json(mapping_pin,source_pins)
                else:
                    source_pins["sample"]=digest_file(reports/"mapping_plan.json")
                    if load(mapping_pin)!=source_pins:
                        raise ValueError("Frozen Phase 8B mapping source changed")
                    if args.stage=="plan":
                        result=load(reports/"mapping_plan.json")["by_pair"]
                    elif args.stage=="documents":
                        original_receipt=reports/"originals.json"
                        if original_receipt.exists():
                            result={k:v for k,v in load(original_receipt).items() if k!="documents"}
                        else:
                            result=recovery.get_documents(settings,policy,raw,reports,sec_url,start)
                    else:
                        normalized=normalize_pilot(settings,policy,base,raw,processed,reports)
                        result=recovery.analyze(settings,policy,base,rows,clocks,lists,normalized,raw,processed,reports,start)
    print(json.dumps(result,indent=2,default=str))


if __name__=="__main__":
    main()
