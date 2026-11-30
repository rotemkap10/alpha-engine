"""Test a fixed sample of original SEC Schedule 13D/G files against advisory 13F links."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict
from datetime import date
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import html
import json
import re

import exchange_calendars as xc
import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.models import Source
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.features.ownership_evidence import explicit_event_date, reconcile_identity_original
from run_phase8a import permitted

SIZE=30
CRITERIA="2018q4.advisory.direct-cusip-class-anchors.v1"
PERIODS=((date(2017,12,31),"2018-01-01","2018-02-28"),(date(2018,12,31),"2019-01-01","2019-02-28"))
REPORTS={"SC 13G","SC 13G/A","SC 13D","SC 13D/A"}


def plan(data):
    derived=data/"processed/phase8a/pilot"
    q4=date(2018,12,31)
    signals=pq.read_table(derived/"breadth_coverage.parquet").to_pylist()
    cands={r["security_id"] for r in signals if r["report_period"]==q4 and r["mapping_grade"]=="supported_advisory"}
    cusips={}
    for row in pq.read_table(derived/"standalone_candidate_positions.parquet",
                             columns=["report_period","security_id","cusip"]).to_pylist():
        if row["report_period"]==q4 and row["security_id"] in cands:
            cusips[row["security_id"]]=row["cusip"]
    intervals=json.loads((data/"reports/phase5d/recovered_bookends.json").read_text())["intervals"]
    by_sid=defaultdict(set)
    for r in intervals:
        if r["security_id"] in cusips and r["first"]["share_class"]==r["last"]["share_class"]:
            by_sid[r["security_id"]].add((r["cik"],r["symbol"],r["first"]["share_class"]))
    prepared=[]
    with ZipFile(data/"raw/sec_bulk/filings.zip") as z:
        for sid,aliases in sorted(by_sid.items()):
            if len(aliases)!=1:
                continue
            cik,symbol,kind=next(iter(aliases))
            with z.open(f"CIK{cik:010}.json") as stream:
                subject=json.load(stream)
            blob=subject["filings"]
            relevant=[]
            def collect(block):
                for accession,form,day in zip(block["accessionNumber"],block["form"],block["filingDate"],strict=True):
                    if form in REPORTS and any(lo<=day<hi for _,lo,hi in PERIODS):
                        relevant.append((day,form,accession))
            collect(blob["recent"])
            for x in blob["files"]:
                if x["filingTo"]>=PERIODS[0][1] and x["filingFrom"]<PERIODS[-1][2]:
                    with z.open(x["name"]) as stream:
                        collect(json.load(stream))
            evidence=[]
            for day,low,high in PERIODS:
                matching=[v for v in relevant if low<=v[0]<high]
                if not matching:
                    break
                filed,form,acc=max(matching,key=lambda v:(v[1].startswith("SC 13G"),v[0],v[2]))
                evidence.append({"period_end":str(day),"event_token":day.strftime("%B %d, %Y"),
                                 "filed_on":filed,"form":form,
                                 "url":f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}.txt"})
            if len(evidence)==2:
                prepared.append({"security_id":sid,"issuer_cik":cik,"ticker":symbol,"cusip":cusips[sid],
                                 "issuer":(subject.get("name") or "").upper(),"class":kind,"observations":evidence})
    key=lambda x:sha256(f"{CRITERIA}:{x['security_id']}".encode()).digest()
    labeled=sorted((c for c in prepared if c["class"]!="unqualified_common"),key=key)
    ordinary=sorted((c for c in prepared if c["class"]=="unqualified_common"),key=key)
    special=labeled[:6]
    chosen=special+ordinary[:SIZE-len(special)]
    return {"criteria":CRITERIA,"candidate_ciks_with_two_prespecified_filing_windows":len(prepared),
            "sample_size":len(chosen),"cases":chosen,"numerical_returns_accessed":False}


def cover_checks(body, claim, observation):
    start=body.split(b"<SEC-HEADER>",1)[-1]
    parsed=reconcile_identity_original(start,claim,observation)
    doc=body.split(b"<DOCUMENT>",1)[-1].split(b"</DOCUMENT>",1)[0]
    plain=html.unescape(re.sub(rb"<[^>]*>",b" ",doc).decode("latin-1"))
    plain=" ".join(plain.split()).upper()
    first_page=re.split(r"CHECK THE APPROPRIATE BOX|CHECK THE FOLLOWING BOX",plain,maxsplit=1)[0][:6500]
    explicit_codes=set(re.findall(r"\b([A-Z0-9]{8}[0-9])\b",first_page))
    conflicting={cusip for cusip in explicit_codes if cusip!=claim["cusip"] and
                 re.search(rf"(?:CUSIP\s+(?:NUMBER|NO\.?).{{0,12}}\b{cusip}\b|\b{cusip}\b.{{0,12}}CUSIP\s+(?:NUMBER|NO\.?))",
                           first_page)}
    # Give precedence to an explicit letter class on the filing cover.
    declared={m[1] for m in re.finditer(r"\bCLASS\s+([A-Z])\s+(?:(?:VOTING|NON[- ]VOTING)\s+)?(?:COMMON|CAPITAL)\s+(?:STOCK|SHARES)\b",first_page)}
    if claim["class"]=="unqualified_common":
        correct_class=not declared and bool(re.search(r"\bCOMMON\s+(?:STOCK|SHARES)\b",first_page))
    else:
        correct_class=declared=={claim["class"][-1]}
    anchor=date.fromisoformat(observation["period_end"])
    last_session=xc.get_calendar("XNYS").date_to_session(anchor,"previous").date()
    checks={**parsed["checks"],"share_class":correct_class,"event_period":explicit_event_date(first_page,(anchor,last_session)),
            "cusip":claim["cusip"] in explicit_codes and not conflicting}
    # Subject CIK in the original header authenticates issuer names that changed later.
    checks.pop("issuer")
    return {"passed":all(checks.values()),"checks":checks,"acceptance_at":parsed["acceptance_at"],
            "conflicting_explicit_cusip":bool(conflicting)}


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("plan","verify"))
    cli.add_argument("--offline",action="store_true",help="Require the already retained original documents")
    args=cli.parse_args()
    started=perf_counter()
    settings=load_settings(Path("config/settings.yaml"))
    root=settings.data_dir/"reports/phase8a"
    registered=root/"identity_sample_registration.json"
    if args.stage=="plan":
        result=plan(settings.data_dir)
        if registered.exists() and json.loads(registered.read_text())!=result:
            raise ValueError("Frozen identity sample changed")
        if not registered.exists():
            save_json(registered,result)
        print(json.dumps({k:v for k,v in result.items() if k!="cases"}))
        return
    plan_data=json.loads(registered.read_text())
    if plan_data["criteria"]!=CRITERIA or plan_data["sample_size"]>SIZE:
        raise ValueError("Invalid identity control registration")
    budget=RequestBudget(.5,2*plan_data["sample_size"])
    cache=DiskCache(settings.data_dir/"raw/phase8a/official_documents",36500,budget)
    client=None if args.offline else HttpClient("sec",sec_contact(".env"),settings.http,budget,cache,max_bytes=4*1024**2)
    cases=[]
    halted=None
    for claim in plan_data["cases"]:
        outcomes=[]
        for obs in claim["observations"]:
            try:
                url=permitted(obs["url"])
                if client is None:
                    found=cache.get(url)
                    if not found:
                        raise ValueError("A frozen identity document is missing from the local archive")
                    at,body=found
                    source=Source("sec",url,at,sha256(body).hexdigest())
                else:
                    body,source=client.get(url)
                outcomes.append({**obs,**cover_checks(body,claim,obs),"source":asdict(source)})
            except ProviderError as exc:
                outcomes.append({**obs,"passed":False,"error":exc.code})
                if exc.stop:
                    halted=exc.code
                    break
        cases.append({**claim,"observations":outcomes,"all_controls_passed":len(outcomes)==2 and all(o["passed"] for o in outcomes)})
        if halted:
            break
    result={"cases":cases,"planned":plan_data["sample_size"],"processed":len(cases),
            "verified_pairs":sum(c["all_controls_passed"] for c in cases),
            "documents_compared":sum("source" in o for c in cases for o in c["observations"]),
            "documents_passing":sum(o["passed"] for c in cases for o in c["observations"]),
            "network":asdict(budget.counters),"network_stop_reason":halted,
            "runtime_seconds":round(perf_counter()-started,3),"peak_rss_bytes":peak_rss_bytes(),"price_outcomes_read":0}
    save_json(root/"identity_sample_audit.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="cases"},indent=2))


if __name__=="__main__":
    main()
