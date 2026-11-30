"""Deterministically chosen Form 4 source samples, with no market outcomes."""
from dataclasses import asdict
from decimal import Decimal
from time import perf_counter
from xml.etree import ElementTree as ET
import json
import re

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.insider.ownership_xml import parse_original
from alpha_engine.insider.rules import FINANCING, OPEN, PRIVATE, senior_officer
from alpha_engine.insider.shadow import ARCHIVE_ROOT, retain


def inspect_original(row, body):
    filing,owners,footnotes,transactions = parse_original(body,row["accession"])
    matches = [t for t in transactions if not t["derivative"] and t["code"]=="P"
               and str(t["transaction_date"])==row["transaction_date"]
               and t["shares"]==Decimal(row["shares"]) and t["price"] is not None
               and abs(t["price"]-Decimal(row["price"]))<=Decimal("0.005")
               and t["security_title"]==row["security_title"]]
    tx = matches[0] if len(matches)==1 else None
    title = next((o[3] for o in owners if o[0]==row["owner_cik"]),None)
    linked = tx["evidence"] if tx else ""
    all_text = " ".join([*footnotes.values(),filing["remarks"] or ""])
    return {"matching_original_rows":len(matches),"issuer_cik_matches":filing["issuer_cik"]==row["issuer_cik"],
            "reported_ticker_original":filing["ticker"],"owner_ciks":[o[0] for o in owners],
            "filing_date":filing["filing_date"],"sec_acceptance_at":filing["acceptance_at"],
            "dissemination_clock_verified":False,"officer_title_original":title,
            "senior_reported_role":senior_officer(title),"line_linked_footnotes":tx["refs"] if tx else [],
            "linked_open_market_language":bool(re.search(OPEN,linked,re.I)),
            "linked_private_or_financing_language":bool(re.search(PRIVATE+"|"+FINANCING,linked,re.I)),
            "filing_open_market_language":bool(re.search(OPEN,all_text,re.I)),
            "status":"compared"}


def review(settings, output):
    start = perf_counter()
    plan = json.loads((output/"source_plan.json").read_bytes())
    root = settings.data_dir/"raw/sec_insider_phase4b_review"
    root.mkdir(parents=True,exist_ok=True)
    budget = RequestBudget(settings.sec_requests_per_second,len(plan))
    client = HttpClient("sec_insider_phase4b_review",sec_contact(".env"),HttpSettings(attempts=1,timeout=15),
                        budget,DiskCache(root,0,budget),max_bytes=2*1024**2)
    results = []
    for row in plan:
        accession = row["accession"]
        url = f"{ARCHIVE_ROOT}edgar/data/{row['issuer_cik']}/{accession.replace('-','')}/{accession}.txt"
        record = {**row,"url":url}
        if budget.halted:
            results.append({**record,"status":"skipped_after_provider_stop"})
            continue
        try:
            body, source = client.get(url)
            file = retain(root,body,source.payload_sha256)
            results.append({**record,**inspect_original(row,body),"sha256":source.payload_sha256,
                            "archive_file":str(file),"retrieved_at":source.retrieved_at})
        except ProviderError as error:
            results.append({**record,"status":error.code})
        except (ValueError,ET.ParseError,TypeError):
            results.append({**record,"status":"source_or_line_parse_error"})
    return {"fixed_sample_size":len(plan),"numeric_outcomes_projected":False,
            "cases":results,"network":asdict(budget.counters),"runtime_seconds":round(perf_counter()-start,3),
            "peak_rss_bytes":peak_rss_bytes(),"cost_usd":0}
