"""Compare selected Notes cover triplets to complete original EDGAR filing covers."""
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
import gzip
import re

from alpha_engine.config import HttpSettings, load_settings
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.features.sec_cover_archive import NOTES_VENUES, load
from alpha_engine.insider.prospective_market import CoverPage
from alpha_engine.insider.shadow import retain

CASES = ("0001020859-20-000064", "0000016918-20-000173", "0001652044-20-000032",
         "0001564590-20-038975", "0001326801-20-000076")
ORIGINAL_VENUES = {**NOTES_VENUES, "NASDAQ STOCK MARKET LLC":"XNAS"}


def full_claims(body,cik):
    parsed = CoverPage()
    parsed.feed(body.decode("utf-8",errors="replace"))
    fields = {key:" ".join("".join(pieces).split()) for key,pieces in parsed.fields.items()}
    seen = {int(v) for (tag,_),v in fields.items() if tag=="dei:entitycentralindexkey" and v.isdecimal()}
    if seen!={cik}:
        return set()
    result=set()
    for (tag,ctx),title in fields.items():
        if tag!="dei:security12btitle":
            continue
        ticker=fields.get(("dei:tradingsymbol",ctx))
        venue=fields.get(("dei:securityexchangename",ctx),"").upper()
        if ticker and venue:
            result.add((ticker,ORIGINAL_VENUES.get(venue,venue), " ".join(title.lower().split())))
    return result


def compare_claims(body, cik, expected):
    actual = full_claims(body,cik)
    pairs = lambda claims: {(ticker,venue) for ticker,venue,_ in claims}
    return {"matched_symbol_venue":len(pairs(actual)&pairs(expected)),
            "original_symbol_venue":len(pairs(actual)),"notes_symbol_venue":len(pairs(expected)),
            "exact_normalized_triplets":len(actual&expected)}


def run():
    s=load_settings(Path("config/settings.yaml"))
    out=s.data_dir/"reports/phase5d"
    report=out/"original_cover_controls.json"
    root=s.data_dir/"raw/phase5d_cover_originals"
    root.mkdir(parents=True,exist_ok=True)
    notes=defaultdict(set)
    ciks={}
    for row in load(out/"sec_notes_2020q3.json")["observations"]:
        if row["accession"] in CASES:
            notes[row["accession"]].add((row["symbol"],row["venue"]," ".join(row["raw_title"].lower().split())))
            ciks[row["accession"]]=row["issuer_cik"]
    if report.is_file():
        prior=load(report)
        for row in prior["checks"]:
            if "file" not in row:
                continue
            with gzip.open(root/row["file"],"rb") as payload:
                body=payload.read(10*1024**2+1)
            if len(body)>10*1024**2 or sha256(body).hexdigest()!=row["sha256"]:
                raise ValueError("Retained EDGAR cover is invalid")
            acc=row["accession"]
            row.update(compare_claims(body,ciks[acc],notes[acc]))
        save_json(report,prior)
        return
    with Store(s.data_dir,s.batch_size,resources=s.storage,read_only=True) as st:
        requested=st.query("SELECT accession,cik,document_url FROM filings WHERE provider='sec' AND accession IN (SELECT unnest(?::VARCHAR[]))",
                           [list(CASES)])
    budget=RequestBudget(1,len(CASES))
    http=HttpClient("sec_cover_reconciliation",sec_contact(".env"),HttpSettings(timeout=20,attempts=1),
                    budget,DiskCache(root,0,budget),max_bytes=10*1024**2)
    checks=[]
    for row in requested:
        acc,cik,url=(row[k] for k in ("accession","cik","document_url"))
        parsed=urlsplit(url)
        if (parsed.scheme,parsed.netloc)!=("https","www.sec.gov") or not re.fullmatch(
            fr"/Archives/edgar/data/{cik}/{acc.replace('-','')}/[A-Za-z0-9_.-]+\.html?",parsed.path):
            raise ValueError("Unexpected EDGAR primary-document URL")
        try:
            raw,source=http.get(url)
            checks.append({"accession":acc,"source_url":url,"file":retain(root,raw,source.payload_sha256).name,
                           "sha256":source.payload_sha256,**compare_claims(raw,cik,notes[acc])})
        except ProviderError as error:
            checks.append({"accession":acc,"status":error.code})
            if error.stop:
                break
    save_json(report,{"network":asdict(budget.counters),"checks":checks})


if __name__=="__main__":
    run()
