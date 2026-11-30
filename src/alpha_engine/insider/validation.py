"""Bounded comparisons against original SEC submissions and official index format."""
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree as ET
from hashlib import sha256
import gzip

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.insider.ledger import database
from alpha_engine.insider.ownership_xml import ingest_live, parse_original, source_comparison
from alpha_engine.insider.rules import NY
from alpha_engine.insider.shadow import ARCHIVE_ROOT, daily_index_rows, previous_sec_date, retain

SAMPLE = (("315090","0000899243-22-026238"),("315090","0000899243-22-026302"),("320193","0000320193-22-000078"))


def check(settings,path):
    root = settings.data_dir/"raw/sec_insider_validation"
    root.mkdir(parents=True,exist_ok=True)
    budget = RequestBudget(settings.sec_requests_per_second,len(SAMPLE)+1)
    client = HttpClient("sec_insider_validation",sec_contact(".env"),HttpSettings(attempts=1,timeout=15),
                        budget,DiskCache(root,0,budget),max_bytes=5*1024**2)
    started = perf_counter()
    results = []
    with database(path,settings.storage,read_only=True) as db:
        for cik,accession in SAMPLE:
            url = f"{ARCHIVE_ROOT}edgar/data/{cik}/{accession.replace('-','')}/{accession}.txt"
            try:
                payload,source = client.get(url)
                filing,owners,footnotes,txs = parse_original(payload,accession)
                saved = retain(root,payload,source.payload_sha256)
                result = source_comparison(db,accession,filing,owners,footnotes,txs)
                results.append({**result,"url":url,"sha256":source.payload_sha256,"file":str(saved),
                                "retrieved_at":source.retrieved_at,"status":"compared"})
            except ProviderError as error:
                results.append({"accession":accession,"status":error.code})
            except (ValueError,ET.ParseError):
                results.append({"accession":accession,"status":"parse_or_comparison_error"})
    today = datetime.now(NY).date()
    day = previous_sec_date(today)
    url = f"{ARCHIVE_ROOT}edgar/daily-index/{day.year}/QTR{(day.month-1)//3+1}/master.{day:%Y%m%d}.idx"
    index = {}
    if not budget.halted:
        try:
            payload,source = client.get(url)
            saved = retain(root,payload,source.payload_sha256)
            index = {"url":url,"sha256":source.payload_sha256,"file":str(saved),"status":"observed"}
            try:
                index["parsed_ownership_rows"] = len(daily_index_rows(payload))
            except ValueError:
                index["status"] = "parser_review_required"
                index["header_lines"] = payload.decode("latin-1").splitlines()[:12]
        except ProviderError as error:
            index = {"status":error.code}
    return {"filing_samples":results,"index_format":index,"requests":asdict(budget.counters),
            "runtime_seconds":round(perf_counter()-started,4),"peak_rss_bytes":peak_rss_bytes()}


def reconcile_saved(settings,path,receipt):
    started = perf_counter()
    cases = []
    with database(path,settings.storage) as db:
        for row in receipt["filing_samples"]:
            with gzip.open(row["file"],"rb") as handle:
                raw = handle.read()
            if sha256(raw).hexdigest()!=row["sha256"]:
                raise ValueError("Original historical receipt checksum mismatch")
            parsed = parse_original(raw,row["accession"])
            result = source_comparison(db,row["accession"],*parsed)
            sid,_ = ingest_live(db,*parsed,sha=row["sha256"],path=row["file"],url=row["url"],
                                seen=datetime.fromisoformat(row["retrieved_at"]),kind="historical_original")
            cases.append({**result,"source_id":sid})
    index = receipt["index_format"]
    with gzip.open(index["file"],"rb") as handle:
        raw = handle.read()
    if sha256(raw).hexdigest()!=index["sha256"]:
        raise ValueError("Original EDGAR index receipt checksum mismatch")
    return {"filing_samples":cases,"prior_index_ownership_rows":len(daily_index_rows(raw)),
            "historical_originals_have_no_live_first_seen":True,"provider_requests":0,
            "runtime_seconds":round(perf_counter()-started,4),"peak_rss_bytes":peak_rss_bytes()}
