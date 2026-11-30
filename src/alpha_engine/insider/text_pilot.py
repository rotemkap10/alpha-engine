"""Source receipts and prepared like-period inputs for the bounded SEC text pilot."""
from dataclasses import asdict
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit
import gzip
import json
import re

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.data.storage import Store
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.insider.operations import publish
from alpha_engine.insider.shadow import retain

PILOT = Path("config/phase4d_text_pilot_v1.json")
LOCK = date(2023,1,1)
MAX_BYTES = 9*1024**2


def snapshot(settings, output, *, plan_path=PILOT, seed_receipts=None):
    started = perf_counter()
    root = settings.data_dir/"raw/phase4d_text"
    root.mkdir(parents=True,exist_ok=True)
    raw_plan = plan_path.read_bytes()
    plan = json.loads(raw_plan)
    accessions = sorted({acc for p in plan["pairs"] for acc in p["accessions"]})
    scope = plan.get("scope","historical_document_pilot")
    if scope not in {"historical_document_pilot","prospective_text_research"}:
        raise ValueError("Unsupported text collection scope")
    if len(accessions)>(4 if scope=="prospective_text_research" else 45):
        raise ValueError("Text acquisition exceeds the bounded pilot")
    receipt_file = output/"text_sources.json"
    previous = json.loads(receipt_file.read_bytes()) if receipt_file.is_file() else {}
    plan_digest = sha256(raw_plan).hexdigest()
    if previous and previous["plan_sha256"]!=plan_digest:
        raise ValueError("The bounded text acquisition plan changed")
    at = datetime.now(UTC)
    upper = LOCK if scope=="historical_document_pilot" else at.date()
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as st:
        rows = st.query("""SELECT cik,accession,form,filed_date,period_end,acceptance_at,document_url
          FROM filings WHERE accession IN (SELECT unnest(?::VARCHAR[])) AND provider='sec'
            AND filed_date<? AND period_end<? AND form IN ('10-K','10-Q')
            AND (? OR filed_date>=DATE '2023-01-01') AND acceptance_at<?
          ORDER BY accession""",[accessions,upper,upper,scope=="historical_document_pilot",at])
    if len(rows)!=len(accessions) or sorted(r["accession"] for r in rows)!=accessions:
        raise ValueError("Pilot accessions are absent, duplicated or beyond the lock")
    budget = RequestBudget(settings.sec_requests_per_second,len(rows))
    client = HttpClient("sec_text_pilot",sec_contact(".env"),HttpSettings(timeout=15,attempts=1),
                        budget,DiskCache(root,0,budget),max_bytes=MAX_BYTES)
    seed = json.loads(seed_receipts.read_bytes())["sources"] if seed_receipts and seed_receipts.is_file() else {}
    records = {**{key:r for key,r in seed.items() if key in accessions},**previous.get("sources",{})}
    def checkpoint(status):
        result = {"plan":plan,"plan_sha256":plan_digest,"sources":records,
                  "network":asdict(budget.counters),"runtime_seconds":round(perf_counter()-started,3),
                  "peak_rss_bytes":peak_rss_bytes(),"cost_usd":0,"status":status}
        publish(receipt_file,json.dumps(result,default=str,indent=2)+"\n")
        return result
    for r in rows:
        old = records.get(r["accession"],{})
        if old.get("status")=="observed":
            read_body(root,old)
            if any(str(old.get(k))!=str(r[k]) for k in ("accession","cik","form","period_end","document_url")):
                raise ValueError("Retained original receipt conflicts with indexed metadata")
            continue
        url = r["document_url"]
        parsed = urlsplit(url)
        accession = r["accession"].replace("-","")
        if (parsed.scheme,parsed.netloc)!=("https","www.sec.gov") or not re.fullmatch(
                fr"/Archives/edgar/data/{r['cik']}/{accession}/[A-Za-z0-9._\-]+\.html?",parsed.path):
            raise ValueError("Unexpected primary filing document")
        try:
            raw,src = client.get(url)
            file = retain(root,raw,src.payload_sha256)
            records[r["accession"]]={**r,"status":"observed","retrieved_at":src.retrieved_at,
                                     "payload_sha256":src.payload_sha256,"file":file.name}
        except ProviderError as error:
            records[r["accession"]]={**r,"status":error.code}
            if budget.halted:
                break
        checkpoint("in_progress")
    return checkpoint("provider_stopped" if budget.halted else "collection_finished")


def read_body(root, receipt):
    digest = receipt["payload_sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}",digest) or receipt["file"]!=digest+".gz":
        raise ValueError("Unexpected filing receipt digest")
    archive = receipt.get("archive","phase4d_text")
    if archive not in {"phase4d_text","phase4c_identity"}:
        raise ValueError("Invalid filing source archive")
    with gzip.open((root if archive=="phase4d_text" else root.parent/archive)/receipt["file"],"rb") as handle:
        raw = handle.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES or sha256(raw).hexdigest()!=digest:
        raise ValueError("Filing source hash mismatch")
    return raw


def run_comparisons(settings, output, *, plan_path=PILOT):
    """Validate each original, emit only text observations and append idempotent event pointers."""
    from alpha_engine.data.storage import stable_hash
    from alpha_engine.insider.ledger import database, transaction
    from alpha_engine.insider.text_compare import VERSION, compare, extract, passages, valid_pair
    from alpha_engine.insider.text_contract import SectionEvidence

    started = perf_counter()
    cutoff = datetime.now(UTC)
    receipt_file = output/"text_sources.json"
    capture = json.loads(receipt_file.read_bytes())
    if sha256(plan_path.read_bytes()).hexdigest()!=capture["plan_sha256"]:
        raise ValueError("Receipt plan hash mismatch")
    root = settings.data_dir/"raw/phase4d_text"
    scope = capture["plan"].get("scope","historical_document_pilot")
    figures, pairs, events = {},[],[]
    for pair in capture["plan"]["pairs"]:
        parsed = []
        for accession in pair["accessions"]:
            receipt = capture["sources"].get(accession,{})
            if receipt.get("status")!="observed":
                figures[accession] = {"source_status":receipt.get("status","unobserved")}
                continue
            record = {**receipt,"fiscal_slot":pair["fiscal_slot"]}
            tagged,sections = extract(read_body(root,record).decode("utf8",errors="replace"),record["form"])
            try:
                end = datetime.strptime(tagged.get("dei:documentperiodenddate","").title(),"%B %d, %Y").date()
            except ValueError:
                end = None
            matched = (tagged.get("dei:documentfiscalperiodfocus")==record["fiscal_slot"]
                       and tagged.get("dei:documenttype")==record["form"]
                       and end is not None and end.isoformat()==record["period_end"])
            if matched:
                parsed.append((record,sections))
            figures[accession] = {"form":record["form"],"period_end":record["period_end"],
                                  "receipt_clock":record["retrieved_at"],"verified_fiscal_tags_match":matched,
                                  "section_results":{k:{a:v[a] for a in ("status","token_count") if a in v}
                                                     for k,v in sections.items()}}
        if len(parsed)!=2 or not valid_pair(parsed[0][0],parsed[1][0],cutoff):
            pairs.append({"name":pair["name"],"status":"pair_not_admitted"})
            continue
        (earlier,left),(later,right) = parsed
        available = max(datetime.fromisoformat(r["retrieved_at"]) for r in (earlier,later))
        for name in ("md_and_a","risk_factors"):
            a,b = left[name],right[name]
            if a["status"]!="extracted" or b["status"]!="extracted":
                pairs.append({"name":pair["name"],"section":name,"status":"section_comparison_unavailable",
                              "earlier_status":a["status"],"later_status":b["status"]})
                continue
            before,after = a["blocks"],b["blocks"]
            result = compare(before,after)
            topics = passages(before,after,result["edits"])
            evidence = []
            for receipt,section in ((earlier,a),(later,b)):
                blocks = section["blocks"]
                obj = SectionEvidence(receipt["cik"],receipt["accession"],receipt["form"],name,
                    receipt["document_url"],receipt["payload_sha256"],datetime.fromisoformat(receipt["retrieved_at"]),
                    datetime.fromisoformat(receipt["acceptance_at"]) if receipt["acceptance_at"] else None,
                    "actual_sec_document_retrieval",tuple(f"utf8_decoded_chars:{q.start}:{q.end}" for q in blocks),
                    tuple(q.text for q in blocks),VERSION)
                summary = {k:v for k,v in asdict(obj).items() if k not in
                           {"normalized_blocks","original_fragment_pointers"}}
                summary["heading"] = asdict(section["heading"])
                summary["next_heading"] = asdict(section["next_heading"])
                summary["block_count"] = len(obj.normalized_blocks)
                evidence.append(summary)
            event_id = stable_hash([VERSION,earlier["accession"],later["accession"],name,
                                    earlier["payload_sha256"],later["payload_sha256"]])
            edits = [{"type":kind,"earlier":[[x.start,x.end] for x in before[i:j]],
                      "later":[[x.start,x.end] for x in after[l:r]]}
                     for kind,i,j,l,r in result.pop("edits")]
            details = {"sources":evidence,"metrics":result,"edited_source_character_spans":edits,"topics":topics,
                       "event_id":event_id,"name":pair["name"],"section":name,"status":"compared",
                       "observed_at":available,"collection_scope":scope,
                       "decision_eligible":False}
            pairs.append(details)
            events.append((event_id,earlier["cik"],earlier["accession"],later["accession"],name,available,
                           details["collection_scope"],VERSION,json.dumps(details,default=str)))
    new_events = 0
    ledger = settings.data_dir/"event_intelligence/insider.duckdb"
    if events:
        with database(ledger,settings.storage) as db, transaction(db):
            original = db.execute("SELECT count(*) FROM text_event_observations").fetchone()[0]
            db.executemany("INSERT INTO text_event_observations VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",events)
            new_events = db.execute("SELECT count(*) FROM text_event_observations").fetchone()[0]-original
    return {"version":VERSION,"source_plan_sha256":capture["plan_sha256"],"actual_analysis_clock":cutoff,
            "filings":figures,"comparisons":pairs,"new_ledger_observations":new_events,
            "historical_outcomes_read":False,"llm_calls":0,"cost_usd":0,
            "runtime_seconds":round(perf_counter()-started,3),"peak_rss_bytes":peak_rss_bytes()}
