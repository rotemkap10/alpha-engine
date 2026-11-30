"""Freeze historical MD&A inputs, capture bounded originals, and test coverage."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from itertools import batched, groupby
from pathlib import Path
from threading import local
from time import perf_counter
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo
import fcntl
import gzip
import json
import re
import shutil

import pyarrow.parquet as pq

from alpha_engine.config import HttpSettings, load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.features.ownership_archive import digest_file
from alpha_engine.features.phase6b_text import local_receipts
from alpha_engine.features.phase9_price import registry_hash
from alpha_engine.features.research_benchmark import disjoint_count
from alpha_engine.features.research_universe import DEVELOPMENT, LOCK, grid
from alpha_engine.features.return_labels import plan_window
from alpha_engine.insider.shadow import retain

NY = ZoneInfo("America/New_York")
LIMIT = 1200
STORAGE_LIMIT = 750_000_000
MAX_BYTES = 9 * 1024**2


def frozen(path, value):
    plain = json.loads(json.dumps(value, default=str))
    if path.exists() and json.loads(path.read_text()) != plain:
        raise ValueError(f"Frozen receipt changed: {path.name}")
    if not path.exists():
        save_json(path, plain)


def filing_index(store, ciks):
    return store.query("""
        SELECT cik, accession, form, filed_date, period_end, acceptance_at, document_url
        FROM filings WHERE provider='sec' AND cik IN (SELECT unnest(?::BIGINT[]))
          AND filed_date>=DATE '2018-01-01' AND filed_date<? AND period_end<filed_date
          AND acceptance_at IS NOT NULL AND acceptance_at<? AND document_url IS NOT NULL
          AND form IN ('10-K', '10-Q')
        ORDER BY cik, acceptance_at, accession
    """, [sorted(ciks), LOCK, datetime.combine(LOCK, datetime.min.time(), NY)])


def monthly_pairs(rows, metadata, calendar):
    filings = {cik: list(group) for cik, group in groupby(metadata, key=lambda r: r["cik"])}
    acceptances = {cik: [r["acceptance_at"] for r in rows] for cik, rows in filings.items()}
    assignments = []
    days, _, positions = calendar
    for row in rows:
        if not row["momentum_formation_supported"] or row["raw_252_21_price_momentum"] is None:
            continue
        d = row["decision_session"]
        window = plan_window(calendar, d, 60)
        if not window.mature:
            continue
        cutoff = datetime.combine(days[positions[d]-1], datetime.min.time(), NY)
        y = filings.get(row["cik"], [])
        index = bisect_left(acceptances.get(row["cik"], []), cutoff)
        latest = y[index-1] if index else None
        if latest is None or not 0 <= (cutoff.date()-latest["acceptance_at"].astimezone(NY).date()).days <= 120:
            pair = None
        else:
            candidates = [f for f in y[:index-1] if f["form"] == latest["form"] and
                          350 <= (latest["period_end"]-f["period_end"]).days <= 380 and
                          f["acceptance_at"] < latest["acceptance_at"]]
            prior = min(candidates, key=lambda f: (abs((latest["period_end"]-f["period_end"]).days-365),
                                                    f["acceptance_at"], f["accession"])) if candidates else None
            pair = [prior["accession"], latest["accession"]] if prior else None
        assignments.append({**row, "pair": pair, "cutoff": cutoff, "freshest": latest["accession"] if latest else None,
                            "entry": window.entry, "exit": window.exit, "maturity": window.maturity})
    return assignments


def choose_pairs(rows, receipts, calendar):
    """Prioritize underrepresented eligible dates; price presence only informs collection."""
    months = sorted({r["decision_session"] for r in rows})
    disjoint = set()
    previous = None
    for day in months:
        w = plan_window(calendar, day, 60)
        if previous is None or w.entry > previous:
            previous = w.exit
            disjoint.add(day)
    by_pair = defaultdict(set)
    for row in rows:
        if row["path_60"] and row["pair"]:
            by_pair[tuple(row["pair"])].add(row["decision_session"])
    already = set(receipts)
    counts = Counter()
    todo = []
    for pair, dates in sorted(by_pair.items()):
        if set(pair) <= already:
            counts.update(dates)
        else:
            todo.append((pair, tuple(sorted(dates)), sha256(("phase9.text:"+pair[1]).encode()).hexdigest()))
    chronological = dict(zip(months, range(len(months))))
    bands = ((15, 45), (42, 100), (70, 150))
    chosen = []
    wanted = {}
    target_breaks = []
    for background, core in bands:
        active = [v for v in todo if v[0] not in wanted]
        while active and len(chosen) < LIMIT:
            options = []
            for i, (pair, dates, order) in enumerate(active):
                missing = sum(a not in already for a in pair)
                if len(chosen)+missing > LIMIT:
                    continue
                benefit = sum((2.0 if day in disjoint else 1.0) *
                              max(0.0, 1 - counts[day]/(core if day in disjoint else background)) for day in dates)
                if benefit > 0 or not missing:
                    options.append((-(benefit/max(missing, 0.5)), order, i))
            if not options:
                break
            _, _, index = min(options)
            pair, dates, _ = active.pop(index)
            for item in pair:
                if item not in already:
                    already.add(item)
                    chosen.append(item)
            wanted[pair] = dates
            counts.update(dates)
        target_breaks.append(len(chosen))
    for pair, dates in by_pair.items():
        if set(pair) <= already and pair not in wanted and not set(pair)<=set(receipts):
            counts.update(dates)
    return chosen, counts, sorted(disjoint, key=chronological.get), target_breaks


def plan(settings, reports):
    clock = perf_counter()
    data = settings.data_dir
    matrix = data/"reports/phase5d/development_features_3000.parquet"
    columns = ["cik", "security_id", "decision_session", "decision_at", "path_60",
               "momentum_formation_supported", "raw_252_21_price_momentum",
               "vendor_daily_median_dollar_volume_20"]
    rows = pq.read_table(matrix, columns=columns, use_threads=False).to_pylist()
    if any(r["decision_session"] >= LOCK for r in rows):
        raise ValueError("Holdout in historical predictor matrix")
    calendar = grid(DEVELOPMENT-timedelta(days=15), LOCK)
    with Store(data, settings.batch_size, resources=settings.storage, read_only=True) as store:
        metadata = filing_index(store, {r["cik"] for r in rows})
    assignments = monthly_pairs(rows, metadata, calendar)
    local = local_receipts(data/"reports")
    planned, capacity, anchors, milestones = choose_pairs(assignments, local, calendar)
    allowed = set(planned)
    present = set(local)
    lookup = {r["accession"]: r for r in metadata}
    by_day = defaultdict(Counter)
    relevant = set()
    for row in assignments:
        d = row["decision_session"]
        dct = by_day[d]
        dct["momentum_formation"] += 1
        dct["momentum_and_path"] += row["path_60"]
        if row["pair"]:
            basis = set(row["pair"])
            relevant.update(basis)
            dct["metadata_pair"] += 1
            dct["metadata_pair_and_path"] += row["path_60"]
            dct["both_retained"] += basis <= present
            dct["both_retained_and_path"] += basis <= present and row["path_60"]
            dct["both_planned_or_retained_and_path"] += basis <= present | allowed and row["path_60"]
    value = {"matrix_sha256": digest_file(matrix), "registry_sha256": registry_hash(), "local_accessions": sorted(relevant & present),
             "local": {k:v for k,v in local.items() if k in relevant}, "all_monthly_decisions": len({r["decision_session"] for r in rows}),
             "plan": [lookup[k] for k in planned], "focus_dates": anchors, "planning_stage_request_counts": milestones,
             "monthly": {str(k): dict(v) for k,v in sorted(by_day.items())}, "metadata_accessions": len(relevant),
             "missing_original_accessions": len(relevant - present), "historical_price_outcomes_read": 0}
    frozen(reports/"text_plan.json", value)
    frozen(reports/"text_formation.json", {"assignments":assignments, "metadata": {a:lookup[a] for a in sorted(relevant)}})
    return {"requests_planned": len(planned), "existing_applicable_originals": len(relevant & present),
            "planned_dates_at_30_paths": sum(n>=30 for n in capacity.values()),
            "planned_dates_at_100_paths": sum(n>=100 for n in capacity.values()),
            "runtime_seconds": round(perf_counter()-clock, 3), "peak_rss_bytes":peak_rss_bytes()}


class DocumentBudget(RequestBudget):
    def __init__(self, rate, limit):
        super().__init__(rate,limit)
        self.worker = local()

    def before_request(self):
        super().before_request()
        self.worker.requested = True


def collect(settings, reports, raw):
    start = perf_counter()
    plan = json.loads((reports/"text_plan.json").read_text())
    if plan["registry_sha256"] != registry_hash():
        raise ValueError("Text registration changed")
    raw.mkdir(parents=True, exist_ok=True)
    ledger = reports/"text_capture.jsonl"
    if not ledger.exists():
        ledger.touch()
    past = {r["accession"]:r for line in ledger.read_text().splitlines() if line for r in [json.loads(line)]}
    receipt = reports/"text_acquisition.json"
    previous = json.loads(receipt.read_text()) if receipt.exists() else {}
    if previous and (len(past)==len(plan["plan"]) or previous.get("stop_reason") in
                     {"access_restricted","throttled","provider_backoff","persistent_limit"}):
        return previous
    budget = DocumentBudget(settings.sec_requests_per_second, max(1, LIMIT-len(past)))
    contact = sec_contact(".env")
    clients = local()
    disk = sum(p.stat().st_size for p in raw.glob("*.gz"))

    def download(doc):
        accession = doc["accession"]
        url = urlsplit(doc["document_url"])
        match = re.fullmatch(fr"/Archives/edgar/data/{doc['cik']}/{accession.replace('-', '')}/[A-Za-z0-9._\-]+\.html?",
                             url.path)
        if (url.scheme, url.netloc) != ("https", "www.sec.gov") or not match or url.query or url.fragment:
            raise ValueError("Unexpected SEC original document URL")
        budget.worker.requested = False
        if not hasattr(clients,"http"):
            clients.http = HttpClient("phase9_sec_text", contact, HttpSettings(timeout=15,attempts=1),
                                      budget,DiskCache(raw,0,budget),max_bytes=MAX_BYTES)
        try:
            return doc, clients.http.get(url.geturl()), None
        except ProviderError as error:
            return doc, None, error.code if budget.worker.requested else None

    stop = None
    pending = [r for r in plan["plan"] if r["accession"] not in past]
    with ledger.open("a",buffering=1) as output, ThreadPoolExecutor(max_workers=4) as pool:
        for batch in batched(pending,8):
            if disk+len(batch)*(MAX_BYTES+4096)>STORAGE_LIMIT-25_000_000 or shutil.disk_usage(raw).free<8*1024**3:
                stop = "persistent_limit"
                break
            jobs = [pool.submit(download,doc) for doc in batch]
            for future in as_completed(jobs):
                doc, observed, error = future.result()
                if not observed:
                    if error:
                        result = {**doc,"status":error,"transferred_bytes":MAX_BYTES+1 if error=="payload_too_large" else 0}
                        output.write(json.dumps(result,default=str)+"\n")
                        past[doc["accession"]] = result
                    continue
                body, source = observed
                file = raw/(source.payload_sha256+".gz")
                exists = file.exists()
                file = retain(raw,body,source.payload_sha256)
                new_bytes = 0 if exists else file.stat().st_size
                disk += new_bytes
                result = {**doc,"status":"observed","payload_sha256":source.payload_sha256,
                          "retrieved_at":source.retrieved_at,"file":file.name,"compressed_bytes":new_bytes,
                          "transferred_bytes":len(body)}
                output.write(json.dumps(result,default=str)+"\n")
                past[doc["accession"]] = result
            if budget.halted:
                stop = budget.halted.code
                break
    result = {"total_requests_attempted":len(past), "documents_observed":sum(r["status"]=="observed" for r in past.values()),
              "status_counts":dict(Counter(r["status"] for r in past.values())), "network_this_run":asdict(budget.counters),
              "successful_transfer_bytes":sum(r["transferred_bytes"] for r in past.values() if r["status"]=="observed"),
              "known_bytes_delivered_including_oversize":sum(r["transferred_bytes"] or
                   (MAX_BYTES+1 if r["status"]=="payload_too_large" else 0) for r in past.values()),
              "persistent_raw_bytes":disk, "stop_reason":stop,
              "runtime_seconds":round(perf_counter()-start,3), "peak_rss_bytes":peak_rss_bytes()}
    save_json(receipt,result)
    return result


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("step", choices=("plan", "collect", "audit", "evaluate"))
    step = args.parse_args().step
    settings = load_settings(Path("config/settings.yaml"))
    reports = settings.data_dir/"reports/phase9"
    reports.mkdir(parents=True,exist_ok=True)
    raw = settings.data_dir/"raw/phase9_text"
    with (reports/"text.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if step == "plan":
            result = plan(settings,reports)
            save_json(reports/"text_plan_resources.json",result)
        elif step == "collect":
            result = collect(settings,reports,raw)
        else:
            from alpha_engine.features import phase9_text
            result = getattr(phase9_text,step)(settings,reports,raw)
    print(json.dumps(result,default=str,indent=2))


if __name__ == "__main__":
    main()
