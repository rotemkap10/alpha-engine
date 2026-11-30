"""Bounded earnings release evidence. All source projections are timing-only."""

from bisect import bisect_right
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from hashlib import file_digest, sha256
from html.parser import HTMLParser
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo
import json
import os
import re
import shlex

import pyarrow.parquet as pq

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.sec import require_contact
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.features.regimes import HOLDOUT_START, holdout_clock
from alpha_engine.features.source import grid

NY = ZoneInfo("America/New_York")
METADATA = ("cik", "period_end", "decision_session", "sec_acceptance_proxy_at", "event_accession")


class FilingHTML(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.cell = None
        self.row = None
        self.rows = []
        self.link = None
        self.text = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        if tag == "td":
            self.cell = []
            self.link = None
        if tag == "a" and self.cell is not None:
            self.link = dict(attrs).get("href")

    def handle_data(self, data):
        self.text.append(data)
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "td" and self.row is not None and self.cell is not None:
            self.row.append((" ".join(self.cell).strip(), self.link))
            self.cell = None
        if tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None


def sec_contact(dotenv):
    values = []
    if "SEC_USER_AGENT" in os.environ:
        values = [os.environ["SEC_USER_AGENT"]]
    elif Path(dotenv).is_file():
        for line in Path(dotenv).read_text().splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and key.strip() == "SEC_USER_AGENT":
                values = shlex.split(value, comments=True)
                break
    if len(values) != 1:
        raise ProviderError("missing_sec_contact", "The local SEC contact is missing or invalid", stop=True)
    require_contact(values[0])
    return values[0]


def exhibit_url(index_url, html):
    candidates = []
    for row in html.rows:
        if len(row) < 4:
            continue
        doc_type = row[3][0].upper()
        href = row[2][1]
        if not href or not re.fullmatch(r"EX-99(?:\.[0-9]{1,3})?", doc_type):
            continue
        dest = urljoin(index_url, href)
        path = urlsplit(dest)
        parent = urlsplit(index_url).path.rsplit("/",1)[0]+"/"
        if path.scheme != "https" or path.netloc != "www.sec.gov" or not path.path.startswith(parent):
            continue
        descriptor = row[1][0].lower()
        priority = (not any(x in descriptor for x in ("earnings release", "press release", "results")),
                    doc_type not in ("EX-99.1", "EX-99"), doc_type)
        candidates.append((priority, dest))
    return min(candidates)[1] if candidates else None


def retain_sec(client, url, root):
    raw, source = client.get(url)
    dest = root / f"{source.payload_sha256}.html"
    if dest.is_file():
        if sha256(dest.read_bytes()).hexdigest() != source.payload_sha256:
            raise ValueError("Existing SEC filename has a content mismatch")
    else:
        with dest.open("xb") as handle:
            handle.write(raw)
    return FilingHTML(raw.decode("utf-8", errors="replace")), {**asdict(source), "file": f"payloads/{dest.name}"}


def read_sec_exhibit(client, archive_accession, cik, quarter, event_day, root):
    index = f"https://www.sec.gov/Archives/edgar/data/{cik}/{archive_accession.replace('-','')}/{archive_accession}-index.html"
    doc, index_source = retain_sec(client, index, root)
    url = exhibit_url(index, doc)
    if not url:
        return {"index": index_source, "matched": False, "reason": "no_exhibit_99_link"}
    exhibit, source = retain_sec(client, url, root)
    text = re.sub(r"\s+", " ", " ".join(exhibit.text))
    def has_day(day):
        return bool(re.search(fr"{day.strftime('%B')}\.?\s+0?{day.day}(?:,)?\s+{day.year}", text, re.I) or
                    re.search(fr"{day.strftime('%b')}\.?\s+0?{day.day}(?:,)?\s+{day.year}", text, re.I))
    match = has_day(quarter) and has_day(event_day)
    return {"index": index_source, "exhibit": source, "matched": match,
            "quarter_end_text_matched": has_day(quarter), "release_date_text_matched": has_day(event_day)}


def eligible_decision(at, days, opens):
    if at is None:
        return None
    if at.tzinfo is None or at >= holdout_clock(HOLDOUT_START):
        raise ValueError("Release clock must be timezone-aware and pre-holdout")
    j = bisect_right(opens[:-1], at)
    return days[j+1] if j < len(days)-1 else None


def stats(values):
    values = sorted(values)
    return {"n": len(values), "min": values[0] if values else None,
            "median": median(values) if values else None, "max": values[-1] if values else None}


def frozen_clock_evidence(data_dir):
    root = Path(data_dir) / "reports"
    manifest = json.loads((root/"phase3a_frozen_v1.manifest.json").read_bytes())
    if manifest["holdout_labels_enabled"] is not False or manifest["protocol"]["holdout_start"] != HOLDOUT_START.isoformat():
        raise ValueError("Invalid existing earnings artifact")
    with (root/"phase3a_frozen_v1.parquet").open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != manifest["dataset_sha256"]:
            raise ValueError("Existing earnings artifact checksum mismatch")
        handle.seek(0)
        rows = pq.ParquetFile(handle).read(columns=list(METADATA), use_threads=False).to_pylist()
    if any(row["decision_session"] >= HOLDOUT_START for row in rows):
        raise ValueError("Existing earnings artifact includes a holdout event")
    return {(r["cik"], r["period_end"]): r for r in rows}


def filing_metadata(store, case, release, period):
    return store.query("""
        SELECT accession,form,period_end,acceptance_at,acceptance_raw,document_url,payload_sha256
        FROM filings WHERE provider='sec' AND cik=? AND acceptance_at<?
        AND ((form IN ('10-K','10-Q') AND period_end=?)
          OR (form='8-K' AND regexp_matches(items,'(^|[^0-9])2[.]02([^0-9]|$)') AND filed_date BETWEEN ? AND ?))
        ORDER BY acceptance_at,accession
    """, [case["cik"], holdout_clock(HOLDOUT_START), period, release-timedelta(days=1), release+timedelta(days=4)])


def timing_row(case, public, candidates, frozen, days, opens):
    day, period = map(date.fromisoformat, (case["release_date"], case["period_end"]))
    at = datetime.fromisoformat(public["time"]) if public["time"] else None
    if day >= HOLDOUT_START or day < date(2020,1,1) or period > day:
        raise ValueError("Earnings pilot outside fixed development scope")
    if at is not None and (at.utcoffset() is None or at.astimezone(NY).date() != day or public["precision"] != "minute"):
        raise ValueError("Inconsistent public timing evidence")
    scheduled = [x for x in candidates if x["form"] in ("10-Q","10-K")]
    item = [x for x in candidates if x["form"] == "8-K"]
    public_decision = eligible_decision(at+timedelta(minutes=1) if at else None, days, opens)
    return {**case, "public_release_evidence": public, "public_release_at_utc":at.astimezone(UTC) if at else None,
            "public_release_decision_session":public_decision, "item_2_02_filing":item[0] if len(item)==1 else None,
            "periodic_filing":scheduled[0] if scheduled else None, "item_2_02_candidate_count":len(item),
            "existing_research_event":frozen,
            "item_2_02_decision_session":eligible_decision(item[0]["acceptance_at"],days,opens) if len(item)==1 else None,
            "periodic_decision_session":eligible_decision(scheduled[0]["acceptance_at"],days,opens) if scheduled else None,
            "precise_earliest_dissemination_verified":False}


def run_timing(store, data_dir, spec_file, evidence_file, output, *, fetch_sec=False):
    if not store.read_only:
        raise ValueError("Timing pilot requires read-only source data")
    started = perf_counter()
    spec, public = (json.loads(Path(p).read_text()) for p in (spec_file, evidence_file))
    if spec["holdout_boundary_exclusive"] != HOLDOUT_START.isoformat():
        raise ValueError("Unexpected earnings pilot holdout boundary")
    output = Path(output)
    output.mkdir(parents=True)
    days, opens, index = grid(date(2020,1,1), HOLDOUT_START)
    timing = frozen_clock_evidence(data_dir)
    budget = RequestBudget(1, spec["sec_max_requests"])
    payloads = output / "payloads"
    client = None
    if fetch_sec:
        payloads.mkdir()
        client = HttpClient("sec_exhibit_pilot", sec_contact(".env"), HttpSettings(attempts=1, timeout=15),
                            budget, DiskCache(payloads, 0, budget), max_bytes=6*1024*1024)
    rows = []
    for case in spec["earnings"]:
        day, period = map(date.fromisoformat, (case["release_date"], case["period_end"]))
        row = timing_row(case, public[case["ticker"]], filing_metadata(store, case, day, period),
                         timing.get((case["cik"], period)), days, opens)
        exhibit = {"status":"not_requested"}
        if client and row["item_2_02_filing"]:
            if budget.halted:
                exhibit = {"status":"skipped_after_sec_stop"}
            else:
                try:
                    exhibit = read_sec_exhibit(client, row["item_2_02_filing"]["accession"], case["cik"], period, day, payloads)
                except ProviderError as error:
                    exhibit = {"status":"provider_error","code":error.code,"detail":str(error)}
        row["exhibit_99_evidence"] = exhibit
        anchor = row["public_release_at_utc"]
        row["lags_minutes_after_public_clock"] = {}
        if anchor:
            for label in ("item_2_02_filing","periodic_filing","existing_research_event"):
                evidence = row[label]
                if evidence:
                    accepted = evidence.get("acceptance_at") or evidence["sec_acceptance_proxy_at"]
                    row["lags_minutes_after_public_clock"][label] = (accepted-anchor).total_seconds()/60
        row["periodic_after_item_2_02_hours"] = ((row["periodic_filing"]["acceptance_at"]-
                                                   row["item_2_02_filing"]["acceptance_at"]).total_seconds()/3600
                                                  if row["periodic_filing"] and row["item_2_02_filing"] else None)
        old, observed = row["existing_research_event"], row["public_release_decision_session"]
        row["research_decision_delay_sessions"] = index[old["decision_session"]]-index[observed] if observed and old else None
        rows.append(row)
    result = {"spec":spec["version"], "cases":rows, "attempted_sample_size":len(rows),
              "minute_observations":sum(bool(r["public_release_at_utc"]) for r in rows),
              "existing_research_events":sum(bool(r["existing_research_event"]) for r in rows),
              "matching_item_2_02_metadata_candidates":sum(r["item_2_02_candidate_count"]==1 for r in rows),
              "verified_exhibit_date_matches":sum(r["exhibit_99_evidence"].get("matched",False) for r in rows),
              "public_clock_minutes_to_filings":{label:stats([r["lags_minutes_after_public_clock"][label]
                      for r in rows if label in r["lags_minutes_after_public_clock"]])
                      for label in ("item_2_02_filing","periodic_filing","existing_research_event")},
              "hours_periodic_after_item_2_02":stats([r["periodic_after_item_2_02_hours"] for r in rows
                                                     if r["periodic_after_item_2_02_hours"] is not None]),
              "research_decision_delay_sessions":stats([r["research_decision_delay_sessions"] for r in rows
                                                       if r["research_decision_delay_sessions"] is not None]),
              "outcome_columns_read":[], "accepted_event_clocks_promoted":0, "sec_requests":asdict(budget.counters),
              "runtime_seconds":round(perf_counter()-started,4),"peak_rss_bytes":peak_rss_bytes(),"cost_usd":0}
    (output/"report.json").write_text(json.dumps(result,default=str,indent=2)+"\n")
    return {k:v for k,v in result.items() if k!="cases"}
