"""Prespecified outcome-blind sample and SEC Exhibit 99 archive validation."""

from collections import Counter, defaultdict, deque
from dataclasses import asdict
from datetime import date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation
from hashlib import file_digest, sha256
from html.parser import HTMLParser
from pathlib import Path
from time import perf_counter
import json
import re

import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.features.earnings_pilot import NY, FilingHTML, exhibit_url, retain_sec, sec_contact
from alpha_engine.features.regimes import HOLDOUT_START, holdout_clock

REGISTRATION = Path("config/phase3d_pead_v1.json")
PUBLIC_EVIDENCE = Path("config/phase3d_public_evidence_v1.json")
CLOCKS = ("event_id", "cik", "security_id", "ticker", "event_accession", "period_end",
          "fiscal_year", "fiscal_quarter", "decision_session", "decision_at", "sec_acceptance_proxy_at")
MONTH_DAY = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+\d{1,2}\b", re.I
)


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write_json(path, data):
    with Path(path).open("x") as handle:
        json.dump(data, handle, default=str, indent=2)
        handle.write("\n")


def read_registration():
    policy = json.loads(REGISTRATION.read_bytes())
    if date.fromisoformat(policy["holdout_start"]) != HOLDOUT_START:
        raise ValueError("The January 2023 holdout must remain locked")
    return policy


def frozen_source(data_dir):
    root = data_dir / "reports"
    registration = json.loads(Path("src/alpha_engine/features/phase3b_linear_v1.json").read_bytes())
    manifest = root / registration["manifest_name"]
    parquet = root / registration["dataset_name"]
    if any(digest(path) != registration[key] for path, key in
           ((manifest, "manifest_sha256"), (parquet, "dataset_sha256"))):
        raise ValueError("Frozen research artifact failed checksum verification")
    return parquet


def balanced_sample(rows, quota, salt):
    """Interleave lag and past-assets strata while keeping one event per issuer."""
    cells = defaultdict(lambda: defaultdict(deque))
    rows.sort(key=lambda r: sha256(f"{salt}:{r['event_id']}".encode()).digest())
    for row in rows:
        lag = row["metadata_lag_days"]
        timing = "missing" if lag is None else "separated" if lag >= 2 else "near"
        assets = row["prior_assets"]
        size = "unknown" if assets is None else "under_2b" if assets < 2_000_000_000 else "at_least_2b"
        row.update(selection_timing_stratum=timing, selection_size_stratum=size)
        cells[row["decision_session"].year, row["periodic_form"]][timing, size].append(row)
    sample, seen = [], set()
    for cell in sorted(cells):
        groups = sorted(cells[cell].items())
        taken = 0
        while taken < quota and any(group for _, group in groups):
            for _, group in groups:
                while group and group[0]["cik"] in seen:
                    group.popleft()
                if group and taken < quota:
                    row = group.popleft()
                    seen.add(row["cik"])
                    sample.append(row)
                    taken += 1
    return sample


def select_events(store, data_dir, policy):
    if not store.read_only:
        raise ValueError("PEAD requires a read-only store")
    frozen = pq.ParquetFile(frozen_source(data_dir)).read(columns=list(CLOCKS), use_threads=False)
    decisions = frozen["decision_session"].to_pylist()
    if any(day >= HOLDOUT_START for day in decisions):
        raise ValueError("Unexpected holdout event in frozen metadata")
    store.db.register("pead_frozen_clock_projection", frozen)
    boundary = holdout_clock(HOLDOUT_START)
    rows = store.query("""
        WITH baseline AS (
          SELECT f.*, p.form AS periodic_form, p.acceptance_at AS periodic_acceptance_at,
                 p.document_url AS periodic_document_url, p.payload_sha256 AS periodic_payload_sha256
          FROM pead_frozen_clock_projection f JOIN filings p
            ON p.provider='sec' AND p.cik=f.cik AND p.accession=f.event_accession
          WHERE decision_session>=? AND decision_session<? AND p.acceptance_at<? AND p.form IN ('10-Q','10-K')
        ), releases AS (
          SELECT b.event_id, x.accession, x.acceptance_at, x.filed_date, x.document_url,
                 x.source_url, x.payload_sha256, x.retrieved_at, x.items,
                 row_number() OVER (PARTITION BY b.event_id ORDER BY
                     abs(epoch(x.acceptance_at-b.periodic_acceptance_at)), x.acceptance_at, x.accession) AS seq,
                 count(*) OVER (PARTITION BY b.event_id) AS candidates
          FROM baseline b JOIN filings x ON x.cik=b.cik AND x.provider='sec' AND x.form='8-K'
             AND x.acceptance_at<? AND CAST(x.acceptance_at AS DATE) > b.period_end
             AND abs(date_diff('day',x.acceptance_at,b.periodic_acceptance_at))<=?
             AND x.acceptance_at<=b.periodic_acceptance_at+? * INTERVAL '1 day'
          WHERE regexp_matches(x.items,'(^|[^0-9])2[.]02([^0-9]|$)')
        ), asset_options AS (
          SELECT b.event_id, a.value, a.version_id, coalesce(a.verified_available_at,a.acceptance_proxy_at) AS assets_clock,
                 row_number() OVER (PARTITION BY b.event_id ORDER BY a.period_end DESC,
                     coalesce(a.verified_available_at,a.acceptance_proxy_at) DESC, a.version_id) AS seq
          FROM baseline b JOIN sec_normalized_v1 a ON a.cik=b.cik AND a.metric='assets'
             AND a.unit='USD' AND a.value>0 AND a.period_end<b.period_end
             AND coalesce(a.verified_available_at,a.acceptance_proxy_at)<b.periodic_acceptance_at-? * INTERVAL '1 day'
        )
        SELECT b.*, r.accession AS item_accession, r.acceptance_at AS item_acceptance_at,
               r.filed_date AS item_filed_date, r.document_url AS item_document_url, r.source_url AS item_source_url,
               r.payload_sha256 AS item_payload_sha256, r.retrieved_at AS item_retrieved_at, r.items AS item_codes,
               coalesce(r.candidates,0) AS item_candidates,
               date_diff('day',r.acceptance_at,b.periodic_acceptance_at) AS metadata_lag_days,
               CAST(a.value AS DOUBLE) AS prior_assets, a.version_id AS prior_assets_version_id,
               a.assets_clock AS prior_assets_availability_at
        FROM baseline b
        LEFT JOIN releases r ON r.event_id=b.event_id AND r.seq=1
        LEFT JOIN asset_options a ON a.event_id=b.event_id AND a.seq=1
    """, [date.fromisoformat(policy["development_start"]), HOLDOUT_START, boundary, boundary,
          policy["candidate_calendar_days_before_periodic_acceptance"],
          policy["candidate_calendar_days_after_periodic_acceptance"],
          policy["candidate_calendar_days_before_periodic_acceptance"]])
    sample = balanced_sample(rows, policy["sample_per_decision_year_and_form"], policy["sample_salt"])
    return sample, {"pool_events": len(rows), "sample_events": len(sample),
                    "source_projection": list(CLOCKS), "protocol_sha256": digest(REGISTRATION)}


def freeze_sample(store, data_dir, root):
    sample, summary = select_events(store, data_dir, read_registration())
    root.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(sample), root / "sample.parquet", compression="zstd")
    summary["sample_sha256"] = digest(root / "sample.parquet")
    write_json(root / "sample_manifest.json", summary)
    return summary


def read_sample(root):
    manifest = json.loads((root/"sample_manifest.json").read_bytes())
    if manifest["sample_sha256"] != digest(root/"sample.parquet") or manifest["protocol_sha256"] != digest(REGISTRATION):
        raise ValueError("Sample or prespecified rules changed")
    rows = pq.read_table(root/"sample.parquet", use_threads=False).to_pylist()
    if any(row["decision_session"] >= HOLDOUT_START or
           row["item_acceptance_at"] and row["item_acceptance_at"] >= holdout_clock(HOLDOUT_START)
           for row in rows):
        raise ValueError("Sample crosses the locked holdout")
    return rows


class ReleaseDocument(HTMLParser):
    """Preserve outer table order and first-column period context."""

    def __init__(self, source):
        super().__init__(convert_charrefs=True)
        self.tables, self.text = [], []
        self.depth = 0
        self.row, self.cell = None, None
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            if self.depth == 0:
                self.tables.append([])
            self.depth += 1
        elif tag == "tr" and self.depth == 1:
            self.row = []
        elif tag in ("td", "th") and self.depth == 1 and self.row is not None:
            self.cell = []

    def handle_data(self, data):
        self.text.append(data)
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "table" and self.depth:
            self.depth -= 1
        elif tag in ("td", "th") and self.depth == 1 and self.row is not None and self.cell is not None:
            self.row.append(normalize(self.cell))
            self.cell = None
        elif tag == "tr" and self.depth == 1 and self.row is not None:
            self.tables[-1].append(self.row)
            self.row = None


def normalize(parts):
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def period_date(day, *, with_year=True):
    abbreviated = "Sept?" if day.month == 9 else f"{day:%b}"
    month = rf"(?:{day:%B}|{abbreviated}\.?)"
    suffix = rf"\s*,?\s*{day.year}\b" if with_year else ""
    return rf"\b{month}\s+0?{day.day}\b{suffix}"


def date_context(page, period, report_day):
    text = normalize(page.text)
    header = text[:3500]
    release_date = report_day if report_day > period and re.search(period_date(report_day), header, re.I) else None
    quarter = re.search(period_date(period), text, re.I) is not None
    earnings = re.search(r"\b(quarter|quarterly|three months)\b", text, re.I) is not None
    return release_date, quarter and earnings


def leading_amount(cells):
    text = " ".join(cells).lstrip(" $\t")
    found = re.match(r"(\(?\s*[-−]?\s*\d+\.\d+\s*\)?)", text)
    if not found:
        return None
    raw = re.sub(r"\s+", "", found[0]).replace("−","-")
    if raw.startswith("(") and raw.endswith(")"):
        raw = "-"+raw[1:-1]
    try:
        return Decimal(raw)
    except InvalidOperation:
        return None


def eps_candidates(page, period):
    """Only accept explicit quarterly GAAP diluted EPS with a leftmost current year."""
    results = []
    for table in page.tables:
        eps_section = False
        for i, row in enumerate(table):
            header_rows = table[:i]
            header = normalize(cell for line in header_rows for cell in line)
            if not row:
                continue
            label_index = next((j for j, v in enumerate(row) if re.search(r"[A-Za-z]", v)), None)
            if label_index is None:
                continue
            label = row[label_index]
            if re.search(r"(non.?gaap|adjusted|pro.forma|weighted.average|shares outstanding)", label, re.I):
                eps_section = False
                continue
            eps_words = re.search(r"(earnings|income|loss|profit)\b.{0,75}\bper (common )?share|\bEPS\b", label, re.I)
            diluted = re.search(r"\bdiluted\b", label, re.I)
            if eps_words:
                eps_section = True
            elif not re.match(r"^(per share\b|\(?basic\b|\(?diluted\b|\s|$)", label, re.I):
                eps_section = False
            # Require a quarter heading before the relevant years and reject YTD-first tables.
            quarter_heading = re.search(r"\b(?:three months|quarter)\s+ended\b", header, re.I)
            long_heading = re.search(r"\b(?:six|nine|twelve) months ended\b|\byear(?:s)? ended\b", header, re.I)
            if not diluted or not eps_section or not quarter_heading or (long_heading and long_heading.start() < quarter_heading.start()):
                continue
            header_tail = header[quarter_heading.end():]
            first_date = MONTH_DAY.search(header_tail)
            years = re.findall(r"\b(?:19|20)\d{2}\b", header_tail)
            if (not first_date or not re.fullmatch(period_date(period, with_year=False), first_date[0], re.I)
                    or not years or int(years[0]) != period.year):
                continue
            if re.search(r"\b(?:non.?gaap|adjusted|pro.forma)\b", header, re.I):
                continue
            value = leading_amount(row[label_index+1:])
            if value is not None:
                results.append({"value": str(value), "label": label, "quarter_heading": quarter_heading[0],
                                "period_evidence": header_tail[:280], "row_evidence": " ".join(row)[:320]})
    return results


def checked_payload(root, source):
    raw = (root/source["file"]).read_bytes()
    if sha256(raw).hexdigest() != source["payload_sha256"]:
        raise ValueError("Archive evidence failed checksum verification")
    return raw.decode("utf-8", errors="replace")


def archive_match(root, row, receipt, public):
    record = {"archive_status":receipt["status"], "release_date":None, "eps_values":[],
              "index_report_day":None, "index_filing_day":None, "archive_verified":False}
    if "index" not in receipt:
        return record
    index = normalize(FilingHTML(checked_payload(root,receipt["index"])).text)
    accepted = re.search(r"\bAccepted (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\b", index)
    report = re.search(r"\bPeriod of Report (\d{4}-\d\d-\d\d)\b", index)
    filed = re.search(r"\bFiling Date (\d{4}-\d\d-\d\d)\b", index)
    item = re.search(r"\bItem 2\.02\b", index)
    if not (accepted and report and filed and item) or "exhibit" not in receipt:
        return record
    acceptance = datetime.fromisoformat(accepted[1]).replace(tzinfo=NY)
    report_day, filing_day = date.fromisoformat(report[1]), date.fromisoformat(filed[1])
    record.update(index_report_day=report_day,index_filing_day=filing_day)
    if (acceptance != row["item_acceptance_at"] or abs((report_day-acceptance.date()).days)>4
            or filing_day >= HOLDOUT_START or report_day >= HOLDOUT_START):
        record["archive_status"] = "archive_index_disagrees"
        return record
    page = ReleaseDocument(checked_payload(root, receipt["exhibit"]))
    release_day, period_matched = date_context(page, row["period_end"], report_day)
    if not release_day and public and public.get("date") == report_day.isoformat() and public.get("quarter_eps"):
        release_day = report_day
    record.update(release_date=release_day, quarter_end_matched=period_matched,
                  archive_verified=bool(release_day and period_matched),
                  eps_values=eps_candidates(page, row["period_end"]) if period_matched else [])
    return record


def earlier_clock(row, evidence, public, original_eps):
    """A public time needs independent financial evidence. Otherwise use the SEC proxy."""
    if not evidence["archive_verified"] or original_eps is None:
        return None, "release_or_original_eps_unverified"
    values = {Decimal(item["value"]) for item in evidence["eps_values"]}
    public_eps = Decimal(public["quarter_eps"]) if public and public.get("quarter_eps") else None
    public_same_release = bool(public and evidence["release_date"].isoformat() == public.get("date"))
    if values != {original_eps} and not (not values and public_same_release and public_eps == original_eps):
        return None, "exhibit_eps_missing_disagrees_or_ambiguous"
    minute_end = None
    if public_same_release and public.get("at"):
        publication = datetime.fromisoformat(public["at"])
        if publication.tzinfo is None or publication.astimezone(NY).date() != evidence["release_date"]:
            raise ValueError("Public release timestamp conflicts with the validated exhibit")
        minute_end = publication + timedelta(minutes=1)
    if minute_end and public_eps == original_eps:
        clock = minute_end
        basis = "source_corroborated_minute_end"
    else:
        acceptance = row["item_acceptance_at"]
        filing_midnight = datetime.combine(evidence["index_filing_day"],time.min,NY)
        clock = max(acceptance, filing_midnight)
        if evidence["release_date"] > acceptance.astimezone(NY).date():
            clock = max(clock, datetime.combine(evidence["release_date"]+timedelta(days=1),time.min,NY))
        if minute_end:
            clock = max(clock, minute_end)
        basis = "exhibit_backed_sec_acceptance_proxy"
    if clock >= holdout_clock(HOLDOUT_START):
        return None, "release_clock_reaches_holdout"
    if clock > row["sec_acceptance_proxy_at"]:
        return None, "release_clock_later_than_frozen_proxy"
    return clock, basis


def fetch_archives(root):
    policy = read_registration()
    rows = read_sample(root)
    started = perf_counter()
    payloads = root / "payloads"
    payloads.mkdir(mode=0o700)
    limit = policy["sec_max_response_bytes"]
    budget = RequestBudget(policy["sec_requests_per_second"], policy["sec_max_requests"])
    client = HttpClient("sec_phase3d_release", sec_contact(".env"), HttpSettings(attempts=1, timeout=12),
                        budget, DiskCache(payloads, 0, budget), max_bytes=limit)

    def retain(url):
        if budget.counters.download_bytes >= policy["sec_max_total_download_bytes"] - limit:
            budget.halt("byte_budget", "SEC archive byte budget reached")
        return retain_sec(client, url, payloads)

    counts = Counter()
    with (root/"archive_receipts.jsonl").open("x") as output:
        for row in rows:
            accession = row["item_accession"]
            evidence = {"event_id":row["event_id"], "candidate_accession":accession}
            if not accession:
                evidence["status"] = "no_metadata_candidate"
            elif budget.halted:
                evidence["status"] = "skipped_after_provider_stop"
            else:
                index = f"https://www.sec.gov/Archives/edgar/data/{row['cik']}/{accession.replace('-','')}/{accession}-index.html"
                try:
                    doc, evidence["index"] = retain(index)
                    url = exhibit_url(index, doc)
                    if not url:
                        evidence["status"] = "no_linked_exhibit_99"
                    else:
                        _, evidence["exhibit"] = retain(url)
                        evidence["status"] = "exhibit_retrieved"
                except ProviderError as error:
                    evidence.update(status="request_error", error=error.code)
                    if error.code in {"connection"} and counts["request_error"] >= 2 and not counts["exhibit_retrieved"]:
                        budget.halted = error
            counts[evidence["status"]] += 1
            output.write(json.dumps(evidence, default=str)+"\n")
            output.flush()
    report = {"status_counts":dict(counts), "requests":asdict(budget.counters),
              "runtime_seconds":round(perf_counter()-started,4), "peak_rss_bytes":peak_rss_bytes(), "cost_usd":0}
    write_json(root/"fetch_metrics.json", report)
    return report
