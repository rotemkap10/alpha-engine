from datetime import date, datetime, timezone
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from typing import Protocol
from zipfile import BadZipFile, ZipFile
import re

from alpha_engine.data.models import Fact, Filing, Records, Source, utc_now
from alpha_engine.data.providers.transport import HttpClient, ProviderError, decode_json

DATA = "https://data.sec.gov"
TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"
ARCHIVES = "https://www.sec.gov/Archives/edgar"
BULK_URLS = {
    "filings": f"{ARCHIVES}/daily-index/bulkdata/submissions.zip",
    "fundamentals": f"{ARCHIVES}/daily-index/xbrl/companyfacts.zip",
}
FILING_FORMS = {"10-K", "10-Q", "8-K", "10-K/A", "10-Q/A", "8-K/A"}


def require_contact(value: str) -> None:
    if not re.fullmatch(r"[^\r\n]+\s+[^\s@]+@[^\s@]+\.[^\s@]+", value):
        raise ProviderError("sec_contact_missing", "Set SEC_USER_AGENT to your real name or organization followed by your real contact email", stop=True)


def optional_date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def acceptance_time(value: str | None) -> datetime | None:
    if not value or "T" not in value:
        return None
    try:
        result = datetime.fromisoformat(value)
    except ValueError:
        return None
    return result.astimezone(timezone.utc) if result.tzinfo is not None else None


class SecDocuments(Protocol):
    def get(self, name: str, url: str) -> tuple[dict, Source]: ...


class SecHTTP:
    def __init__(self, client: HttpClient):
        require_contact(client.user_agent)
        self.client = client

    def get(self, name: str, url: str) -> tuple[dict, Source]:
        body, source = self.client.get(url)
        return decode_json(body), source

class SecBulk:
    """Read selected members of a user-supplied official ZIP without extracting it."""

    def __init__(self, path: Path, dataset: str, max_bytes: int, member_max_bytes: int):
        self.path = path
        self.url = BULK_URLS[dataset]
        self.max_bytes = max_bytes
        self.member_max_bytes = member_max_bytes
        self.retrieved_at = utc_now()
        self.members = {}
        self.digest = ""
        self.archive: ZipFile | None = None

    def __enter__(self):
        size = self.path.stat().st_size
        if size > self.max_bytes:
            raise ProviderError("bulk_size_limit", f"ZIP is {size:,} bytes, configured limit {self.max_bytes:,}", stop=True)
        try:
            with self.path.open("rb") as file:
                self.digest = file_digest(file, "sha256").hexdigest()
            self.archive = ZipFile(self.path)
            for info in self.archive.infolist():
                if info.is_dir() or not info.filename.endswith(".json"):
                    continue
                name = PurePosixPath(info.filename).name
                if name in self.members:
                    self.archive.close()
                    raise ProviderError("bulk_duplicate_member", f"Duplicate ZIP member {name}", stop=True)
                self.members[name] = info
        except BadZipFile as error:
            raise ProviderError("invalid_zip", "Invalid SEC ZIP archive", stop=True) from error
        return self

    def __exit__(self, *_):
        if self.archive is not None:
            self.archive.close()

    def get(self, name: str, url: str) -> tuple[dict, Source]:
        info = self.members.get(name)
        if info is None:
            raise ProviderError("bulk_missing_member", f"Archive has no {name}")
        if info.file_size > self.member_max_bytes:
            raise ProviderError("bulk_member_limit", f"{name} exceeds the per-member size limit")
        assert self.archive is not None
        try:
            with self.archive.open(info) as member:
                body = member.read(self.member_max_bytes + 1)
        except (BadZipFile, RuntimeError, OSError) as error:
            raise ProviderError("bulk_read_error", f"Cannot read archive member {name}") from error
        if len(body) > self.member_max_bytes:
            raise ProviderError("bulk_member_limit", f"{name} exceeds the per-member size limit")
        source = Source("sec", f"{self.url}#{info.filename};sha256={self.digest}", self.retrieved_at, sha256(body).hexdigest())
        return decode_json(body), source


class SECEdgarProvider:
    name = "sec"

    def __init__(self, documents: SecDocuments):
        self.documents = documents

    def ticker_map(self) -> tuple[dict[tuple[str, str], int], Source]:
        data, source = self.documents.get("company_tickers_exchange.json", TICKERS_URL)
        try:
            fields = data["fields"]
            candidates: dict[tuple[str, str], set[int]] = {}
            for row in data["data"]:
                item = dict(zip(fields, row, strict=True))
                exchange = {"Nasdaq": "XNAS", "NYSE": "XNYS", "NYSE American": "XASE", "NYSE Arca": "ARCX", "Cboe": "BATS"}.get(item["exchange"])
                if exchange:
                    key = (item["ticker"].upper().replace("-", "."), exchange)
                    candidates.setdefault(key, set()).add(int(item["cik"]))
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ProviderError("invalid_payload", "Invalid SEC exchange mapping") from error
        return {key: next(iter(ciks)) for key, ciks in candidates.items() if len(ciks) == 1}, source

    def filings(self, cik: int, start: date, end: date) -> Records[Filing]:
        name = f"CIK{cik:010}.json"
        prefix = f"{DATA}/submissions/"
        payload, source = self.documents.get(name, prefix + name)
        records: list[tuple[Filing, Source]] = []
        issues = []
        try:
            if int(payload["cik"]) != cik:
                raise ValueError("CIK mismatch")
            filings = payload["filings"]
            records.extend((row, source) for row in parse_filings(cik, filings["recent"], start, end))
            for shard in filings["files"]:
                first = optional_date(shard.get("filingFrom"))
                last = optional_date(shard.get("filingTo"))
                if (first is not None and first >= end) or (last is not None and last < start):
                    continue
                shard_name = shard["name"]
                if not re.fullmatch(rf"CIK{cik:010}-submissions-\d+\.json", shard_name):
                    raise ValueError("Invalid SEC submissions shard name")
                try:
                    chunk, origin = self.documents.get(shard_name, prefix + shard_name)
                except ProviderError as error:
                    if error.stop:
                        raise
                    issues.append(f"{shard_name}: {error.code}: {error}")
                    continue
                records.extend((row, origin) for row in parse_filings(cik, chunk, start, end))
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
            raise ProviderError("invalid_payload", f"Invalid SEC submissions data for {cik}: {error}") from error
        return Records(records, issues)

    def facts(self, cik: int, start: date, end: date) -> Records[Fact]:
        name = f"CIK{cik:010}.json"
        payload, source = self.documents.get(name, f"{DATA}/api/xbrl/companyfacts/{name}")
        try:
            if int(payload["cik"]) != cik:
                raise ValueError("CIK mismatch")
            return Records([(row, source) for row in parse_facts(cik, payload["facts"], start, end)])
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ProviderError("invalid_payload", f"Invalid SEC company facts for {cik}: {error}") from error


def parse_filings(cik: int, data: dict, start: date, end: date) -> list[Filing]:
    rows = []
    forms = data["form"]
    documents = data.get("primaryDocument", [None] * len(forms))
    accepted = data.get("acceptanceDateTime", [None] * len(forms))
    items = data.get("items", [None] * len(forms))
    periods = data.get("reportDate", [None] * len(forms))
    for form, raw_date, accession, document, raw, filing_items, period in zip(
        forms, data["filingDate"], data["accessionNumber"], documents, accepted, items, periods, strict=True,
    ):
        if form not in FILING_FORMS:
            continue
        filed_date = date.fromisoformat(raw_date)
        if not start <= filed_date < end:
            continue
        if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession):
            raise ValueError("Invalid accession number")
        url = f"{ARCHIVES}/data/{cik}/{accession.replace('-', '')}/{document}" if document else None
        rows.append(Filing(cik, accession, form, filed_date, optional_date(period), acceptance_time(raw), raw or None, filing_items or None, url))
    return rows


def parse_facts(cik: int, facts: dict, start: date, end: date):
    for taxonomy, concepts in facts.items():
        for concept, definition in concepts.items():
            for unit, observations in definition["units"].items():
                currency_part = unit.split("/", 1)[0]
                currency = currency_part if re.fullmatch(r"[A-Z]{3}", currency_part) else None
                for row in observations:
                    filed = optional_date(row.get("filed"))
                    if filed is not None and not start <= filed < end:
                        continue
                    value = row.get("val")
                    yield Fact(
                        cik, taxonomy, concept, unit, currency,
                        str(value) if value is not None else None,
                        optional_date(row.get("start")), optional_date(row.get("end")), row.get("fy"),
                        row.get("fp"), row.get("form"), row.get("accn"), filed, row.get("frame"),
                    )
