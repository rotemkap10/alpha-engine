from dataclasses import replace
from datetime import date
from io import StringIO
from pathlib import Path
import csv
import re

from alpha_engine.config import UniverseFilters
from alpha_engine.data.models import Security, Source, utc_now
from alpha_engine.data.providers.transport import HttpClient, ProviderError

DIRECTORIES = {
    name: f"https://www.nasdaqtrader.com/dynamic/SymDir/{name}"
    for name in ("nasdaqlisted.txt", "otherlisted.txt")
}
MIC = {"A": "XASE", "N": "XNYS", "P": "ARCX", "Z": "BATS", "V": "IEXG", "M": "XCHI", "F": "TXSE"}
BENCHMARKS = {"SPY", "IWM"}


def seeds(path: Path) -> list[Security]:
    at = utc_now()
    result = []
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            ticker = row["ticker"].strip().upper()
            key = row["security_id"].strip()
            if not ticker or not key:
                raise ValueError("Seed rows require a security_id and ticker")
            start = date.fromisoformat(row["listing_date"]) if row.get("listing_date") else None
            end = date.fromisoformat(row["delisting_date"]) if row.get("delisting_date") else None
            if start and end and start > end:
                raise ValueError(f"Invalid listing dates for {ticker}")
            result.append(Security(
                key, ticker, row["name"], row["exchange"], path.resolve().as_uri(), at,
                int(row["cik"]) if row.get("cik") else None, row.get("sector") or None,
                row["security_type"], "delisted" if end else "unknown",
                row.get("benchmark", "").lower() == "true", row.get("yahoo_symbol") or None, start, end,
            ))
    if len({row.security_id for row in result}) != len(result):
        raise ValueError("Seed security_id values must be unique")
    return result


def classify(name: str, etf: str) -> str:
    if etf == "Y":
        return "etf"
    if etf == "N" and re.search(r"\bfund\b(?:,?\s+inc\.?,?)?\s+(?:common stock|common shares)\s*$", name, re.IGNORECASE):
        return "fund"
    exclusions = r"\b(warrants?|rights?|units?|preferred|preference|depositary|notes?|bonds?|debentures?|beneficial interest|partnership)\b"
    if re.search(exclusions, name, re.IGNORECASE):
        return "unsupported"
    if re.search(r"\b(common stock|common shares|capital stock|class [a-z] common)\b", name, re.IGNORECASE):
        return "common_stock"
    return "unknown"


def parse_directory(body: str, filename: str, source: Source) -> list[Security]:
    reader = csv.DictReader(StringIO(body.lstrip("\ufeff")), delimiter="|")
    nasdaq = filename == "nasdaqlisted.txt"
    ticker_field = "Symbol" if nasdaq else "ACT Symbol"
    required = {ticker_field, "Security Name", "Test Issue", "ETF"}
    if not nasdaq:
        required.add("Exchange")
    if not required.issubset(reader.fieldnames or []):
        raise ProviderError("invalid_directory", f"Unexpected columns in {filename}")
    rows = []
    footer = None
    for item in reader:
        ticker = item[ticker_field]
        if ticker and ticker.startswith("File Creation Time"):
            if footer:
                raise ProviderError("invalid_directory", f"Repeated footer in {filename}")
            footer = ticker.removeprefix("File Creation Time").strip(": ")
            continue
        if footer or None in item or any(item[key] is None for key in required):
            raise ProviderError("invalid_directory", f"Malformed row in {filename}")
        if not ticker or item["Test Issue"] != "N":
            continue
        exchange = "XNAS" if nasdaq else MIC.get(item["Exchange"], f"directory:{item['Exchange']}")
        name = item["Security Name"]
        security_type = classify(name, item["ETF"])
        normalized = ticker.replace("-", ".")
        yahoo = normalized.replace(".", "-") if re.fullmatch(r"[A-Z0-9]+(?:\.[A-Z])?", normalized) else None
        rows.append(Security(
            "", normalized, name, exchange, source.source_url, source.retrieved_at,
            security_type=security_type, listing_status="listed_observed", yahoo_symbol=yahoo,
            benchmark=security_type == "etf" and normalized in BENCHMARKS,
        ))
    if not footer or not rows:
        raise ProviderError("incomplete_directory", f"Missing footer or securities in {filename}")
    return [replace(row, source_as_of_raw=footer) for row in rows]


class NasdaqDirectory:
    name = "nasdaq_directory"

    def __init__(self, client: HttpClient | None = None, directory: Path | None = None):
        if (client is None) == (directory is None):
            raise ValueError("Specify either the live Nasdaq client or local directory files")
        self.client = client
        self.directory = directory

    def securities(self) -> list[Security]:
        result = []
        for name, url in DIRECTORIES.items():
            if self.client is not None:
                body, source = self.client.get(url)
            else:
                assert self.directory is not None
                body = (self.directory / name).read_bytes()
                source = Source(self.name, url, utc_now())
            result.extend(parse_directory(body.decode("utf-8"), name, source))
        return result


def enrich_ciks(rows: list[Security], mapping: dict[tuple[str, str], int]) -> list[Security]:
    return [replace(row, cik=mapping.get((row.ticker, row.exchange))) for row in rows]


def selected(row: Security, filters: UniverseFilters) -> bool:
    if row.benchmark:
        return True
    return (
        row.security_type in filters.security_types
        and (not filters.exchanges or row.exchange in filters.exchanges)
        and (not filters.sectors or row.sector in filters.sectors)
    )
