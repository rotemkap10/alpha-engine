"""Bounded streaming extraction of official SEC Financial Statement and Notes cover evidence."""
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from urllib.request import Request, build_opener
from zipfile import ZipFile
import re

from alpha_engine.data.providers.transport import NoRedirect
from alpha_engine.features.conditional_paths import VENUES, save_json
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.features.pead_evidence import digest
from alpha_engine.features.research_universe import Cover, load

PERIODS = ("2019q3", "2019q4", "2020q3", "2021q3", "2022q3", "2022q4")
PILOT = "2020q3"
URL = "https://www.sec.gov/files/dera/data/financial-statement-notes-data-sets/"
TAGS = {"TradingSymbol", "Security12bTitle", "SecurityExchangeName"}
SCAN_VERSION = "phase5d.sec-cover.v2"
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A", "8-K", "8-K/A", "20-F", "40-F", "6-K"}
NOTES_VENUES = {**VENUES, "NYSEAMER":"XASE", "NYSEARCA":"ARCX", "CBOEBZX":"BATS", "CHX":"XCHI"}


def acquire(root, period):
    if period not in PERIODS:
        raise ValueError("Archive period is outside the declared bounds")
    root.mkdir(parents=True, exist_ok=True)
    path = root/f"{period}_notes.zip"
    receipt_path = root/f"{period}_receipt.json"
    if receipt_path.is_file():
        receipt = load(receipt_path)
        if path.stat().st_size != receipt["bytes"] or digest(path) != receipt["sha256"]:
            raise ValueError("Retained archive does not match its source receipt")
        return receipt
    url = URL+path.name
    tmp = path.with_suffix(".part")
    timer = perf_counter()
    hashed = sha256()
    size = 0
    try:
        req = Request(url, headers={"User-Agent": sec_contact(".env"), "Accept-Encoding": "identity"})
        with build_opener(NoRedirect()).open(req, timeout=30) as response, tmp.open("xb") as stream:
            expected = int(response.headers.get("Content-Length", "0"))
            if expected > 525_000_000:
                raise ValueError("Unexpected SEC archive size")
            for chunk in iter(lambda: response.read(1024**2), b""):
                size += len(chunk)
                if size > 525_000_000:
                    raise ValueError("SEC archive crossed the bounded cap")
                hashed.update(chunk)
                stream.write(chunk)
        if expected and expected != size:
            raise ValueError("Incomplete archive transfer")
        with ZipFile(tmp) as archive:
            if not {"sub.tsv", "txt.tsv"}.issubset(archive.namelist()):
                raise ValueError("Unexpected SEC archive format")
        tmp.replace(path)
        receipt = {"url": url, "sha256": hashed.hexdigest(), "bytes": size, "requests": 1,
                   "retrieved_at": datetime.now(UTC), "runtime_seconds": round(perf_counter()-timer, 3)}
        save_json(receipt_path, receipt)
        return receipt
    finally:
        tmp.unlink(missing_ok=True)


def share_class(title, segments=""):
    if (not re.search(r"\b(common (stock|shares?)|ordinary shares?)\b", title, re.I)
            or re.search(r"\b(warrants?|rights?|units?|preferred|depositary)\b", title, re.I)):
        return "other"
    match = re.search(r"\b(class|series)\s*([a-z0-9]+)\b", title, re.I)
    explicit = f"{match[1].lower()} {match[2].lower()}" if match else None
    member = re.search(r"(?:^|;)ClassOfStock=CommonClass([A-Za-z0-9]+);", segments)
    dimensional = f"class {member[1].lower()}" if member else None
    if explicit and dimensional and explicit != dimensional:
        return "other"
    return explicit or dimensional or "unqualified_common"


def scan_archive(path, receipt):
    """Triplets must match original context and dimension hash. Ambiguous facts stay explicit."""
    if path.stat().st_size != receipt["bytes"] or digest(path) != receipt["sha256"]:
        raise ValueError("SEC archive SHA-256 mismatch")
    timer = perf_counter()
    submissions = {}
    seen = Counter()
    with ZipFile(path) as archive:
        with archive.open("sub.tsv") as stream:
            fields = stream.readline().decode().strip().split("\t")
            for line in stream:
                parts = line.rstrip(b"\r\n").decode().split("\t")
                row = dict(zip(fields, parts, strict=True))
                if row["form"] in FORMS and row["filed"].isdigit():
                    submissions[row["adsh"]] = {k: row[k] for k in ("cik", "form", "filed", "accepted", "instance", "nciks")}
        with archive.open("txt.tsv") as stream:
            fields = stream.readline().decode().strip().split("\t")
            tagged = set(t.encode() for t in TAGS)
            groups = defaultdict(lambda: defaultdict(set))
            for number, line in enumerate(stream, 2):
                accession, tag, *_ = line.split(b"\t", 2)
                if tag not in tagged:
                    continue
                parts = line.rstrip(b"\r\n").decode().split("\t", maxsplit=len(fields)-1)
                row = dict(zip(fields, parts, strict=True))
                seen[row["tag"]] += 1
                if (row["adsh"] not in submissions or not row["version"].startswith("dei/")
                        or not row.get("context") or row["coreg"] or not row["value"]):
                    continue
                key = tuple(row[k] for k in ("adsh", "context", "dimh", "ddate", "qtrs"))
                groups[key][row["tag"]].add((row["value"], number, row["version"]))
        wanted = {dimension.encode() for _,_,dimension,_,_ in groups}
        segments = {}
        with archive.open("dim.tsv") as stream:
            for line in stream:
                key, part, *_ = line.split(b"\t",2)
                if key in wanted:
                    segments[key.decode()] = part.decode()

    observations = []
    ambiguous = 0
    for (accession, context, dimension, period, quarters), tags in groups.items():
        if tags.keys() != TAGS:
            continue
        row = submissions[accession]
        if row["nciks"] != "1" or any(len({v[0] for v in values}) != 1 for values in tags.values()):
            ambiguous += 1
            continue
        fields = {k: sorted(v) for k, v in tags.items()}
        symbol, title, exchange = (fields[k][0][0] for k in ("TradingSymbol", "Security12bTitle", "SecurityExchangeName"))
        if not re.fullmatch(r"[A-Z0-9.\-]{1,20}", symbol):
            continue
        observations.append({"issuer_cik": int(row["cik"]), "accession": accession, "context": context,
                             "dimension_hash": dimension, "tag_period": period, "duration_quarters": quarters,
                             "filed": date.fromisoformat(row["filed"]), "acceptance_as_reported": row["accepted"],
                             "form": row["form"], "instance": row["instance"], "symbol": symbol,
                             "raw_title": title, "raw_exchange": exchange,
                             "dimension_segments": segments.get(dimension,""),
                             "venue": NOTES_VENUES.get(exchange.upper(), exchange.upper()),
                             "class": share_class(title,segments.get(dimension,"")),
                             "source_rows": fields})
    return {"version":SCAN_VERSION, "source": receipt, "tag_counts": dict(seen), "in_scope_filings": len(submissions),
            "incomplete_context_groups": sum(t.keys()!=TAGS for t in groups.values()),
            "ambiguous_complete_contexts": ambiguous, "observations": observations,
            "runtime_seconds": round(perf_counter()-timer, 3)}


def source_covers(periods, wanted):
    result = defaultdict(set)
    for obj in periods:
        archive = obj["source"]
        for row in obj["observations"]:
            if row["issuer_cik"] not in wanted:
                continue
            venue = NOTES_VENUES.get(row["raw_exchange"].upper(), row["venue"])
            result[row["issuer_cik"]].add(Cover(date.fromisoformat(row["filed"]), row["symbol"], venue,
                                               row["class"], row["accession"], archive["url"], archive["sha256"]))
    return result
