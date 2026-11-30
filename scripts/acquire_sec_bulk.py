"""Fetch the two official SEC bulk ZIPs with bounded disk use and request budgets."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import os
import shutil
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener
from zipfile import BadZipFile, ZipFile

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.sec import BULK_URLS, require_contact
from alpha_engine.data.providers.transport import NoRedirect, ProviderError, RequestBudget

ROOT = Path("data/raw/sec_bulk")
REPORT = Path("data/reports/phase1d_sec_bulk_download.json")
MAX_BYTES = 4 * 1024**3


def acquire(dataset, url, contact, budget):
    target = ROOT / f"{dataset}.zip"
    evidence = target.with_suffix(".json")
    if target.is_file() and evidence.is_file():
        recorded = json.loads(evidence.read_text())
        if target.stat().st_size != recorded["bytes"]:
            raise ProviderError("bulk_cache_size_mismatch", "Existing local archive differs from its recorded size")
        return {**recorded, "reused_local_archive": True}
    available = shutil.disk_usage(ROOT).free
    if available < MAX_BYTES + 8 * 1024**3:
        raise ProviderError("bulk_free_disk", "Insufficient free disk for the bounded SEC archive transfer")
    opener = build_opener(NoRedirect())
    started = perf_counter()
    budget.before_request()
    temporary = None
    try:
        with opener.open(Request(url, headers={"User-Agent":contact, "Accept-Encoding":"identity"}),timeout=90) as response:
            length = int(response.headers.get("Content-Length") or 0)
            if response.status != 200 or length > MAX_BYTES:
                raise ProviderError("bulk_length_limit", "Unexpected response or archive exceeds the configured byte cap")
            digest = sha256()
            size = 0
            with NamedTemporaryFile(dir=ROOT, suffix=".part", delete=False) as output:
                temporary = Path(output.name)
                os.chmod(output.name, 0o600)
                while block := response.read(1024**2):
                    size += len(block)
                    budget.counters.download_bytes += len(block)
                    if size > MAX_BYTES:
                        raise ProviderError("bulk_length_limit", "Archive exceeded the configured byte cap")
                    digest.update(block)
                    output.write(block)
            if (length and length != size) or size == 0:
                raise ProviderError("bulk_incomplete_transfer", "SEC archive transfer was incomplete")
            meta = {"dataset":dataset,"source_url":url,"bytes":size,"sha256":digest.hexdigest(),
                    "last_modified":response.headers.get("Last-Modified"),
                    "seconds":round(perf_counter()-started,4)}
        with ZipFile(temporary) as archive:
            meta["members"] = len(archive.infolist())
            if not meta["members"]:
                raise ProviderError("bulk_empty_zip", "SEC archive contains no members")
        temporary.replace(target)
        evidence.write_text(json.dumps(meta,indent=2)+"\n")
        return meta
    except HTTPError as error:
        with error:
            budget.check_status(error.code, error.headers.get("Retry-After"))
            raise ProviderError("sec_bulk_http", f"SEC archive HTTP {error.code}") from None
    except (OSError, URLError, BadZipFile) as error:
        raise ProviderError("sec_bulk_transfer", f"SEC archive transfer failed ({type(error).__name__})") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    contact = os.environ.get("SEC_USER_AGENT", "").strip()
    require_contact(contact)
    ROOT.mkdir(parents=True,exist_ok=True)
    started = perf_counter()
    budget = RequestBudget(.5, 2)
    report = {"archives":[]}
    try:
        for dataset, url in BULK_URLS.items():
            item = acquire(dataset, url, contact, budget)
            report["archives"].append(item)
            print(f"{dataset} archive ready ({item['bytes']:,} bytes)", flush=True)
    except ProviderError as error:
        budget.counters.failed_requests += 1
        report["error"] = {"code":error.code,"detail":str(error)}
    report["resources"] = {**asdict(budget.counters),"peak_rss_bytes":peak_rss_bytes(),
                           "runtime_seconds":round(perf_counter()-started,4)}
    REPORT.write_text(json.dumps(report,indent=2)+"\n")
    return int("error" in report)


if __name__ == "__main__":
    raise SystemExit(main())
