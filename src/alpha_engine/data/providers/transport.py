from dataclasses import dataclass
from datetime import datetime, timedelta
from email.message import Message
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Callable, TypeVar
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
import gzip
import json
import os
import time

from alpha_engine.config import HttpSettings
from alpha_engine.data.models import Source, utc_now


class ProviderError(Exception):
    def __init__(self, code: str, message: str, *, stop: bool = False, retry: bool = False):
        super().__init__(message)
        self.code = code
        self.stop = stop
        self.retry = retry


@dataclass
class Counters:
    requests: int = 0
    cache_hits: int = 0
    download_bytes: int = 0
    retries: int = 0
    failed_requests: int = 0


class RequestBudget:
    def __init__(self, rate: float, limit: int):
        self.interval = 1 / rate
        self.limit = limit
        self.counters = Counters()
        self.next_request = 0.0
        self.halted: ProviderError | None = None
        self._lock = RLock()

    def before_request(self) -> None:
        with self._lock:
            self.check()
            if self.counters.requests >= self.limit:
                self.halt("request_budget", f"Reached the limit of {self.limit} network requests")
            time.sleep(max(0.0, self.next_request - time.monotonic()))
            self.check()
            self.next_request = time.monotonic() + self.interval
            self.counters.requests += 1

    def record(self, field: str, count: int = 1) -> None:
        with self._lock:
            setattr(self.counters,field,getattr(self.counters,field)+count)

    def check(self) -> None:
        if self.halted:
            raise self.halted

    def halt(self, code: str, message: str) -> None:
        # Set the stop immediately even when another worker is waiting for a slot.
        self.halted = ProviderError(code, message, stop=True)
        raise self.halted

    def check_status(self, status: int, retry_after: str | None = None) -> None:
        if status == 503 and retry_after:
            self.halt("provider_backoff", f"HTTP 503 (Retry-After: {retry_after})")
        if status in (401, 403, 429, 451):
            detail = f" (Retry-After: {retry_after})" if retry_after else ""
            self.halt("throttled" if status == 429 else "access_restricted", f"HTTP {status}{detail}")
        if 500 <= status <= 599 or status == 408:
            raise ProviderError("http_transient", f"HTTP {status}", retry=True)


T = TypeVar("T")


def retry(operation: Callable[[], T], settings: HttpSettings, budget: RequestBudget) -> T:
    for attempt in range(settings.attempts):
        try:
            return operation()
        except ProviderError as error:
            budget.check()
            if not error.retry or attempt + 1 == settings.attempts:
                raise
            budget.record("retries")
            time.sleep(settings.backoff_seconds * 2**attempt)
    raise AssertionError("Invalid retry settings")


class DiskCache:
    def __init__(self, directory: Path, days: int, budget: RequestBudget):
        self.directory = directory
        self.ttl = timedelta(days=days)
        self.budget = budget

    def _file(self, key: str) -> Path:
        return self.directory / f"{sha256(key.encode()).hexdigest()}.gz"

    def get(self, key: str) -> tuple[datetime, bytes] | None:
        if not self.ttl:
            return None
        try:
            with gzip.open(self._file(key), "rb") as file:
                retrieved_at = datetime.fromisoformat(file.readline(256).decode().strip())
                if utc_now() - retrieved_at <= self.ttl:
                    body = file.read()
                    self.budget.record("cache_hits")
                    return retrieved_at, body
        except (OSError, EOFError, ValueError, TypeError):
            return None
        return None

    def put(self, key: str, retrieved_at: datetime, body: bytes) -> None:
        if not self.ttl:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.directory, delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            with gzip.open(temp_path, "wb", compresslevel=4) as file:
                file.write(retrieved_at.isoformat().encode() + b"\n")
                file.write(body)
            os.replace(temp_path, self._file(key))
        finally:
            temp_path.unlink(missing_ok=True)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HttpClient:
    def __init__(self, provider: str, user_agent: str, settings: HttpSettings,
                 budget: RequestBudget, cache: DiskCache, *, refresh: bool = False,
                 max_bytes: int = 64 * 1024**2,
                 validate_headers: Callable[[Message], None] | None = None):
        self.provider = provider
        self.user_agent = user_agent
        self.settings = settings
        self.budget = budget
        self.cache = cache
        self.refresh = refresh
        self.max_bytes = max_bytes
        self.validate_headers = validate_headers
        self.opener = build_opener(NoRedirect())

    def get(self, url: str) -> tuple[bytes, Source]:
        self.budget.check()
        cached = None if self.refresh else self.cache.get(url)
        if cached is not None:
            at, body = cached
        else:
            body = retry(lambda: self._download(url), self.settings, self.budget)
            at = utc_now()
            self.cache.put(url, at, body)
        return body, Source(self.provider, url, at, sha256(body).hexdigest())

    def _download(self, url: str) -> bytes:
        self.budget.before_request()
        try:
            request = self._request(url)
            with self.opener.open(request, timeout=self.settings.timeout) as response:
                if self.validate_headers is not None:
                    self.validate_headers(response.headers)
                body = response.read(self.max_bytes + 1)
                self.budget.record("download_bytes",len(body))
                if len(body) > self.max_bytes:
                    raise ProviderError("payload_too_large", f"Response exceeded {self.max_bytes} bytes")
                return body
        except HTTPError as error:
            self.budget.record("failed_requests")
            with error:
                self.budget.check_status(error.code, error.headers.get("Retry-After"))
                raise ProviderError("http_error", f"HTTP {error.code} for {url}") from error
        except (URLError, TimeoutError, ConnectionError, OSError) as error:
            self.budget.record("failed_requests")
            raise ProviderError("connection", f"{url}: {error}", retry=True) from error
        except ProviderError:
            self.budget.record("failed_requests")
            raise

    def _request(self, url: str) -> Request:
        return Request(url, headers={"User-Agent": self.user_agent, "Accept-Encoding": "identity"})


def decode_json(body: bytes) -> dict:
    from decimal import Decimal

    try:
        data = json.loads(body, parse_float=Decimal)
    except (ValueError, UnicodeError) as error:
        raise ProviderError("invalid_json", "Provider response was not valid JSON") from error
    if not isinstance(data, dict):
        raise ProviderError("invalid_payload", "Expected a JSON object")
    return data
