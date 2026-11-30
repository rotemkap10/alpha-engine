from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import math
import os

import yaml


@dataclass(frozen=True)
class HttpSettings:
    timeout: float = 20
    attempts: int = 3
    backoff_seconds: float = 1

    def __post_init__(self) -> None:
        if type(self.attempts) is not int or not 1 <= self.attempts <= 5:
            raise ValueError("http.attempts must be an integer from 1 to 5")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("http.timeout must be positive and finite")
        if not math.isfinite(self.backoff_seconds) or not 0 <= self.backoff_seconds <= 30:
            raise ValueError("http.backoff_seconds must be between 0 and 30")


@dataclass(frozen=True)
class UniverseFilters:
    exchanges: tuple[str, ...] = ()
    sectors: tuple[str, ...] = ()
    security_types: tuple[str, ...] = ("common_stock",)
    min_market_cap: float | None = None
    max_market_cap: float | None = None
    min_share_price: float | None = None
    min_dollar_volume: float | None = None

    def __post_init__(self) -> None:
        for key in ("exchanges", "sectors", "security_types"):
            value = getattr(self, key)
            if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
                raise ValueError(f"filters.{key} must be a list of strings")
            object.__setattr__(self, key, tuple(value))
        if any(getattr(self, key) is not None for key in (
            "min_market_cap", "max_market_cap", "min_share_price", "min_dollar_volume",
        )):
            raise ValueError("Price, liquidity and market-cap filters require a labeled dated dataset and are reserved")


def market_today() -> date:
    return datetime.now(ZoneInfo("America/New_York")).date()


@dataclass(frozen=True)
class StorageSettings:
    """DuckDB limits. Native libraries and Python also contribute to process RSS."""

    memory_mib: int = 768
    threads: int = 1
    temp_limit_mib: int = 4096
    checkpoint_mib: int = 16

    def __post_init__(self) -> None:
        for key, minimum in (("memory_mib", 128), ("threads", 1), ("temp_limit_mib", 0), ("checkpoint_mib", 1)):
            value = getattr(self, key)
            if type(value) is not int or value < minimum:
                raise ValueError(f"storage.{key} must be an integer >= {minimum}")

    def duckdb_config(self) -> dict:
        return {"memory_limit": f"{self.memory_mib}MiB", "threads": self.threads,
                "max_temp_directory_size": f"{self.temp_limit_mib}MiB",
                "checkpoint_threshold": f"{self.checkpoint_mib}MiB"}


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    universe_csv: Path
    start: date = date(2016, 1, 1)
    end: date = field(default_factory=market_today)
    max_securities: int = 10
    batch_size: int = 5000
    overlap_days: int = 14
    cache_days: int = 1
    http: HttpSettings = field(default_factory=HttpSettings)
    sec_requests_per_second: float = 2
    yahoo_requests_per_second: float = 0.5
    request_limit: int = 80
    bulk_max_bytes: int = 4 * 1024**3
    bulk_member_max_bytes: int = 64 * 1024**2
    filters: UniverseFilters = field(default_factory=UniverseFilters)
    storage: StorageSettings = field(default_factory=StorageSettings)

    def __post_init__(self) -> None:
        if self.start >= self.end or self.end > market_today():
            raise ValueError("Require start < exclusive end <= today's New York date")
        for key in ("max_securities", "batch_size", "request_limit", "bulk_max_bytes", "bulk_member_max_bytes"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("overlap_days", "cache_days"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if not 0 < self.sec_requests_per_second <= 5 or not 0 < self.yahoo_requests_per_second <= 1:
            raise ValueError("SEC rate must be in (0, 5] and Yahoo rate in (0, 1]")

    @property
    def sec_user_agent(self) -> str:
        return os.environ.get("SEC_USER_AGENT", "").strip()

    @property
    def yahoo_authorized(self) -> bool:
        return os.environ.get("ALPHA_YAHOO_AUTHORIZED") == "1"


def load_settings(path: Path) -> Settings:
    values = yaml.safe_load(path.read_text())
    if not isinstance(values, dict):
        raise ValueError("Settings YAML must be a mapping")
    for key in ("data_dir", "universe_csv"):
        if key not in values:
            raise ValueError(f"Missing setting {key}")
        values[key] = (path.parent / values[key]).resolve()
    values["http"] = HttpSettings(**values.get("http", {}))
    values["filters"] = UniverseFilters(**values.get("filters", {}))
    values["storage"] = StorageSettings(**values.get("storage", {}))
    for key in ("start", "end"):
        if values.get(key) is None:
            values.pop(key, None)
        else:
            values[key] = date.fromisoformat(str(values[key]))
    return Settings(**values)
