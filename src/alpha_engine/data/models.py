from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Generic, Protocol, TypeVar


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class Source:
    provider: str
    source_url: str
    retrieved_at: datetime
    payload_sha256: str | None = None


@dataclass(frozen=True)
class Security:
    security_id: str
    ticker: str
    name: str
    exchange: str
    source_url: str
    observed_at: datetime
    cik: int | None = None
    sector: str | None = None
    security_type: str = "unknown"
    listing_status: str = "unknown"
    benchmark: bool = False
    yahoo_symbol: str | None = None
    listing_date: date | None = None
    delisting_date: date | None = None
    source_as_of_raw: str | None = None


@dataclass(frozen=True)
class Price:
    session: date
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    volume: float | None
    adj_close: float | None
    currency: str | None
    adjustment: str = "unknown"


@dataclass(frozen=True)
class Action:
    session: date
    action_type: str
    value: float
    currency: str | None = None
    split_numerator: float | None = None
    split_denominator: float | None = None


@dataclass(frozen=True)
class MarketBatch:
    prices: list[Price]
    actions: list[Action]
    source: Source
    actions_complete: bool | None = True
    provider_identifier: str | None = None
    excluded_gap_rows: int = 0
    price_sources: dict[date, Source] = field(default_factory=dict)


@dataclass(frozen=True)
class Filing:
    cik: int
    accession: str
    form: str
    filed_date: date
    period_end: date | None
    acceptance_at: datetime | None
    acceptance_raw: str | None
    items: str | None
    document_url: str | None


@dataclass(frozen=True)
class Fact:
    cik: int
    taxonomy: str
    concept: str
    unit: str
    currency: str | None
    value_raw: str | None
    period_start: date | None
    period_end: date | None
    fiscal_year: int | None
    fiscal_period: str | None
    form: str | None
    accession: str | None
    filed_date: date | None
    frame: str | None


T = TypeVar("T")


@dataclass(frozen=True)
class Records(Generic[T]):
    rows: list[tuple[T, Source]]
    issues: list[str] = field(default_factory=list)


class MarketDataProvider(Protocol):
    name: str
    def history(self, security: Security, start: date, end: date) -> MarketBatch: ...


class FilingProvider(Protocol):
    name: str
    def filings(self, cik: int, start: date, end: date) -> Records[Filing]: ...


class FundamentalProvider(Protocol):
    name: str
    def facts(self, cik: int, start: date, end: date) -> Records[Fact]: ...


class SecurityReferenceProvider(Protocol):
    name: str
    def securities(self) -> list[Security]: ...
