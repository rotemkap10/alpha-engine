from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Callable, Iterable
from uuid import uuid4
import resource
import sys
import time

from alpha_engine.data.calendar import sessions
from alpha_engine.data.models import FilingProvider, FundamentalProvider, MarketDataProvider, Security, utc_now
from alpha_engine.data.providers.transport import Counters, ProviderError
from alpha_engine.data.storage import Store, encode


@dataclass(frozen=True)
class Window:
    start: date
    end: date


@dataclass(frozen=True)
class Outcome:
    rows: int
    code: str | None = None
    detail: str | None = None


def peak_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def begin_run(store: Store, dataset: str, provider: str, scope: dict) -> str:
    # A DuckDB read-write connection has the exclusive process writer lock.
    store.db.execute("""
        UPDATE ingestion_runs SET finished_at = current_timestamp, status = 'interrupted',
            detail = 'Previous writer exited before closing the run' WHERE status = 'running'
    """)
    run_id = str(uuid4())
    store.db.execute("INSERT INTO ingestion_runs VALUES (?, ?, ?, ?, NULL, 'running', ?, NULL, NULL)",
                     [run_id, dataset, provider, utc_now(), encode(scope)])
    return run_id


def finish_run(store: Store, run_id: str, status: str, metrics: dict, detail: str | None = None) -> dict:
    store.db.execute("UPDATE ingestion_runs SET finished_at = ?, status = ?, metrics = ?, detail = ? WHERE run_id = ?",
                     [utc_now(), status, encode(metrics), detail, run_id])
    return {"run_id": run_id, "status": status, **metrics, "detail": detail}


def incremental_window(completed: Iterable[tuple[date, date]], requested: Window, overlap_days: int) -> Window:
    reached = requested.start
    for start, end in sorted(completed):
        if start > reached:
            break
        reached = max(reached, end)
    overlap = max(overlap_days, 1) if reached >= requested.end else overlap_days
    anchor = min(reached, requested.end)
    lookback = min(overlap, (anchor - requested.start).days)
    return Window(anchor - timedelta(days=lookback), requested.end)


def run_targets(store: Store, dataset: str, provider: str, targets: list[str], window: Window,
                ingest: Callable[[str, Window, str], Outcome], counters: Counters,
                *, resume: bool = True, incremental: bool = False, overlap_days: int = 14,
                checkpoint_scope: str = "remote", progress: Callable[[str], None] | None = None,
                unmapped: tuple[str, ...] = ()) -> dict:
    mode = f"{'incremental' if incremental else 'range'}:{checkpoint_scope}"
    run_id = begin_run(store, dataset, provider, {**asdict(window), "targets": targets, "mode": mode})
    started = time.perf_counter()
    counts = dict(targets=len(targets), succeeded=0, failed=0, partial=0, skipped=0, rows_seen=0)
    stopped = None
    status = "complete"
    try:
        for target in unmapped:
            store.issue(run_id, dataset, target, "warning", "missing_security_mapping", "Selected security has no SEC CIK")
        for index, target in enumerate(targets, start=1):
            exact = [dataset, provider, target, mode, window.start, window.end]
            checkpoint = store.db.execute("""
                SELECT status, actual_start, actual_end FROM ingestion_checkpoints
                WHERE dataset = ? AND provider = ? AND target = ? AND mode = ?
                  AND requested_start = ? AND requested_end = ?
            """, exact).fetchone()
            if resume and checkpoint and checkpoint[0] == "complete":
                counts["skipped"] += 1
                continue
            actual = window
            if resume and checkpoint:
                actual = Window(checkpoint[1], checkpoint[2])
            elif incremental:
                previous = store.db.execute("""
                    SELECT actual_start, actual_end FROM ingestion_checkpoints
                    WHERE dataset = ? AND provider = ? AND target = ? AND status = 'complete'
                      AND mode IN (?, ?)
                """, [dataset, provider, target, f"range:{checkpoint_scope}", f"incremental:{checkpoint_scope}"]).fetchall()
                actual = incremental_window(previous, window, overlap_days)
            if progress is not None:
                progress(f"[{index}/{len(targets)}] {dataset} {target} {actual.start} to {actual.end}")
            try:
                with store.transaction():
                    result = ingest(target, actual, run_id)
                    state = "partial" if result.code else "complete"
                    if result.code:
                        store.issue(run_id, dataset, target, "warning", result.code, result.detail or "Partial response")
                    save_checkpoint(store, exact, actual, state, result, run_id)
                counts["partial" if result.code else "succeeded"] += 1
                counts["rows_seen"] += result.rows
            except ProviderError as error:
                with store.transaction():
                    save_checkpoint(store, exact, actual, "failed", Outcome(0, error.code, str(error)), run_id)
                    store.issue(run_id, dataset, target, "error", error.code, str(error))
                counts["failed"] += 1
                if progress is not None:
                    progress(f"  {target} {error.code} {error}")
                if error.stop:
                    stopped = f"{error.code}: {error}"
                    break
        status = "paused" if stopped else "partial" if counts["failed"] or counts["partial"] or unmapped else "complete"
    except KeyboardInterrupt:
        status, stopped = "interrupted", "Interrupted by user"
        raise
    except Exception as error:
        status, stopped = "failed", f"{type(error).__name__}: {error}"
        raise
    finally:
        attempted = counts["succeeded"] + counts["failed"] + counts["partial"]
        metrics = {**counts, "pending": len(targets) - attempted - counts["skipped"],
                   "failed_or_partial_pct": round(100 * (counts["failed"] + counts["partial"]) / attempted, 4) if attempted else None,
                   "unmapped_securities": unmapped,
                   **asdict(counters), "runtime_seconds": round(time.perf_counter() - started, 4), "peak_rss_bytes": peak_rss_bytes()}
        summary = finish_run(store, run_id, status, metrics, stopped)
    return summary


def save_checkpoint(store: Store, exact: list, actual: Window, state: str, result: Outcome, run_id: str) -> None:
    store.db.execute("INSERT OR REPLACE INTO ingestion_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     [*exact, actual.start, actual.end, state, result.code, result.detail, result.rows, utc_now(), run_id])


def prices_ingestor(store: Store, provider: MarketDataProvider, securities: list[Security]):
    by_id = {row.security_id: row for row in securities}
    symbol_fields = {"yahoo": "yahoo_symbol", "market_history": "ticker", "alpaca": "ticker"}
    field = symbol_fields.get(provider.name)
    ambiguous = {row[0] for row in store.db.execute(f"""
        SELECT {field} FROM securities_master
        WHERE {field} IS NOT NULL GROUP BY {field} HAVING count(*) > 1
    """).fetchall()} if field else set()

    alpaca_existing = {row[0] for row in store.db.execute(
        "SELECT DISTINCT security_id FROM daily_prices WHERE provider='alpaca'"
    ).fetchall()} if provider.name == "alpaca" else set()

    def ingest(target: str, window: Window, run_id: str) -> Outcome:
        security = by_id[target]
        start = max(window.start, security.listing_date or window.start)
        if security.delisting_date is not None and security.delisting_date < start:
            return Outcome(0)
        end = min(window.end, security.delisting_date + timedelta(days=1)) if security.delisting_date else window.end
        if start >= end or not sessions(start, end):
            return Outcome(0)
        if field and getattr(security, field) in ambiguous:
            raise ProviderError("ambiguous_provider_symbol", f"{provider.name} symbol {getattr(security, field)} refers to multiple security IDs")
        market = provider.history(security, start, end)
        if market.provider_identifier and not store.bind_market_identifier(target, market.provider_identifier, market.source):
            raise ProviderError("provider_identifier_conflict", f"{provider.name} identifier conflicts with a previous security mapping")
        if market.excluded_gap_rows:
            store.issue(run_id, "daily_prices", target, "warning", "provider_gap_placeholders",
                        f"Excluded {market.excluded_gap_rows} provider-marked gap rows from {start} through {end} exclusive")
        first_window = provider.name == "alpaca" and target not in alpaca_existing
        rows, invalid = store.save_market(run_id, target, market, start, end, first_price_window=first_window)
        if first_window and market.prices:
            alpaca_existing.add(target)
        if invalid:
            return Outcome(rows, "invalid_market_keys", f"Excluded {invalid} conflicting or out-of-window observation keys")
        if not any(start <= price.session < end for price in market.prices):
            return Outcome(rows, "empty_price_history", "No price rows received for a window containing US trading sessions")
        if market.actions_complete is False:
            return Outcome(rows, "actions_incomplete", "Provider did not return a complete action payload")
        return Outcome(rows)

    return ingest


def filings_ingestor(store: Store, provider: FilingProvider):
    def ingest(target: str, window: Window, run_id: str) -> Outcome:
        result = provider.filings(int(target), window.start, window.end)
        count = store.save_filings(run_id, result)
        return Outcome(count, "partial_submissions_history", " | ".join(result.issues)) if result.issues else Outcome(count)
    return ingest


def fundamentals_ingestor(store: Store, provider: FundamentalProvider):
    def ingest(target: str, window: Window, run_id: str) -> Outcome:
        result = provider.facts(int(target), window.start, window.end)
        count = store.save_facts(run_id, result)
        return Outcome(count, "partial_company_facts", " | ".join(result.issues)) if result.issues else Outcome(count)
    return ingest
