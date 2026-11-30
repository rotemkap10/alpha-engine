"""Read the approved local cohort and align market inputs to XNYS sessions."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
import json

import exchange_calendars as calendars
import numpy as np

from alpha_engine.features.market import MarketSeries

BENCHMARKS = ("SPY", "IWM")
MARKET_PROVIDER = "alpaca"
RAW_BASIS = "alpaca_sip_raw_ny_daily_vendor_volume"
QUARANTINE = ("unresolved_halt_overlap", "outside_historical_scope", "registered_fund_reference")
MARKET_CLOCK = "xnys_next_session_open_proxy"
FUND_SOURCE = "sec_normalized_v1"


def resolve_targets(store, data_dir, symbols=None, limit=None):
    by_id = {security.security_id: security for security in store.securities()}
    path = Path(data_dir) / "reports" / "phase1d_alpaca_cohort.json"
    cohort = json.loads(path.read_text()) if path.is_file() else None
    if cohort is not None:
        if len(set(cohort)) != len(cohort) or set(cohort) - by_id.keys():
            raise ValueError("Invalid Phase 1D cohort manifest")
        by_id = {key: by_id[key] for key in cohort}
    elif not symbols:
        raise ValueError("Supply --symbols or restore the Phase 1D cohort manifest")
    benchmarks = {s.ticker: s for s in by_id.values() if s.benchmark and s.ticker in BENCHMARKS}
    if symbols:
        selected = []
        for symbol in dict.fromkeys(s.strip() for s in symbols.split(",") if s.strip()):
            matches = [s for s in by_id.values() if s.security_id == symbol or s.ticker.upper() == symbol.upper()]
            if not matches and cohort is not None and (Path(data_dir) / "reports" / "phase1d_sec_cohort.json").is_file():
                matches = [s for s in resolve_sec_targets(store, data_dir)
                           if s.security_id == symbol or s.ticker.upper() == symbol.upper()]
            if len(matches) != 1:
                raise ValueError(f"Unknown, out-of-cohort or ambiguous security {symbol!r}")
            selected.append(matches[0])
        if not selected:
            raise ValueError("Supply at least one symbol or security ID")
    else:
        selected = [s for s in by_id.values() if not s.benchmark]
    if not symbols or limit is not None:
        selected = [s for s in selected if not s.benchmark][:limit] + list(benchmarks.values())
    return selected, benchmarks


def table_exists(store, table):
    return bool(store.db.execute("SELECT 1 FROM information_schema.tables WHERE table_name=?", [table]).fetchone())


@lru_cache(maxsize=16)
def grid(start: date, end: date):
    exchange = calendars.get_calendar("XNYS", start=str(start - timedelta(days=7)), end=str(end + timedelta(days=14)))
    schedule = exchange.schedule
    stamps = schedule.index
    opens = schedule["open"]
    left = stamps.searchsorted(start.isoformat())
    right = stamps.searchsorted(end.isoformat())
    days = tuple(d.date() for d in stamps[left:right])
    next_opens = tuple(stamp.to_pydatetime() for stamp in opens.iloc[left + 1:right + 1])
    return days, next_opens, {day: index for index, day in enumerate(days)}


def as_aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("An ISO 8601 timestamp with an explicit UTC offset is required")
    return value.astimezone(UTC)


def partition(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row)
    return grouped


@dataclass
class MarketInputs:
    bars: dict
    revisions: dict
    actions: dict
    issues: dict
    identities: dict



def market_inputs(store, targets, start, end, *, daily_fields=("open", "high", "low", "close", "volume")):
    if not daily_fields or not set(daily_fields) <= {"open", "high", "low", "close", "volume"}:
        raise ValueError("Unsupported market source projection")
    projection = ",".join(daily_fields)
    args = [list(targets)]
    selected = "security_id IN (SELECT unnest(?::VARCHAR[]))"
    bars = store.query(f"""
        SELECT security_id,session,{projection},adjustment,currency,source_url,payload_sha256
        FROM daily_prices WHERE {selected} AND provider=? AND session>=? AND session<?
        ORDER BY security_id,session
    """, [*args, MARKET_PROVIDER, start, end])
    changes = store.query(f"""
        SELECT security_id,session,revision_id,before_values,after_values,detected_at
        FROM market_revisions WHERE {selected} AND provider=? AND dataset='daily_prices'
          AND session>=? AND session<? ORDER BY security_id,detected_at,revision_id
    """, [*args, MARKET_PROVIDER, start, end])
    actions = store.query(f"""
        SELECT security_id,session,provider,action_type,value,source_url,payload_sha256,ingested_at
        FROM corporate_actions WHERE {selected} AND session<? ORDER BY security_id,session,provider,action_type
    """, [*args, end])
    issues = store.query("""
        SELECT DISTINCT target,period,code FROM data_quality_issues
        WHERE target IN (SELECT unnest(?::VARCHAR[])) AND code IN (SELECT unnest(?::VARCHAR[]))
        ORDER BY target,period,code
    """, [*args, list(QUARANTINE)])
    identities = store.query(f"""
        SELECT DISTINCT security_id,identifier,valid_from,valid_to FROM security_identifiers
        WHERE {selected} AND scheme='ticker' ORDER BY security_id,valid_from,valid_to,identifier
    """, args)
    return MarketInputs(partition(bars, "security_id"), partition(changes, "security_id"),
                        partition(actions, "security_id"), partition(issues, "target"), partition(identities, "security_id"))


@dataclass
class AlignedMarket:
    series: MarketSeries
    rows: dict
    known_since: dict
    exclusions: tuple[str, ...]
    off_calendar: int


def align_market(inputs, target, calendar, cutoff=None, *, start=None, end=None):
    days, _, index = calendar
    rows = {row["session"]: row for row in inputs.bars[target]}
    known_since = {}
    # Undo corrections in reverse discovery order. The raw archival bar has only the
    # modelled daily availability clock. Its historical retrieval date is provenance.
    for row in reversed(inputs.revisions[target]):
        day = row["session"]
        if cutoff is not None and row["detected_at"] >= cutoff:
            rows[day] = {**json.loads(row["before_values"]), "session": day}
        else:
            known_since[day] = max(known_since.get(day, row["detected_at"]), row["detected_at"])

    arrays = {field: np.full(len(days), np.nan) for field in ("close", "high", "low", "volume")}
    excluded = np.zeros(len(days), dtype=bool)
    split = excluded.copy()
    identity = excluded.copy()
    exclusions = set()
    for period_issue in inputs.issues[target]:
        period = period_issue["period"]
        exclusions.add(period_issue["code"])
        if period is None:
            excluded[:] = True
        elif period in index:
            excluded[index[period]] = True
    mappings = inputs.identities[target]
    if len({m["identifier"] for m in mappings}) > 1:
        if any(m["valid_from"] is None and m["valid_to"] is None for m in mappings):
            excluded[:] = True
            exclusions.add("unresolved_ticker_identity")
        else:
            for mapping in mappings:
                for boundary in (mapping["valid_from"], mapping["valid_to"]):
                    position = np.searchsorted(days, boundary) if boundary is not None else len(days)
                    if position < len(days):
                        identity[position] = True

    action_break = excluded.copy()
    for action in inputs.actions[target]:
        if cutoff is not None and action["ingested_at"] >= cutoff:
            continue
        if action["session"] in index:
            position = index[action["session"]]
            kinds = {"split", "stock_split", "reverse_split", "reverse_stock_split"}
            if action["action_type"].lower() in kinds:
                split[position] = True
            elif action["action_type"].lower() not in {"dividend", "cash_dividend"}:
                action_break[position] = True
            known_since[action["session"]] = max(
                known_since.get(action["session"], action["ingested_at"]), action["ingested_at"])

    off_calendar = 0
    present = np.zeros(len(days), dtype=bool)
    for day, row in rows.items():
        position = index.get(day)
        if position is None:
            off_calendar += int((start is None or day >= start) and (end is None or day < end))
            continue
        present[position] = True
        if row["adjustment"] != RAW_BASIS or row["currency"] != "USD":
            excluded[position] = True
            exclusions.add("incompatible_market_source")
            continue
        for key, array in arrays.items():
            if row.get(key) is not None:
                array[position] = row[key]

    series = MarketSeries(**arrays, price_basis="raw_price", volume_basis="vendor_daily_volume",
                          verified=False, split_before=split, identity_break=identity, excluded=excluded, present=present, action_break=action_break)
    return AlignedMarket(series, rows, known_since, tuple(sorted(exclusions)), off_calendar)


def fundamental_inputs(store, ciks, *, mode, cutoff):
    clock = "verified_available_at" if mode == "strict" else "coalesce(verified_available_at,acceptance_proxy_at)"
    rows = []
    if table_exists(store, FUND_SOURCE):
        rows = store.query(f"""
            SELECT cik,version_id,metric,fiscal_year,fiscal_quarter,period_kind,period_start,period_end,
                   unit,value,accession,calendar_accession,method,vintage,verified_available_at,
                   acceptance_proxy_at,input_concepts
            FROM {FUND_SOURCE} WHERE cik IN (SELECT unnest(?::BIGINT[]))
              AND period_kind='quarter' AND {clock} < ?
            ORDER BY cik, {clock}, version_id
        """, [list(ciks), cutoff])
    events = store.query("""
        SELECT * FROM earnings_events WHERE cik IN (SELECT unnest(?::BIGINT[]))
        ORDER BY cik,announcement_at,event_id
    """, [list(ciks)])
    actions = store.query("""
        SELECT DISTINCT s.cik,a.session,a.ingested_at FROM corporate_actions a
        JOIN securities_master s USING (security_id) WHERE s.cik IN (SELECT unnest(?::BIGINT[]))
          AND lower(a.action_type) IN ('split','stock_split','reverse_split','reverse_stock_split')
          AND a.ingested_at < ?
        ORDER BY s.cik,a.session,a.ingested_at
    """, [list(ciks), cutoff])
    return partition(rows, "cik"), partition(events, "cik"), partition(actions, "cik")


def market_signatures(store, targets, first, through):
    """Bounded change detection over normalized values, identifiers and vintages."""
    ids = list(targets)
    query = """
    WITH ids AS (SELECT unnest($ids::VARCHAR[]) AS id), components AS (
        SELECT security_id AS id, 'bars' AS family, count(*) AS n,
               bit_xor(hash(session,open,high,low,close,volume,adj_close,adjustment,currency,source_url,payload_sha256)) AS digest
        FROM daily_prices WHERE security_id IN (SELECT id FROM ids) AND provider=$provider
          AND session >= $first AND session < $through GROUP BY 1
        UNION ALL
        SELECT security_id, 'revisions', count(*), bit_xor(hash(revision_id,session,before_values,after_values,detected_at))
        FROM market_revisions WHERE security_id IN (SELECT id FROM ids) AND dataset='daily_prices'
          AND provider=$provider AND session >= $first AND session < $through GROUP BY 1
        UNION ALL
        SELECT security_id, 'actions', count(*), bit_xor(hash(provider,session,action_type,value,split_numerator,
                                                             split_denominator,source_url,payload_sha256,ingested_at))
        FROM corporate_actions WHERE security_id IN (SELECT id FROM ids) AND session < $through GROUP BY 1
        UNION ALL
        SELECT target, 'issues', count(*), bit_xor(hash(period,code))
        FROM (SELECT DISTINCT target,period,code FROM data_quality_issues
              WHERE target IN (SELECT id FROM ids) AND code IN (SELECT unnest($issue_codes::VARCHAR[]))
                AND (period IS NULL OR period < $through)) GROUP BY 1
        UNION ALL
        SELECT security_id, 'ticker', count(*), bit_xor(hash(identifier,valid_from,valid_to))
        FROM (SELECT DISTINCT security_id,identifier,valid_from,valid_to FROM security_identifiers
              WHERE security_id IN (SELECT id FROM ids) AND scheme='ticker') GROUP BY 1
    ) SELECT id,family,n,digest FROM components ORDER BY id,family
    """
    rows = store.db.execute(query, {"ids": ids, "first": first, "through": through,
                                    "provider": MARKET_PROVIDER, "issue_codes": list(QUARANTINE)}).fetchall()
    result = defaultdict(list)
    for key, family, n, digest in rows:
        result[key].append((family, n, digest))
    return result


def resolve_sec_targets(store, data_dir):
    """Use the prior SEC acquisition universe and quarantine out-of-scope funds."""
    manifest = Path(data_dir) / "reports" / "phase1d_sec_cohort.json"
    if not manifest.is_file() or not table_exists(store, FUND_SOURCE):
        raise ValueError("--all-sec-issuers requires the local Phase 1D SEC cohort and normalization")
    planned = {r["cik"]: r["security_id"] for r in json.loads(manifest.read_text())}
    normalized = {row[0] for row in store.db.execute(
        f"SELECT DISTINCT cik FROM {FUND_SOURCE} WHERE period_kind='quarter'").fetchall()}
    return sorted((s for s in store.securities() if s.cik in normalized and planned.get(s.cik) == s.security_id
                   and not s.benchmark and s.security_type == "common_stock"), key=lambda s: s.cik)
