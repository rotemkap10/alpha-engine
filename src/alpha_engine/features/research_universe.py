"""Reusable historical evidence from the retained archive. Never read numerical outcomes."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from math import isclose, isfinite
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import json
import re

import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.features.conditional_paths import VENUES, action_date, identity_ledger, read_checked
from alpha_engine.features.pead_evidence import digest
from alpha_engine.features.return_labels import Adjustment, Leg, Request, plan_window, path_reasons
from alpha_engine.features.source import grid, MARKET_PROVIDER, RAW_BASIS
from alpha_engine.insider.prospective_market import CoverPage
from alpha_engine.insider.text_pilot import read_body

POLICY = Path("config/phase5a_research_v1.json")
MOMENTUM = Path("config/phase3c_momentum_v1.json")
BENCHMARKS = {"SPY": "seed-spy", "IWM": "seed-iwm"}
DEVELOPMENT = date(2020, 1, 1)
LOCK = date(2023, 1, 1)
PREDICTOR_FIELDS = ("security_id", "cik", "ticker_label_current", "decision_session", "decision_at",
                    "market_observation_session", "start_session", "end_session",
                    "vendor_daily_median_dollar_volume_20", "start_payload_sha256", "end_payload_sha256")


@dataclass(frozen=True)
class Cover:
    day: date
    symbol: str
    venue: str
    share_class: str
    accession: str
    source_url: str
    sha256: str


@dataclass(frozen=True)
class Interval:
    security_id: str
    cik: int
    symbol: str
    first: Cover
    last: Cover

    def brackets(self, start, end):
        return self.first.day <= start <= end <= self.last.day

    @property
    def sources(self):
        return tuple(f"{point.source_url}#sha256={point.sha256}" for point in (self.first, self.last))


@dataclass(frozen=True)
class ActionWindow:
    first: date
    last: date
    evidence: tuple[str, ...]
    events: tuple[tuple[str, dict], ...]


def load(path):
    return json.loads(path.read_bytes())


def cover_claims(body, receipt, cik, source_hash):
    parsed = CoverPage()
    parsed.feed(body.decode("utf-8", errors="replace"))
    fields = {key: " ".join("".join(content).split()) for key, content in parsed.fields.items()}
    ciks = {int(value) for (name, _), value in fields.items()
            if name == "dei:entitycentralindexkey" and value.isdecimal()}
    if ciks != {cik}:
        return set()
    claims = set()
    for (name, context), title in fields.items():
        if name != "dei:security12btitle":
            continue
        symbol = fields.get(("dei:tradingsymbol", context))
        venue = fields.get(("dei:securityexchangename", context), "").upper()
        if not symbol or not venue:
            continue
        common = (re.search(r"\bcommon (stock|shares?)\b", title, re.I)
                  and not re.search(r"\b(warrants?|rights?|units?|preferred|depositary)\b", title, re.I))
        tagged_class = re.search(r"\b(class|series)\s+([a-z0-9]+)\b", title, re.I)
        share_class = (tagged_class[0].lower() if tagged_class else "unqualified_common") if common else "other"
        claims.add(Cover(date.fromisoformat(receipt["filed_date"]), symbol, VENUES.get(venue, venue),
                         share_class, receipt["accession"], receipt["document_url"], source_hash))
    return claims


def intervals_for(ref, claims):
    """Cover points bracket a conditional interval. Conflicting dated assertions split it."""
    groups = defaultdict(list)
    for point in set(claims):
        groups[point.day].append(point)
    result = []
    streak = []
    for _, points in sorted(groups.items()):
        current = [p for p in points if p.symbol == ref["ticker"] and p.venue == ref["exchange"]
                   and p.share_class != "other"]
        # A different ticker for the matching class, or conflicting use of the selected ticker,
        # is contrary evidence. Other explicitly distinct share classes may coexist.
        classes = {p.share_class for p in current}
        selected = current[0] if len(classes) == 1 else None
        conflict = selected and any((p.symbol == selected.symbol or p.share_class == selected.share_class)
                                    and (p.symbol, p.venue, p.share_class) !=
                                    (selected.symbol, selected.venue, selected.share_class) for p in points)
        if not selected or conflict or (streak and selected.share_class != streak[-1].share_class):
            if len(streak) >= 2:
                result.append(Interval(ref["security_id"], ref["cik"], ref["ticker"], streak[0], streak[-1]))
            streak = []
        if selected and not conflict:
            streak.append(min(current, key=lambda p: (p.accession, p.sha256)))
    if len(streak) >= 2:
        result.append(Interval(ref["security_id"], ref["cik"], ref["ticker"], streak[0], streak[-1]))
    return result


def retained_evidence(settings, references):
    reports = settings.data_dir / "reports"
    raw = settings.data_dir / "raw"
    source = reports / "phase4f"
    frozen = load(source / "path_audit.json")
    freeze = load(source / "formation_freeze.json")
    for name, key in (("sample.json", "sample_sha256"), ("cover_receipts.json", "cover_receipts_sha256"),
                      ("action_receipts.json", "action_receipts_sha256")):
        if digest(source / name) != frozen[key]:
            raise ValueError("Earlier market path evidence changed")
    if digest(source / "path_audit.json") != freeze["path_audit_sha256"]:
        raise ValueError("Earlier outcome-blind audit changed")
    initial_ids = {r["security_id"] for r in load(source / "sample.json")["sample"]}
    by_cik = defaultdict(set)
    full = {}
    for stage in ("phase4d", "phase4e"):
        for acc, receipt in load(reports / stage / "text_sources.json")["sources"].items():
            if receipt["status"] == "observed":
                if acc in full and receipt["payload_sha256"] != full[acc]["payload_sha256"]:
                    raise ValueError("Conflicting retained original filing vintages")
                full[acc] = receipt
    for receipt in load(source / "cover_receipts.json")["receipts"].values():
        if receipt["status"] != "observed":
            continue
        body = read_checked(raw / "phase4f_evidence", receipt)
        cik = receipt["issuer_cik"]
        by_cik[cik].update(cover_claims(body, receipt, cik, receipt["sha256"]))
    first = {r["security_id"]: intervals_for(r, by_cik[r["cik"]])
             for r in references.values() if r["security_id"] in initial_ids}

    for receipt in full.values():
        body = read_body(raw / "phase4d_text", receipt)
        cik = receipt["cik"]
        by_cik[cik].update(cover_claims(body, receipt, cik, receipt["payload_sha256"]))
    expanded = {r["security_id"]: intervals_for(r, by_cik[r["cik"]])
                for r in references.values() if by_cik.get(r["cik"])}

    actions = read_action_windows(source / "action_receipts.json", raw / "phase4f_evidence")
    extension = reports / "phase5a" / "benchmark_actions.json"
    if extension.is_file():
        for symbol, windows in read_action_windows(extension, raw / "phase5a_evidence").items():
            actions[symbol].extend(windows)
    return first, expanded, actions, full


def read_action_windows(receipt_path, raw):
    result = defaultdict(list)
    for group in load(receipt_path)["groups"]:
        if group["status"] != "complete_response":
            continue
        events = defaultdict(dict)
        sources = []
        next_token = None
        bounds = None
        symbols = set(group["symbols"])
        for receipt in group["receipts"]:
            url = urlsplit(receipt["url"])
            params = parse_qs(url.query)
            bounds_here = tuple(date.fromisoformat(params[k][0]) for k in ("start", "end"))
            if (url.scheme, url.netloc, url.path) != ("https", "data.alpaca.markets", "/v1/corporate-actions"):
                raise ValueError("Unexpected action source")
            if (set(params["symbols"][0].split(",")) != symbols or params["data_quality"] != ["all"]
                    or params.get("page_token", [None]) != [next_token] or (bounds and bounds != bounds_here)):
                raise ValueError("Action envelope mismatch")
            bounds = bounds_here
            page = json.loads(read_checked(raw, receipt))
            next_token = page.get("next_page_token")
            sources.append(f'{receipt["url"]}#sha256={receipt["sha256"]}')
            for kind, records in page["corporate_actions"].items():
                for item in records:
                    named = {value for key, value in item.items()
                             if isinstance(value, str) and (key == "symbol" or key.endswith("_symbol"))}
                    if not named:
                        raise ValueError("Action has no security attribution")
                    for symbol in symbols & named:
                        event_id = item.get("id") or json.dumps(item, sort_keys=True)
                        old = events[symbol].setdefault(event_id, (kind, item))
                        if old != (kind, item):
                            raise ValueError("Conflicting action in paginated response")
        if not bounds or next_token or not sources:
            raise ValueError("Action receipt lacks a complete response")
        for symbol in symbols:
            result[symbol].append(ActionWindow(*bounds, tuple(sources), tuple(events[symbol].values())))
    return result


def covering_action_window(windows, start, end):
    matches = [window for window in windows if window.first <= start <= end <= window.last]
    return max(matches, key=lambda w: (w.last-w.first, w.evidence)) if matches else None


def official_terms(events, start, end):
    splits = {}
    other = []
    for event in events:
        day = date.fromisoformat(event["market_session"]) if event["market_session"] else None
        if day and not start <= day <= end:
            continue
        kind = event["basis"]
        if kind == "cash_per_old_share":
            continue
        legs = [leg for leg in event["consideration_legs"] if leg["type"] == "share_ratio"]
        if kind == "new_shares_per_old_share" and day and len(legs) == 1 and event["source_ids"]:
            ratio = legs[0]["numerator"] / legs[0]["denominator"]
            previous = splits.setdefault(day, (ratio, event["event_id"], *event["source_ids"]))
            if not isclose(previous[0], ratio, rel_tol=1e-10):
                other.append("conflicting_official_split_terms")
        else:
            other.append("unresolved_independent_action_or_terminal_terms")
    return splits, other


def action_terms(window, official, start, end, *, formation):
    """Formation requires split-free raw predictor. Holding splits require two dated sources."""
    if not window:
        return (), ("action_coverage_unavailable",)
    splits, reasons = official_terms(official, start, end)
    applied = []
    seen = set()
    for kind, event in window.events:
        try:
            day = action_date(event)
        except (ValueError, TypeError):
            day = None
        ordinary = (kind == "cash_dividends" and
                    (event.get("special") is False or
                     (event.get("special") is None and event.get("sub_type") == "regular")))
        if ordinary and day:
            continue
        if not day:
            reasons.append("undated_provider_action")
            continue
        if not start <= day <= end:
            continue
        if kind in {"forward_splits", "reverse_splits"}:
            old, new = event.get("old_rate"), event.get("new_rate")
            valid = all(isinstance(x, (int, float)) and isfinite(x) and x > 0 for x in (old, new))
            match = splits.get(day)
            if formation:
                if day > start:
                    reasons.append("split_in_raw_ranking_window")
            elif day in seen or not valid or not match or not isclose(new/old, match[0], rel_tol=1e-10):
                reasons.append("split_ratio_not_independently_reconciled")
            elif day > start:
                if not event.get("id"):
                    reasons.append("provider_split_missing_reference")
                else:
                    applied.append(Adjustment(day, (event["id"], *match[1:]), new/old))
            seen.add(day)
        else:
            reasons.append("unresolved_provider_action_or_terminal_terms")
    if set(splits) - seen:
        reasons.append("split_absent_from_provider_action_response")
    return tuple(sorted(applied, key=lambda adj: adj.session)), tuple(sorted(set(reasons)))


@dataclass
class Universe:
    intervals: dict
    actions: dict
    official: dict
    halt_sessions: set

    def identity(self, sid, start, end):
        return next((interval for interval in self.intervals.get(sid, ()) if interval.brackets(start, end)), None)

    def leg(self, sid, symbol, window, *, interval=None, action_start=None):
        if not window.mature:
            return Leg(sid)
        identity = interval.sources if interval and interval.brackets(window.decision, window.exit) else ()
        if BENCHMARKS.get(symbol) == sid:
            identity = (f"phase1d_benchmark:{sid}:{symbol}",)
        action_scope = covering_action_window(self.actions.get(symbol, ()), action_start or window.entry, window.exit)
        changes, reasons = action_terms(action_scope, self.official.get(interval.cik, ()) if interval else (),
                                        window.entry, window.exit, formation=False)
        if not identity:
            reasons += ("outside_corroborated_issue_bookends",)
        if str(window.entry) in self.halt_sessions or str(window.exit) in self.halt_sessions:
            reasons += ("documented_halt_at_endpoint",)
        return Leg(sid, identity, action_scope.evidence if action_scope else (), changes, reasons)

    def formation(self, row):
        if not row["cik"]:
            return None, "issuer_unmapped"
        if not row["start_payload_sha256"] or not row["end_payload_sha256"]:
            return None, "missing_ranking_mark_provenance"
        liquidity = row["vendor_daily_median_dollar_volume_20"]
        if liquidity is None or not isfinite(liquidity) or not liquidity > 0:
            return None, "liquidity_proxy_unavailable"
        start, decision = row["start_session"], row["decision_session"]
        interval = self.identity(row["security_id"], start, decision)
        if not interval:
            return None, "insufficient_dated_issue_bookends"
        window = covering_action_window(self.actions.get(interval.symbol, ()), start, decision)
        _, reasons = action_terms(window, self.official.get(interval.cik, ()), start, decision, formation=True)
        return (None, reasons[0]) if reasons else (interval, None)


def market_presence(store, security_ids, mark, start):
    if mark not in ("open", "close"):
        raise ValueError("Unknown market-presence mark")
    observed = defaultdict(set)
    rows = store.db.execute(f"""
        SELECT security_id,session FROM daily_prices
        WHERE provider=? AND security_id IN (SELECT unnest(?::VARCHAR[]))
          AND session>=? AND session<? AND adjustment=? AND currency='USD'
          AND {mark}>0 AND isfinite({mark}) AND volume>0 AND isfinite(volume) AND payload_sha256 IS NOT NULL
    """, [MARKET_PROVIDER, sorted(security_ids), start, LOCK, RAW_BASIS]).fetchall()
    for sid, day in rows:
        observed[sid].add(day)
    return observed


def hold_presence(calendar, window, observed, sid):
    if not window.mature:
        return ()
    days, _, positions = calendar
    sessions = days[positions[window.entry]:positions[window.exit]+1]
    available = observed.get(sid, set())
    return tuple(label for label, missing in (
        ("entry_open_or_volume_missing", window.entry not in available),
        ("exit_open_or_volume_missing", window.exit not in available),
        ("interior_open_or_volume_missing", any(day not in available for day in sessions[1:-1])),
    ) if missing)
