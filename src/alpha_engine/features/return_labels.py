"""Research labels on registered exchange sessions with explicit evidence and censoring."""
from dataclasses import dataclass
from datetime import date
from math import isfinite, prod
from typing import Literal

import pyarrow as pa

from alpha_engine.features.regimes import HOLDOUT_START
from alpha_engine.features.source import MARKET_PROVIDER, RAW_BASIS

STANDARD_HORIZONS = (5, 20, 60, 90)
MOMENTUM_HORIZON = 63
Mark = Literal["open", "close"]
Basis = Literal["split_adjusted_price", "total_return"]


@dataclass(frozen=True)
class Window:
    decision: date
    horizon: int
    entry: date | None
    exit: date | None
    maturity: date | None

    @property
    def mature(self):
        return bool(self.entry and self.exit and self.maturity
                    and self.decision < self.entry < self.exit < self.maturity < HOLDOUT_START)


def plan_window(calendar, decision, horizon, *, momentum=False):
    allowed = (MOMENTUM_HORIZON,) if momentum else STANDARD_HORIZONS
    if horizon not in allowed:
        raise ValueError("Horizon has no matching registration")
    days, _, index = calendar
    entry = index[decision] + 1
    exit_ = entry + horizon
    def day(n):
        return days[n] if n < len(days) else None
    return Window(decision, horizon, day(entry), day(exit_), day(exit_ + 1))


@dataclass(frozen=True)
class Adjustment:
    session: date
    sources: tuple[str, ...]
    new_shares_per_old_share: float = 1.0
    cash_per_post_action_share: float = 0.0

    def __post_init__(self):
        if (not self.sources or not isfinite(self.new_shares_per_old_share)
                or self.new_shares_per_old_share <= 0 or not isfinite(self.cash_per_post_action_share)
                or self.cash_per_post_action_share < 0):
            raise ValueError("Invalid adjustment economics or provenance")


@dataclass(frozen=True)
class Leg:
    security_id: str
    identity_sources: tuple[str, ...] = ()
    action_sources: tuple[str, ...] = ()
    adjustments: tuple[Adjustment, ...] = ()
    censors: tuple[str, ...] = ()
    complete_total_return_evidence: bool = False


@dataclass(frozen=True)
class Request:
    window: Window
    asset: Leg
    benchmark: Leg
    basis: Basis
    mark: Mark = "open"
    round_trip_bps: tuple[int, ...] = (0, 40, 75, 150)

    def __post_init__(self):
        if self.mark not in ("open", "close") or self.basis not in ("split_adjusted_price", "total_return"):
            raise ValueError("Unsupported mark or return convention")
        if self.window.horizon not in (*STANDARD_HORIZONS, MOMENTUM_HORIZON):
            raise ValueError("Unsupported holding horizon")
        if any(not isfinite(bps) or not 0 <= bps < 10_000 for bps in self.round_trip_bps):
            raise ValueError("Invalid cost in basis points")


def path_reasons(request):
    if not request.window.mature:
        return ("maturity_censored_by_holdout_or_invalid",)
    reasons = []
    for name, leg in (("asset", request.asset), ("benchmark", request.benchmark)):
        reasons.extend(f"{name}:{reason}" for reason in leg.censors)
        if not leg.identity_sources or not leg.action_sources:
            reasons.append(f"{name}:missing_identity_or_action_evidence")
        if request.basis == "total_return" and not leg.complete_total_return_evidence:
            reasons.append(f"{name}:distribution_or_terminal_economics_unverified")
        if len({change.session for change in leg.adjustments}) != len(leg.adjustments):
            raise ValueError("Same-session terms require one reconciled economic record")
        if any(not request.window.entry < change.session <= request.window.exit for change in leg.adjustments):
            raise ValueError("Adjustment falls outside the holding window")
    return tuple(reasons)


def mark_sessions(request, leg):
    days = {request.window.entry, request.window.exit}
    if request.basis == "total_return":
        days.update(x.session for x in leg.adjustments if x.cash_per_post_action_share)
    return days


def marks(store, requests, *, numeric):
    """Project source-backed marks or their boolean presence on mature permitted paths only."""
    if not store.read_only:
        raise ValueError("Research labels require a read-only store")
    keys = {(leg.security_id, day, req.mark)
            for req in requests if not path_reasons(req) for leg in (req.asset, req.benchmark)
            for day in mark_sessions(req, leg)}
    if not keys:
        return {}
    table = pa.Table.from_pylist([{"sid": sid, "session": day, "mark": mark} for sid, day, mark in sorted(keys)])
    store.db.register("research_label_keys", table)
    projection = ", mark_price, source_url, payload_sha256, retrieved_at" if numeric else ""
    try:
        rows = store.query(f"""
            SELECT security_id,session,mark{projection} FROM (
                SELECT p.security_id,p.session,k.mark,
                       CASE k.mark WHEN 'open' THEN p.open ELSE p.close END AS mark_price,
                       p.source_url,p.payload_sha256,p.retrieved_at
                FROM research_label_keys k JOIN daily_prices p
                  ON p.security_id=k.sid AND p.session=k.session
                WHERE p.session<? AND p.provider=? AND p.adjustment=? AND p.currency='USD'
                  AND p.volume>0 AND isfinite(p.volume) AND p.payload_sha256 IS NOT NULL
            ) WHERE mark_price>0 AND isfinite(mark_price)
        """, [HOLDOUT_START, MARKET_PROVIDER, RAW_BASIS])
    finally:
        store.db.unregister("research_label_keys")
    return {(row["security_id"], row["session"], row["mark"]): row for row in rows}


def leg_return(request, leg, selected_marks):
    window = request.window
    price = lambda day: selected_marks[(leg.security_id, day, request.mark)]["mark_price"]
    factors = prod(change.new_shares_per_old_share for change in leg.adjustments)
    if request.basis == "total_return":
        factors *= prod(1 + change.cash_per_post_action_share / price(change.session)
                        for change in leg.adjustments if change.cash_per_post_action_share)
    return price(window.exit) / price(window.entry) * factors - 1


def evaluate(store, requests, *, registered_windows):
    """Materialize exactly the requests frozen by an experiment before any numerical read."""
    requests = tuple(requests)
    if requests != tuple(registered_windows):
        raise ValueError("Requested labels do not match the registered windows")
    selected = marks(store, requests, numeric=True)
    result = []
    for req in requests:
        reasons = path_reasons(req)
        if reasons:
            result.append({"status": "censored", "reasons": reasons, "window": req.window})
            continue
        missing = [(leg.security_id, day, req.mark) for leg in (req.asset, req.benchmark)
                   for day in sorted(mark_sessions(req, leg)) if (leg.security_id, day, req.mark) not in selected]
        if missing:
            result.append({"status": "missing", "missing_marks": missing, "window": req.window})
            continue
        asset, benchmark = (leg_return(req, leg, selected) for leg in (req.asset, req.benchmark))
        result.append({"status": "observed", "asset": asset, "benchmark": benchmark, "excess": asset-benchmark,
                       "basis": req.basis, "window": req.window, "mark": req.mark, "legs": (req.asset, req.benchmark),
                       "marks": [selected[(leg.security_id, day, req.mark)] for leg in (req.asset, req.benchmark)
                                 for day in sorted(mark_sessions(req, leg))],
                       "asset_net_round_trip": {bps: asset-bps/10_000 for bps in req.round_trip_bps}})
    return result
