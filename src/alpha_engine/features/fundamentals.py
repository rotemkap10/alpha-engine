"""Sparse, point-in-time features derived from issuer-scoped SEC normalized vintages."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from itertools import groupby
from math import isfinite, log
from statistics import stdev
from typing import Any


VERIFIED = "verified_availability"
PROXY = "sec_acceptance_proxy"
EPS_UNKNOWN = "eps_split_coverage_unverified"
EPS_SCALE_BREAK = "suspect_eps_scale_discontinuity"
EPS_MIN_COMPARED = 0.10
EPS_SCALE_MIN = log(1.8)
EPS_SCALE_TOLERANCE = log(1.02)
DAY = timedelta(days=1)


@dataclass(frozen=True, slots=True)
class FundamentalSnapshot:
    fiscal_year: int
    fiscal_quarter: int
    period_end: date
    available_at: datetime
    availability_classification: str
    values: dict[str, float | None]
    provenance: dict[str, tuple[str, ...]]
    flags: dict[str, tuple[str, ...]]
    feature_clocks: dict[str, str]
    event: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Observation:
    position: int
    metric: str
    value: float
    unit: str
    start: date | None
    end: date
    accession: str
    calendar_accession: str
    version_id: str
    concepts: tuple[str, ...]
    method: str
    vintage: str
    clock: datetime
    clock_basis: str
    proxy_at: datetime | None
    eps_epoch: datetime | None = None
    eps_scale_lineage: tuple[str, ...] = ()

    @property
    def original(self) -> bool:
        return self.vintage == "current_period" and self.accession == self.calendar_accession

    @property
    def comparable_basis(self) -> tuple:
        # Cumulative and standalone flow calculations may be compared when
        # their underlying concepts, units and normalized quarter agree.
        return self.unit, tuple(dict.fromkeys(self.concepts))

    @property
    def accounting_key(self) -> tuple:
        return self.value, self.start, self.end, self.comparable_basis, self.clock_basis


@dataclass(frozen=True, slots=True)
class Result:
    value: float | None
    version_ids: tuple[str, ...]
    flags: tuple[str, ...]
    clock_basis: str


FeatureInputs = tuple[tuple[str, int], ...]
Formula = Callable[[tuple[Observation, ...], float], tuple[float | None, str | None]]


@dataclass(frozen=True, slots=True)
class Recipe:
    inputs: FeatureInputs
    formula: Formula
    eps_comparison: bool = False


FUNDAMENTAL: dict[str, dict] = {}
RECIPES: dict[str, Recipe] = {}


def register(name: str, description: str, formula: str, units: str, lookback: int,
             inputs: FeatureInputs, function: Formula, *, eps_comparison: bool = False,
             limitations: str = "") -> None:
    FUNDAMENTAL[name] = dict(
        group="fundamental", description=description, formula=formula, inputs=[f"{metric}(t{offset:+})" for metric, offset in inputs],
        units=units, lookback=lookback, minimum=len(inputs),
        availability_policy="Latest eligible input clock, strictly before a research cutoff",
        corporate_action_requirements=("Verified EPS comparability in strict mode. Exploratory unknown split coverage is flagged; "
                                      "windows crossing a known split or a suspicious scale discontinuity are excluded."
                                    if eps_comparison else "No per-share comparison"),
        missing_data_policy="Null if a required normalized input, fiscal boundary, or accounting basis is unsupported",
        numerical_policy="Finite arithmetic, positive ratio denominator above the configured floor; growth rejects a negative current value",
        limitations=limitations,
    )
    RECIPES[name] = Recipe(inputs, function, eps_comparison)


def fiscal_sequence(observations: tuple[Observation, ...]) -> bool:
    return all(later.start == earlier.end + DAY and 70 <= (later.end - earlier.end).days <= 110
               for earlier, later in zip(observations, observations[1:]))


def seasonal_period(earlier: Observation, later: Observation) -> bool:
    return 350 <= (later.end - earlier.end).days <= 385


def aligned(left: Observation, right: Observation, *, instant: bool = False) -> bool:
    return left.unit == right.unit and left.end == right.end and (instant or left.start == right.start)


def ratio(numerator: float, denominator: float, floor: float) -> tuple[float | None, str | None]:
    if denominator < 0:
        return None, "nonpositive_denominator"
    if denominator <= floor:
        return None, "small_denominator"
    return numerator / denominator, None


def single_value(items: tuple[Observation, ...], _floor: float) -> tuple[float, None]:
    return items[0].value, None


def seasonal_change(proportional: bool) -> Formula:
    def calculate(items, floor):
        current, previous = items
        if current.comparable_basis != previous.comparable_basis:
            return None, "incompatible_accounting_basis"
        if not seasonal_period(previous, current):
            return None, "nonstandard_fiscal_period"
        if not proportional:
            return current.value - previous.value, None
        if current.value < 0:
            return None, "negative_current_growth_input"
        return ratio(current.value - previous.value, previous.value, floor)
    return calculate


def acceleration(proportional: bool) -> Formula:
    change = seasonal_change(proportional)

    def calculate(items, floor):
        current, previous, current_base, previous_base = items
        if not (fiscal_sequence((previous, current)) and fiscal_sequence((previous_base, current_base))):
            return None, "nonconsecutive_fiscal_quarters"
        present, cause = change((current, current_base), floor)
        prior, prior_cause = change((previous, previous_base), floor)
        if cause or prior_cause:
            return None, cause or prior_cause
        return present - prior, None
    return calculate


def margin(items: tuple[Observation, ...], floor: float) -> tuple[float | None, str | None]:
    numerator, revenue = items
    if not aligned(numerator, revenue):
        return None, "incompatible_accounting_basis"
    return ratio(numerator.value, revenue.value, floor)


def margin_change(items: tuple[Observation, ...], floor: float) -> tuple[float | None, str | None]:
    numerator, revenue, prior_numerator, prior_revenue = items
    if (numerator.comparable_basis != prior_numerator.comparable_basis
            or revenue.comparable_basis != prior_revenue.comparable_basis):
        return None, "incompatible_accounting_basis"
    if not seasonal_period(prior_revenue, revenue):
        return None, "nonstandard_fiscal_period"
    current, reason = margin((numerator, revenue), floor)
    prior, prior_reason = margin((prior_numerator, prior_revenue), floor)
    if reason or prior_reason:
        return None, reason or prior_reason
    return current - prior, None


def balance(proportional: bool) -> Formula:
    def calculate(items, floor):
        debt, other = items
        if not aligned(debt, other, instant=True) or debt.accession != other.accession:
            return None, "incompatible_balance_sheet_vintage"
        if debt.value < 0 or (not proportional and other.value < 0):
            return None, "invalid_balance_sheet_input"
        if proportional:
            return ratio(debt.value, other.value, floor)
        return debt.value - other.value, None
    return calculate


def trailing_total(items: tuple[Observation, ...], _floor: float) -> tuple[float | None, str | None]:
    if not fiscal_sequence(items):
        return None, "nonconsecutive_fiscal_quarters"
    if any(item.comparable_basis != items[0].comparable_basis for item in items[1:]):
        return None, "incompatible_accounting_basis"
    return sum(item.value for item in items), None


for name, metric, description, units, proportional in (
    ("revenue_yoy_growth", "revenue", "Revenue year-over-year growth", "ratio", True),
    ("revenue_yoy_change", "revenue", "Absolute year-over-year change in revenue", "USD", False),
    ("net_income_yoy_growth", "net_income", "Net income year-over-year growth on a positive base", "ratio", True),
    ("diluted_eps_yoy_change", "diluted_eps", "Year-over-year change in diluted EPS", "USD/share", False),
    ("diluted_eps_yoy_growth", "diluted_eps", "Diluted EPS year-over-year growth on a positive base", "ratio", True),
    ("free_cash_flow_yoy_growth", "free_cash_flow", "Free cash flow year-over-year growth on a positive base", "ratio", True),
):
    register(name, description, "(X(t) − X(t−4)) / X(t−4)" if proportional else "X(t) − X(t−4)",
             units, 5, ((metric, 0), (metric, -4)), seasonal_change(proportional),
             eps_comparison=metric == "diluted_eps", limitations="Year-over-year endpoints must have compatible accounting concepts.")

for name, metric, description, units, proportional in (
    ("revenue_acceleration", "revenue", "Quarter-to-quarter change in year-over-year revenue growth", "ratio", True),
    ("earnings_acceleration", "diluted_eps", "Quarter-to-quarter change in the year-over-year diluted EPS difference", "USD/share", False),
):
    register(name, description, "year_over_year_change(t) − year_over_year_change(t−1)", units, 6,
             ((metric, 0), (metric, -1), (metric, -4), (metric, -5)), acceleration(proportional),
             eps_comparison=metric == "diluted_eps")

for metric, name in (("operating_income", "operating_margin"), ("net_income", "net_margin"),
                     ("free_cash_flow", "free_cash_flow_margin")):
    register(name, f"{metric.replace('_', ' ').capitalize()} divided by revenue", f"{metric}(t) / revenue(t)", "ratio", 1,
             ((metric, 0), ("revenue", 0)), margin, limitations="Sources may be different eligible filings for the same quarter.")
    if metric != "free_cash_flow":
        register(f"{name}_yoy_change", f"Year-over-year change in {name.replace('_', ' ')}",
                 f"{name}(t) − {name}(t−4)", "ratio difference", 5,
                 ((metric, 0), ("revenue", 0), (metric, -4), ("revenue", -4)), margin_change)

for name, metric, description in (
    ("quarterly_operating_cash_flow", "operating_cash_flow", "Quarterly operating cash flow"),
    ("quarterly_capital_expenditure", "capital_expenditures", "Quarterly cash payments to acquire property, plant and equipment"),
    ("quarterly_free_cash_flow", "free_cash_flow", "Quarterly same-filing operating cash flow less PPE cash payments"),
    ("cash", "cash", "Reported quarter-end cash and cash equivalents"),
    ("debt", "debt", "Reported quarter-end covered long-term debt"),
):
    register(name, description, f"{metric}(t)", "USD", 1, ((metric, 0),), single_value,
             limitations="Debt coverage follows the selected SEC tag and omits obligations outside that accounting scope." if metric == "debt" else "")

register("net_debt", "Covered long-term debt less cash and cash equivalents", "debt(t) − cash(t)", "USD", 1,
         (("debt", 0), ("cash", 0)), balance(False), limitations="Requires both values from the same filing.")
register("debt_to_equity", "Covered long-term debt relative to positive stockholders' equity", "debt(t) / equity(t)", "ratio", 1,
         (("debt", 0), ("equity", 0)), balance(True), limitations="Requires both values from the same filing.")

for metric in ("revenue", "net_income", "operating_cash_flow", "capital_expenditures", "free_cash_flow", "diluted_eps"):
    eps = metric == "diluted_eps"
    name = "trailing_four_quarter_diluted_eps_sum" if eps else f"ttm_{metric}"
    register(name, f"Sum of the last four standalone quarters of {metric.replace('_', ' ')}",
             f"sum({metric}(t−3), …, {metric}(t))", "USD/share" if eps else "USD", 4,
             tuple((metric, offset) for offset in range(-3, 1)), trailing_total, eps_comparison=eps,
             limitations="Quarterly EPS uses varying weighted shares. The sum is an approximation with a different basis from annual EPS." if eps else "")

FUNDAMENTAL["sue"] = dict(
    group="sue", description="Standardized unexpected diluted EPS using a seasonal random walk",
    formula="(EPS(t) − EPS(t−4)) / sample_stdev(EPS(q) − EPS(q−4), q = t−w, …, t−1)",
    inputs=["standalone diluted EPS", "original release or documented SEC proxy", "available EPS vintage history"],
    units="dimensionless", lookback=13, minimum=13,
    availability_policy="The EPS surprise denominator and expectation use only vintages strictly before the event. The numerator uses the event EPS.",
    corporate_action_requirements=("Verified EPS comparability in strict mode. Unknown split coverage is flagged in exploratory mode. "
                                   "Known splits and suspicious scale discontinuities exclude incompatible EPS windows."),
    missing_data_policy="Require an original current-period filing and a full consecutive history; later comparisons alone cannot create an original event.",
    numerical_policy="Require finite sample standard deviation above the configured floor. Use the observed surprise without mean centering.",
    limitations="A statistical EPS baseline. An SEC-acceptance result describes a filing event when separately verified public release time is missing.",
)

TRIGGERS = defaultdict(list)
for feature, recipe in RECIPES.items():
    for metric, offset in recipe.inputs:
        TRIGGERS[metric].append((feature, -offset))


def aware(value: Any) -> bool:
    return isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() is not None


def observations(rows: Iterable[Mapping], mode: str, metrics: set[str]) -> list[Observation]:
    result = []
    for row in rows:
        if row["period_kind"] != "quarter" or row["metric"] not in metrics:
            continue
        clock = row["verified_available_at"]
        basis = VERIFIED
        proxy = row["acceptance_proxy_at"]
        if clock is None and mode == "exploratory":
            clock, basis = proxy, PROXY
        if not aware(clock) or clock.date() < row["period_end"]:
            continue
        start = row["period_start"]
        metric = row["metric"]
        if metric in {"cash", "debt", "equity"}:
            if start is not None:
                continue
        elif start is None or not 70 <= (row["period_end"] - start).days + 1 <= 110:
            continue
        if metric == "diluted_eps" and (row["method"] != "reported_standalone" or row["unit"] != "USD/shares"
                                         or tuple(row["input_concepts"]) != ("EarningsPerShareDiluted",)):
            continue
        if metric != "diluted_eps" and row["unit"] != "USD":
            continue
        value = float(row["value"])
        if not isfinite(value):
            continue
        result.append(Observation(
            row["fiscal_year"] * 4 + row["fiscal_quarter"] - 1,
            metric, value, row["unit"], row["period_start"], row["period_end"], row["accession"],
            row["calendar_accession"], row["version_id"], tuple(row["input_concepts"]), row["method"],
            row["vintage"], clock, basis, proxy if aware(proxy) else None,
        ))
    return sorted(result, key=lambda obs: (obs.clock, obs.accession, obs.version_id))


def detect_eps_scale(latest: Iterable[Observation], active: dict[tuple[int, str], Observation]) -> tuple[str, ...]:
    """Detect coordinated comparative rescaling without inferring an action or adjustment."""
    comparisons = defaultdict(list)
    for current in latest:
        if current.metric != "diluted_eps" or current.original or abs(current.value) < EPS_MIN_COMPARED:
            continue
        prior = active.get((current.position, current.metric))
        if (prior is None or abs(prior.value) < EPS_MIN_COMPARED or current.value * prior.value <= 0
                or prior.start != current.start or prior.end != current.end):
            continue
        scale = log(current.value / prior.value)
        if abs(scale) >= EPS_SCALE_MIN:
            comparisons[current.accession].append((scale, prior.version_id, current.version_id))
    evidence = {}
    for changes in comparisons.values():
        scales = sorted(changes)
        for earlier, later in zip(scales, scales[1:]):
            if later[0] - earlier[0] <= EPS_SCALE_TOLERANCE:
                evidence.update(dict.fromkeys((*earlier[1:], *later[1:])))
    return tuple(sorted(evidence))


def eps_constraint(items: tuple[Observation, ...], mode: str, comparable_eps: bool,
                   split_sessions: tuple[date, ...]) -> tuple[str | None, tuple[str, ...]]:
    if comparable_eps:
        return None, ()
    if len({item.eps_epoch for item in items}) > 1:
        return EPS_SCALE_BREAK, ()
    start = min(item.start for item in items)
    # A split can alter comparative EPS when it occurs after the fiscal period
    # ends but before the statements containing the observation are published.
    end = max(item.clock.date() for item in items)
    previous_split = bisect_right(split_sessions, end) - 1
    if previous_split >= 0 and split_sessions[previous_split] >= start:
        return "known_split_in_eps_window", ()
    if mode == "strict":
        return EPS_UNKNOWN, ()
    return None, (EPS_UNKNOWN,)


def result_with_lineage(value: float | None, items: tuple[Observation, ...],
                        flags: tuple[str, ...], *, event_basis: str | None = None) -> Result:
    is_proxy = event_basis == PROXY or any(item.clock_basis == PROXY for item in items)
    if is_proxy:
        flags = (*flags, PROXY)
    version_ids = tuple(item.version_id for item in items)
    if EPS_SCALE_BREAK in flags:
        version_ids += tuple(version_id for item in items for version_id in item.eps_scale_lineage)
    return Result(value, tuple(dict.fromkeys(version_ids)), flags, PROXY if is_proxy else VERIFIED)


def calculate_feature(name: str, position: int, active: dict[tuple[int, str], Observation],
                      mode: str, floor: float, comparable_eps: bool,
                      split_sessions: tuple[date, ...]) -> Result:
    recipe = RECIPES[name]
    items = tuple(active.get((position + offset, metric)) for metric, offset in recipe.inputs)
    if any(item is None for item in items):
        return Result(None, (), ("missing_quarter_or_metric",), "unavailable")
    quality = ()
    if recipe.eps_comparison:
        reason, quality = eps_constraint(items, mode, comparable_eps, split_sessions)
        if reason:
            return result_with_lineage(None, items, (reason,))
    value, reason = recipe.formula(items, floor)
    if value is not None and not isfinite(value):
        value, reason = None, "nonfinite_result"
    return result_with_lineage(value, items, (*quality, reason) if reason else quality)


def original_earnings_event(obs: Observation, events: list[Mapping], mode: str) -> tuple[datetime, dict]:
    eligible = []
    for event in events:
        announce_at, available_at = event.get("announcement_at"), event.get("availability_at")
        if (obs.clock_basis == VERIFIED and aware(announce_at) and aware(available_at)
                and obs.clock <= announce_at and available_at <= announce_at
                and (obs.proxy_at is None or announce_at <= obs.proxy_at)
                and event.get("announcement_method")
                and event.get("announcement_precision") in {"second", "minute", "timestamp"}
                and event.get("announcement_confidence") in {"verified", "high"}
                and event.get("availability_confidence") in {"verified", "high"}
                and event.get("availability_method")
                and "proxy" not in event["availability_method"].lower()):
            eligible.append(event)
    if eligible and len({event["announcement_at"] for event in eligible}) == 1:
        event = min(eligible, key=lambda item: item["event_id"])
        when = event["announcement_at"]
        return when, dict(vintage="initial_report", clock_basis=VERIFIED,
                          event_id=event["event_id"], announcement_at=when,
                          verified_available_at=event["availability_at"], accession=obs.accession,
                          sec_acceptance_proxy_at=obs.proxy_at, source_url=event.get("source_url"))
    if mode == "exploratory" and obs.proxy_at is not None:
        return max(obs.clock, obs.proxy_at), dict(vintage="initial_report", clock_basis=PROXY,
                                                 accession=obs.accession, sec_acceptance_proxy_at=obs.proxy_at)
    return obs.clock, dict(vintage="original_report_unavailable", clock_basis=obs.clock_basis,
                           accession=obs.accession, sec_acceptance_proxy_at=obs.proxy_at)


def calculate_sue(obs: Observation, when: datetime, event: dict,
                  eps_history: dict[int, list[Observation]], lookback: int, mode: str,
                  floor: float, comparable_eps: bool, split_sessions: tuple[date, ...]) -> Result:
    dependencies = [obs]
    event_basis = event["clock_basis"]
    if event["vintage"] == "original_report_unavailable":
        return result_with_lineage(None, (obs,), ("unverified_earnings_event_clock",), event_basis=event_basis)
    for position in range(obs.position - 1, obs.position - lookback - 5, -1):
        history = eps_history.get(position, ())
        # A prior EPS published concurrently with the event is not a historical input.
        index = bisect_left(history, when, key=lambda item: item.clock) - 1
        if index < 0:
            return result_with_lineage(None, tuple(dependencies), ("insufficient_pre_event_eps_quarters",),
                                       event_basis=event_basis)
        dependencies.append(history[index])
    items = tuple(dependencies)
    if not fiscal_sequence(items[::-1]):
        return result_with_lineage(None, items, ("nonconsecutive_fiscal_quarters",), event_basis=event_basis)
    if any(item.comparable_basis != obs.comparable_basis for item in items[1:]):
        return result_with_lineage(None, items, ("incompatible_accounting_basis",), event_basis=event_basis)
    reason, quality = eps_constraint(items, mode, comparable_eps, split_sessions)
    if reason:
        return result_with_lineage(None, items, (reason,), event_basis=event_basis)
    historical_changes = tuple(items[i].value - items[i + 4].value for i in range(1, lookback + 1))
    effective_scale = stdev(historical_changes)
    expected = items[4].value
    surprise = obs.value - expected
    event.update(expected_eps=expected, unexpected_eps=surprise, historical_sample_std=effective_scale,
                 prior_seasonal_changes=lookback, minimum_eps_quarters=lookback + 5,
                 eps_window_start=items[-1].start, eps_window_end=when.date())
    if effective_scale <= floor:
        return result_with_lineage(None, items, (*quality, "unstable_sue_scale"), event_basis=event_basis)
    value = surprise / effective_scale
    if not isfinite(value):
        return result_with_lineage(None, items, (*quality, "nonfinite_result"), event_basis=event_basis)
    return result_with_lineage(value, items, quality, event_basis=event_basis)


def compute_fundamentals(rows: Iterable[Mapping], *, mode: str, events: Iterable[Mapping] = (),
                         split_sessions: Iterable[date] = (), split_events: Iterable[tuple[date, datetime]] = (),
                         comparable_eps: bool = False, sue_lookback: int = 8, numerical_floor: float = 1e-9,
                         features: Iterable[str] | None = None) -> list[FundamentalSnapshot]:
    """Return only changed feature columns at each issuer-quarter availability clock.

    Normalized version IDs link through SEC filing calendars, raw observations and payloads.
    Split events take an effective date and an aware evidence timestamp. Use split_sessions
    for externally established timeless exclusions. Supply comparable_eps only with verified
    evidence for the entire issuer input window.
    """
    if mode not in {"strict", "exploratory"}:
        raise ValueError("Expected strict or exploratory mode")
    if sue_lookback < 2 or not isfinite(numerical_floor) or numerical_floor <= 0:
        raise ValueError("SUE requires at least two baseline changes and a finite positive scale floor")
    selected = set(FUNDAMENTAL if features is None else features)
    if selected - FUNDAMENTAL.keys():
        raise ValueError("Unknown fundamental feature")
    recipes = RECIPES.keys() & selected
    track_sue = "sue" in selected
    triggers = {metric: tuple(pair for pair in items if pair[0] in recipes)
                for metric, items in TRIGGERS.items()}
    metrics = {metric for metric, pairs in triggers.items() if pairs}
    if track_sue:
        metrics.add("diluted_eps")
    sources = observations(rows, mode, metrics)
    if not sources:
        return []
    split_sessions = tuple(sorted(set(split_sessions)))
    splits_by_clock = defaultdict(set)
    for session, known_at in split_events:
        if not aware(known_at):
            raise ValueError("Split evidence requires an aware timestamp")
        splits_by_clock[known_at].add(session)
    # Dedicated original-event clocks remain separate from later EPS revision clocks.
    original = {}
    original_by_time = defaultdict(list)
    if track_sue:
        releases = defaultdict(list)
        for event in events:
            releases[event["accession"], event["period_end"]].append(event)
        for obs in sources:
            if obs.metric == "diluted_eps" and obs.original and obs.position not in original:
                when, event = original_earnings_event(obs, releases[obs.accession, obs.end], mode)
                original[obs.position] = when, obs, event
                original_by_time[when].append((obs, event))

    active: dict[tuple[int, str], Observation] = {}
    eps_history: dict[int, list[Observation]] = defaultdict(list)
    original_eps_versions: dict[str, Observation] = {}
    period_ends: dict[int, date] = {}
    previous: dict[tuple[int, str], Result] = {}
    snapshots: list[FundamentalSnapshot] = []
    valid_surprises: dict[int, tuple[Result, dict]] = {}
    eps_features = tuple(name for name in recipes if RECIPES[name].eps_comparison)
    eps_epoch = None
    eps_scale_lineage = ()
    # Materializing clock groups covers only one bounded issuer at a time.
    timeline = {clock: list(group) for clock, group in groupby(sources, key=lambda obs: obs.clock)}
    for clock in sorted(timeline.keys() | original_by_time.keys() | splits_by_clock.keys()):
        targets = defaultdict(set)
        changed = defaultdict(dict)
        event_meta = {}
        eps_revisions = []
        discovered = splits_by_clock.get(clock, set())
        if discovered:
            discovered = discovered.difference(split_sessions)
        if discovered and not comparable_eps:
            split_sessions = tuple(sorted(set(split_sessions) | discovered))
            for position in period_ends:
                targets[position].update(eps_features)
        latest = {(obs.position, obs.metric): obs for obs in timeline.get(clock, ())}
        scale_evidence = () if comparable_eps else detect_eps_scale(latest.values(), active)
        if scale_evidence:
            eps_epoch, eps_scale_lineage = clock, scale_evidence
        for key, obs in latest.items():
            position = obs.position
            if position not in period_ends:
                period_ends[position] = obs.end
                targets[position].update(recipes)
                if track_sue:
                    changed[position]["sue"] = Result(None, (), ("no_original_earnings_observation",), "unavailable")
            if obs.metric == "diluted_eps":
                if eps_epoch is not None:
                    obs = replace(obs, eps_epoch=eps_epoch, eps_scale_lineage=eps_scale_lineage)
                if track_sue and obs.original and original[obs.position][1].version_id == obs.version_id:
                    original_eps_versions[obs.version_id] = obs
            existing = active.get(key)
            if existing is not None and existing.accounting_key == obs.accounting_key:
                if obs.metric not in {"cash", "debt", "equity"} or existing.accession == obs.accession:
                    continue
            active[key] = obs
            for name, offset in triggers[obs.metric]:
                targets[position + offset].add(name)
            if track_sue and obs.metric == "diluted_eps":
                eps_history[position].append(obs)
                initial = original.get(position)
                if (initial and initial[0] < clock and initial[2]["vintage"] == "initial_report"
                        and existing is not None and existing.accounting_key[:-1] != obs.accounting_key[:-1]):
                    eps_revisions.append(obs)

        for position, names in targets.items():
            if position not in period_ends:
                continue
            for name in sorted(names):
                key = position, name
                result = calculate_feature(name, position, active, mode, numerical_floor, comparable_eps, split_sessions)
                if previous.get(key) != result:
                    changed[position][name] = previous[key] = result

        sue_events = []
        for obs, event in original_by_time.get(clock, ()):
            # The numerator belongs to the same evidence epoch as the active release.
            sue_events.append((original_eps_versions.get(obs.version_id, obs), event))
        sue_events.extend((obs, dict(vintage="revised_report", clock_basis=obs.clock_basis, accession=obs.accession,
                                     normalized_vintage=obs.vintage, sec_acceptance_proxy_at=obs.proxy_at))
                          for obs in eps_revisions)
        for obs, event in sue_events:
            event = dict(event)
            surprise = calculate_sue(
                obs, clock, event, eps_history, sue_lookback, mode, numerical_floor, comparable_eps, split_sessions,
            )
            changed[obs.position]["sue"] = surprise
            event_meta[obs.position] = event
            if surprise.value is not None:
                valid_surprises[obs.position] = surprise, event
            else:
                valid_surprises.pop(obs.position, None)

        if discovered and not comparable_eps:
            for position, (surprise, original_event) in tuple(valid_surprises.items()):
                overlapping = sorted(session for session in discovered
                                     if original_event["eps_window_start"] <= session <= original_event["eps_window_end"])
                if not overlapping:
                    continue
                changed[position]["sue"] = Result(
                    None, surprise.version_ids,
                    ("known_split_in_eps_window", PROXY) if surprise.clock_basis == PROXY else ("known_split_in_eps_window",),
                    surprise.clock_basis,
                )
                event_meta[position] = dict(vintage="corporate_action_revision",
                                            clock_basis=surprise.clock_basis, accession=original_event["accession"],
                                            split_sessions=overlapping, split_evidence_available_at=clock)
                del valid_surprises[position]

        for position, results in sorted(changed.items()):
            bases = {result.clock_basis for result in results.values()} - {"unavailable"}
            classification = "mixed_verified_and_proxy" if len(bases) > 1 else next(iter(bases), "unavailable")
            snapshots.append(FundamentalSnapshot(
                fiscal_year=position // 4, fiscal_quarter=position % 4 + 1, period_end=period_ends[position],
                available_at=clock, availability_classification=classification,
                values={name: result.value for name, result in results.items()},
                provenance={name: result.version_ids for name, result in results.items() if result.version_ids},
                flags={name: result.flags for name, result in results.items() if result.flags},
                feature_clocks={name: result.clock_basis for name, result in results.items()},
                event=event_meta.get(position),
            ))
    return snapshots
