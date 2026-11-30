"""Session-aligned market feature formulas and eligibility rules."""

from dataclasses import dataclass
from enum import IntEnum
from math import log, sqrt
from typing import Iterable, Mapping

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import polars as pl


RETURN_WINDOWS = (1, 5, 10, 20, 60, 120, 252)
AVERAGE_WINDOWS = (20, 50, 200)
EXTREME_WINDOWS = (20, 252)
BENCHMARKS = ("SPY", "IWM")
MARKET_GROUPS = frozenset({"returns", "anomalies", "trend", "risk", "volume"})
PRICE_BASES = frozenset({"raw_price", "split_adjusted_price", "dividend_adjusted_total_return"})
ANNUALIZATION = sqrt(252)
DENOMINATOR_FLOOR = 1e-12


class MarketReason(IntEnum):
    VALID = 0
    INSUFFICIENT_HISTORY = 1
    MISSING_SESSION = 2
    INVALID_PRICE = 3
    INVALID_VOLUME = 4
    INVALID_OHLC_RANGE = 5
    SOURCE_EXCLUSION = 6
    IDENTITY_DISCONTINUITY = 7
    KNOWN_SPLIT_DISCONTINUITY = 8
    SUSPECT_PRICE_DISCONTINUITY = 9
    UNVERIFIED_MARKET_AVAILABILITY_OR_BASIS = 10
    MISSING_BENCHMARK = 11
    INCOMPATIBLE_BENCHMARK_BASIS = 12
    UNSTABLE_DENOMINATOR = 13
    NONFINITE_RESULT = 14
    MISSING_BENCHMARK_SESSION = 15
    UNVERIFIED_BENCHMARK_AVAILABILITY_OR_BASIS = 16
    UNRESOLVED_ACTION_DISCONTINUITY = 17


REASONS = {int(reason): reason.name.lower() for reason in MarketReason}


@dataclass(frozen=True)
class MarketSettings:
    anomaly_windows: tuple[int, ...] = (20, 60)
    risk_windows: tuple[int, ...] = (20, 60)
    risk_minimum: int | None = None
    atr_period: int = 14
    discontinuity_ratio: float = 1.5

    def __post_init__(self):
        for name in ("anomaly_windows", "risk_windows"):
            windows = tuple(sorted(set(getattr(self, name))))
            if not windows or any(type(window) is not int or window < 2 for window in windows):
                raise ValueError(f"{name} must contain integer windows of at least two sessions")
            object.__setattr__(self, name, windows)
        if self.risk_minimum is not None and (type(self.risk_minimum) is not int
                or not 2 <= self.risk_minimum <= min(self.risk_windows)):
            raise ValueError("risk_minimum must be an integer from two to the smallest risk window")
        if type(self.atr_period) is not int or self.atr_period < 1:
            raise ValueError("atr_period must be a positive integer")
        if not np.isfinite(self.discontinuity_ratio) or self.discontinuity_ratio <= 1:
            raise ValueError("discontinuity_ratio must be finite and greater than one")


@dataclass(frozen=True)
class MarketSeries:
    close: np.ndarray
    high: np.ndarray | None = None
    low: np.ndarray | None = None
    volume: np.ndarray | None = None
    price_basis: str = "raw_price"
    volume_basis: str = "vendor_daily_volume"
    verified: bool = False
    split_before: np.ndarray | None = None
    identity_break: np.ndarray | None = None
    excluded: np.ndarray | None = None
    present: np.ndarray | None = None
    volume_split_adjusted: bool = False
    action_break: np.ndarray | None = None


@dataclass(frozen=True)
class MarketResult:
    values: dict[str, np.ndarray]
    flags: dict[str, np.ndarray]
    reasons: dict[str, np.ndarray]


def market_definitions(settings: MarketSettings = MarketSettings()) -> dict[str, dict]:
    definitions = {}

    def add(name, group, description, formula, inputs, units, lookback, minimum, limitations=None):
        definitions[name] = dict(group=group, description=description, formula=formula, inputs=inputs,
                                 units=units, lookback=lookback, minimum=minimum, limitations=limitations)

    close = ("close",)
    volume = ("vendor_daily_volume",)
    log_return = ("log_return_1",)
    comparison_limit = "Compares contiguous observations on one price basis. Raw price returns omit dividends."
    vendor_limit = "Vendor aggregation can exceed regular-session volume. Unadjusted split windows are excluded."
    for window in RETURN_WINDOWS:
        add(f"simple_return_{window}", "returns", "Close-to-close simple price return",
            "close[t] / close[t−n] − 1", close, "fraction", window, window + 1, comparison_limit)
        add(f"log_return_{window}", "returns", "Close-to-close logarithmic price return",
            "ln(close[t]) − ln(close[t−n])", close, "log fraction", window, window + 1, comparison_limit)
        for benchmark in BENCHMARKS:
            add(f"relative_return_{benchmark.lower()}_{window}", "returns",
                f"Simple return minus {benchmark} simple return", "stock_return[t,n] − benchmark_return[t,n]",
                (f"simple_return_{window}", f"{benchmark}.simple_return_{window}"), "fraction difference",
                window, window + 1, comparison_limit)

    add("vendor_daily_volume", "volume", "Vendor daily reported volume", "volume[t]", volume,
        "reported shares", 1, 1, vendor_limit)
    for window in settings.anomaly_windows:
        add(f"return_mean_{window}", "anomalies", "Mean of prior daily log returns", "mean(r[t−w:t])",
            log_return, "log fraction", window, window)
        add(f"return_std_{window}", "anomalies", "Sample standard deviation of prior daily log returns",
            "std(r[t−w:t], ddof=1)", log_return, "log fraction", window, window)
        add(f"return_zscore_{window}", "anomalies", "Daily log return standardized on the prior window",
            "(r[t] − prior_mean) / prior_sample_std", log_return, "standard deviations", window, window + 1)
        add(f"vendor_volume_mean_{window}", "volume", "Mean of prior vendor daily volumes", "mean(v[t−w:t])",
            volume, "reported shares", window, window, vendor_limit)
        add(f"vendor_volume_std_{window}", "volume", "Sample standard deviation of prior vendor daily volumes",
            "std(v[t−w:t], ddof=1)", volume, "reported shares", window, window, vendor_limit)
        add(f"vendor_relative_volume_{window}", "volume", "Current vendor daily volume divided by prior mean",
            "v[t] / prior_mean", volume, "ratio", window, window + 1, vendor_limit)
        add(f"vendor_volume_zscore_{window}", "volume", "Vendor daily volume standardized on prior observations",
            "(v[t] − prior_mean) / prior_sample_std", volume, "standard deviations", window, window + 1, vendor_limit)
        for benchmark in BENCHMARKS:
            key = benchmark.lower()
            inputs = ("log_return_1", f"{benchmark}.log_return_1")
            add(f"market_relative_mean_{key}_{window}", "anomalies", f"Prior mean log return difference versus {benchmark}",
                "mean((stock_r − benchmark_r)[t−w:t])", inputs, "log fraction difference", window, window)
            add(f"market_relative_std_{key}_{window}", "anomalies", f"Prior sample standard deviation versus {benchmark}",
                "std((stock_r − benchmark_r)[t−w:t], ddof=1)", inputs, "log fraction difference", window, window)
            add(f"market_relative_zscore_{key}_{window}", "anomalies", f"Daily log return difference standardized versus {benchmark}",
                "(stock_r[t] − benchmark_r[t] − prior_mean) / prior_sample_std", inputs,
                "standard deviations", window, window + 1)

    for window in AVERAGE_WINDOWS:
        add(f"moving_average_{window}", "trend", "Trailing simple moving average including session t",
            "mean(close[t−w+1:t+1])", close, "price currency", window, window)
        add(f"distance_moving_average_{window}", "trend", "Relative distance from trailing moving average",
            "close[t] / moving_average[t] − 1", close, "fraction", window, window)
    for window in EXTREME_WINDOWS:
        for label, operation in (("high", "max"), ("low", "min")):
            add(f"distance_trailing_{label}_{window}", "trend", f"Distance from trailing close {label} including t",
                f"close[t] / {operation}(close[t−w+1:t+1]) − 1", close, "fraction", window, window)
    add("historical_high", "trend", "Highest close since the current comparable segment began",
        "max(close[segment_start:t+1])", close, "price currency", "segment", 1)
    add("historical_drawdown", "trend", "Drawdown from the closing high in the current comparable segment",
        "close[t] / historical_high[t] − 1", close, "fraction", "segment", 1)

    add("true_range", "risk", "True range using the previous comparable close",
        "max(high[t]−low[t], |high[t]−close[t−1]|, |low[t]−close[t−1]|)",
        ("high", "low", "close"), "price currency", 2, 2)
    period = settings.atr_period
    add(f"wilder_atr_{period}", "risk", "Wilder average true range", "mean(first n contiguous TR), then (prev_ATR*(n−1)+TR)/n",
        ("true_range",), "price currency", "segment", period)
    add(f"atr_pct_{period}", "risk", "Wilder average true range divided by current close",
        f"wilder_atr_{period}[t] / close[t]", (f"wilder_atr_{period}", "close"), "fraction", "segment", period)
    for window in settings.risk_windows:
        minimum = settings.risk_minimum or window
        add(f"realized_volatility_{window}", "risk", "Annualized sample volatility of trailing daily log returns",
            "std(r[t−w+1:t+1], ddof=1) * sqrt(252)", log_return, "annualized log fraction", window, minimum)
        add(f"downside_volatility_{window}", "risk", "Annualized downside root-mean-square log return around zero",
            "sqrt(mean(min(r, 0)^2)) * sqrt(252)", log_return, "annualized log fraction", window, minimum)
        add(f"rolling_max_drawdown_{window}", "risk", "Worst peak-to-later-trough close drawdown in the trailing window",
            "min(close[i] / max(close[j] for segment-window j<=i) − 1)", close,
            "fraction", window, minimum)
        for benchmark in BENCHMARKS:
            key = benchmark.lower()
            inputs = ("log_return_1", f"{benchmark}.log_return_1")
            add(f"beta_{key}_{window}", "risk", f"Trailing log-return beta versus {benchmark}",
                "sample_cov(stock_r, benchmark_r) / sample_var(benchmark_r)", inputs, "ratio", window, minimum)
            add(f"correlation_{key}_{window}", "risk", f"Trailing Pearson log-return correlation versus {benchmark}",
                "sample_cov(stock_r, benchmark_r) / (sample_std(stock_r) * sample_std(benchmark_r))",
                inputs, "correlation", window, minimum)
    return definitions


MARKET = market_definitions()


@dataclass(frozen=True)
class _Prepared:
    close: np.ndarray
    high: np.ndarray
    low: np.ndarray
    volume: np.ndarray
    close_reason: np.ndarray
    range_reason: np.ndarray
    volume_reason: np.ndarray
    volume_comparison_reason: np.ndarray
    edge_reason: np.ndarray
    volume_edge_reason: np.ndarray
    flags: dict[str, np.ndarray]


def _vector(values, length: int, *, boolean: bool = False) -> np.ndarray:
    if values is None:
        return np.zeros(length, dtype=bool) if boolean else np.full(length, np.nan)
    result = np.asarray(values, dtype=bool if boolean else float)
    if result.shape != (length,):
        raise ValueError("Market and benchmark vectors must share the same contiguous session axis")
    return result


def _shift(values: np.ndarray, lag: int = 1, fill=np.nan) -> np.ndarray:
    result = np.full_like(values, fill)
    if lag and lag < len(values):
        result[lag:] = values[:-lag]
    return result


def _reason(length: int, value: MarketReason = MarketReason.VALID) -> np.ndarray:
    return np.full(length, value, dtype=np.uint8)


def _source_reason(valid, present, excluded, blocked, invalid_reason) -> np.ndarray:
    result = _reason(len(valid))
    result[~valid] = invalid_reason
    result[~present] = MarketReason.MISSING_SESSION
    result[excluded] = MarketReason.SOURCE_EXCLUSION
    if blocked:
        result[present & ~excluded] = MarketReason.UNVERIFIED_MARKET_AVAILABILITY_OR_BASIS
    return result


def _prepare(series: MarketSeries, length: int, settings: MarketSettings, strict: bool) -> _Prepared:
    if series.price_basis not in PRICE_BASES or not series.volume_basis:
        raise ValueError("Unknown or missing market observation basis")
    close, high, low, volume = (_vector(values, length) for values in (series.close, series.high, series.low, series.volume))
    present = (_vector(series.present, length, boolean=True) if series.present is not None
               else ~(np.isnan(close) & np.isnan(high) & np.isnan(low) & np.isnan(volume)))
    excluded = _vector(series.excluded, length, boolean=True)
    identity = _vector(series.identity_break, length, boolean=True)
    split = _vector(series.split_before, length, boolean=True)
    action = _vector(series.action_break, length, boolean=True)
    blocked = strict and not series.verified
    close_valid = np.isfinite(close) & (close > 0)
    range_valid = close_valid & np.isfinite(high) & np.isfinite(low) & (low > 0) & (low <= close) & (close <= high)
    volume_valid = np.isfinite(volume) & (volume >= 0)
    close_reason = _source_reason(close_valid, present, excluded, blocked, MarketReason.INVALID_PRICE)
    volume_reason = _source_reason(volume_valid, present, excluded, blocked, MarketReason.INVALID_VOLUME)
    range_reason = _source_reason(range_valid, present, excluded, blocked, MarketReason.INVALID_OHLC_RANGE)
    log_close = np.log(np.where(close_valid & present & ~excluded, close, np.nan))
    suspect = np.abs(log_close - _shift(log_close)) >= log(settings.discontinuity_ratio) - 1e-12
    raw_split = split & (series.price_basis == "raw_price")

    edge_reason = _shift(close_reason, fill=MarketReason.INSUFFICIENT_HISTORY)
    edge_reason[(edge_reason == 0) & suspect] = MarketReason.SUSPECT_PRICE_DISCONTINUITY
    edge_reason[raw_split] = MarketReason.KNOWN_SPLIT_DISCONTINUITY
    edge_reason[action] = MarketReason.UNRESOLVED_ACTION_DISCONTINUITY
    edge_reason[identity] = MarketReason.IDENTITY_DISCONTINUITY
    edge_reason[close_reason != 0] = close_reason[close_reason != 0]
    volume_edge_reason = _reason(length)
    volume_edge_reason[suspect] = MarketReason.SUSPECT_PRICE_DISCONTINUITY
    if not series.volume_split_adjusted:
        volume_edge_reason[split] = MarketReason.KNOWN_SPLIT_DISCONTINUITY
    volume_edge_reason[action] = MarketReason.UNRESOLVED_ACTION_DISCONTINUITY
    volume_edge_reason[identity] = MarketReason.IDENTITY_DISCONTINUITY
    # A numeric volume does not resolve the price continuity needed to recognize an unverified split.
    volume_comparison_reason = _prefer(volume_reason, close_reason)

    flags = {
        "missing_session": ~present,
        "source_exclusion": excluded,
        "invalid_price": present & ~close_valid,
        "invalid_vendor_volume": present & ~volume_valid,
        "invalid_ohlc_range": present & ~range_valid,
        "identity_discontinuity": identity,
        "known_split": split,
        "unresolved_action_discontinuity": action,
        "suspect_price_discontinuity": suspect & ~raw_split & ~identity & ~action,
        "raw_price_basis": present & (series.price_basis == "raw_price"),
        "incomplete_corporate_action_coverage": present & (not series.verified),
        "historical_availability_or_basis_unverified": present & (not series.verified),
        "vendor_daily_volume_semantics": present,
    }
    return _Prepared(np.where(close_reason == 0, close, np.nan), np.where(range_reason == 0, high, np.nan),
                     np.where(range_reason == 0, low, np.nan),
                     np.where(volume_reason == 0, volume, np.nan), close_reason, range_reason,
                     volume_reason, volume_comparison_reason, edge_reason, volume_edge_reason, flags)


def _prefer(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    return np.where(primary != 0, primary, secondary)


def _last_failure(reasons: np.ndarray) -> np.ndarray:
    index = np.arange(len(reasons))
    return np.maximum.accumulate(np.where(reasons != 0, index, -1))


def _history_reason(reasons: np.ndarray, minimum: int) -> np.ndarray:
    index = np.arange(len(reasons))
    last = _last_failure(reasons)
    return np.where((last >= 0) & (index - last < minimum), reasons[last],
                    np.where(index < minimum - 1, MarketReason.INSUFFICIENT_HISTORY, MarketReason.VALID))


def _window_reason(rows: np.ndarray, edges: np.ndarray, minimum: int) -> np.ndarray:
    return _prefer(_history_reason(rows, minimum), _history_reason(edges, minimum - 1))


def _lag_returns(prices: _Prepared, lag: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    reasons = _history_reason(prices.edge_reason, lag)
    previous = _shift(prices.close, lag)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        simple = prices.close / previous - 1
        logarithmic = np.log(prices.close) - np.log(previous)
    return np.where(reasons == 0, simple, np.nan), np.where(reasons == 0, logarithmic, np.nan), reasons


def _moments(values: np.ndarray, windows: tuple[int, ...]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    expressions = []
    for window in windows:
        expressions.extend((pl.col("v").rolling_mean(window).alias(f"avg_{window}"),
                            pl.col("v").rolling_std(window, ddof=1).alias(f"std_{window}")))
    calculated = pl.DataFrame({"v": values}, nan_to_null=True).select(expressions)
    return {window: (calculated[f"avg_{window}"].to_numpy(), calculated[f"std_{window}"].to_numpy())
            for window in windows}


def _denominator_reason(denominator: np.ndarray, scale: np.ndarray | float = 1.0) -> np.ndarray:
    unstable = ~np.isfinite(denominator) | (denominator <= DENOMINATOR_FLOOR * np.maximum(np.abs(scale), 1))
    return np.where(unstable, MarketReason.UNSTABLE_DENOMINATOR, MarketReason.VALID)


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return numerator / denominator


def _segments(valid: np.ndarray, edges: np.ndarray | None = None) -> Iterable[slice]:
    previous_valid = _shift(valid, fill=False)
    following_valid = np.r_[valid[1:], False] if len(valid) else valid
    broken = np.zeros(len(valid), dtype=bool) if edges is None else edges != 0
    following_broken = np.r_[broken[1:], True] if len(valid) else broken
    starts = np.flatnonzero(valid & (~previous_valid | broken))
    stops = np.flatnonzero(valid & (~following_valid | following_broken)) + 1
    return (slice(start, stop) for start, stop in zip(starts, stops, strict=True))


def _high_water(prices: _Prepared, anchor: tuple[int, float] | None) -> np.ndarray:
    result = np.full(len(prices.close), np.nan)
    if anchor is not None:
        index, high = anchor
        if not 0 <= index < len(result) or not np.isfinite(high) or not high >= prices.close[index]:
            raise ValueError("Historical high anchor must be finite and at least its session close")
    for segment in _segments(prices.close_reason == 0, prices.edge_reason):
        result[segment] = np.maximum.accumulate(prices.close[segment])
        if anchor is not None and segment.start <= index < segment.stop:
            result[index:segment.stop] = np.maximum(high, result[index:segment.stop])
    return result


def _wilder(true_range: np.ndarray, period: int, anchor: tuple[int, float] | None,
            *, omitted_prior_close: bool = False) -> np.ndarray:
    result = np.full(len(true_range), np.nan)
    if anchor is not None:
        index, value = anchor
        if (not 0 <= index < len(result) or not np.isfinite(value) or value < 0 or
                not (np.isfinite(true_range[index]) or (index == 0 and omitted_prior_close))):
            raise ValueError("ATR anchor must be nonnegative, finite and on a valid true-range session")
        result[index] = value
    for segment in _segments(np.isfinite(true_range)):
        start, stop = segment.start, segment.stop
        anchor_here = anchor is not None and (start <= index < stop or (index == 0 and start == 1))
        unanchored_stop = index if anchor_here else stop
        if unanchored_stop - start >= period:
            seed_index = start + period - 1
            result[seed_index] = true_range[start:seed_index + 1].mean()
            for position in range(seed_index + 1, unanchored_stop):
                result[position] = (result[position - 1] * (period - 1) + true_range[position]) / period
        if anchor_here:
            for position in range(index + 1, stop):
                result[position] = (result[position - 1] * (period - 1) + true_range[position]) / period
    return result


def _rolling_drawdown(prices: _Prepared, window: int, minimum: int) -> np.ndarray:
    result = np.full(len(prices.close), np.nan)
    for segment in _segments(prices.close_reason == 0, prices.edge_reason):
        values = prices.close[segment]
        if len(values) >= window:
            # Limit transient matrix memory for long/custom windows as well as the ten-year cohort.
            windows = sliding_window_view(values, window)
            batch = max(1, 200_000 // window)
            for start in range(0, len(windows), batch):
                block = windows[start:start + batch]
                end = segment.start + window - 1 + start
                result[end:end + len(block)] = (block / np.maximum.accumulate(block, axis=1) - 1).min(axis=1)
        if minimum < window and len(values) >= minimum:
            warmup = values[:window - 1]
            result[segment.start + minimum - 1:segment.start + len(warmup)] = np.minimum.accumulate(
                warmup / np.maximum.accumulate(warmup) - 1)[minimum - 1:]
    return result


def _rolling_risk(stock, stock_reason, pairs, settings):
    data = {"r": stock, "downside": np.square(np.minimum(stock, 0)),
            "segment": _last_failure(stock_reason)}
    for key, (returns, reasons) in pairs.items():
        data[f"stock_{key}"] = np.where(reasons == 0, stock, np.nan)
        data[key] = np.where(reasons == 0, returns, np.nan)
        data[f"segment_{key}"] = _last_failure(reasons)
    expressions = []
    for window in settings.risk_windows:
        minimum = settings.risk_minimum or window
        std = pl.col("r").rolling_std(window, min_samples=minimum, ddof=1)
        downside = pl.col("downside").rolling_mean(window, min_samples=minimum).sqrt()
        if minimum < window:
            std, downside = std.over("segment"), downside.over("segment")
        expressions.extend(((std * ANNUALIZATION).alias(f"realized_volatility_{window}"),
                            (downside * ANNUALIZATION).alias(f"downside_volatility_{window}")))
        for key in pairs:
            stock_std = pl.col(f"stock_{key}").rolling_std(window, min_samples=minimum, ddof=1)
            benchmark_std = pl.col(key).rolling_std(window, min_samples=minimum, ddof=1)
            covariance = pl.rolling_cov(f"stock_{key}", key, window_size=window, min_samples=minimum, ddof=1)
            if minimum < window:
                segment = f"segment_{key}"
                stock_std, benchmark_std, covariance = stock_std.over(segment), benchmark_std.over(segment), covariance.over(segment)
            expressions.extend((stock_std.alias(f"stock_std_{key}_{window}"),
                                benchmark_std.alias(f"benchmark_std_{key}_{window}"),
                                covariance.alias(f"covariance_{key}_{window}")))
    return pl.DataFrame(data, nan_to_null=True).select(expressions)


def _benchmark_reason(own: np.ndarray, peer: np.ndarray) -> np.ndarray:
    reason = peer.copy()
    reason[reason == MarketReason.MISSING_SESSION] = MarketReason.MISSING_BENCHMARK_SESSION
    reason[reason == MarketReason.UNVERIFIED_MARKET_AVAILABILITY_OR_BASIS] = MarketReason.UNVERIFIED_BENCHMARK_AVAILABILITY_OR_BASIS
    return _prefer(own, reason)


def compute_market(series: MarketSeries, benchmarks: Mapping[str, MarketSeries] | None = None,
                   settings: MarketSettings = MarketSettings(), *, mode: str = "exploratory",
                   groups: Iterable[str] | None = None, atr_anchor: tuple[int, float] | None = None,
                   historical_high_anchor: tuple[int, float] | None = None) -> MarketResult:
    """Compute causal features from one observation slot per consecutive exchange session.

    Benchmarks must use the same axis and price basis. Callers resolve source identity,
    action dates and availability before assembly. Null feature values use NaN and a
    matching reason code. Recursive anchors must precede all emitted update rows.
    """
    if mode not in {"strict", "exploratory"}:
        raise ValueError(f"Unknown market research mode {mode!r}")
    chosen = set(MARKET_GROUPS if groups is None else groups)
    if chosen - MARKET_GROUPS:
        raise ValueError(f"Unknown market groups {sorted(chosen - MARKET_GROUPS)}")
    length = len(series.close)
    prepared = _prepare(series, length, settings, mode == "strict")
    values, reasons = {}, {}

    def emit(name: str, value: np.ndarray, reason: np.ndarray) -> None:
        reason = np.where(prepared.flags["missing_session"], MarketReason.MISSING_SESSION, reason)
        reason = np.where((reason == 0) & ~np.isfinite(value), MarketReason.NONFINITE_RESULT, reason).astype(np.uint8)
        values[name] = np.where(reason == 0, value, np.nan)
        reasons[name] = reason

    stock_lags = {lag: _lag_returns(prepared, lag) for lag in (RETURN_WINDOWS if "returns" in chosen else (1,))}
    _, stock_log, stock_reason = stock_lags[1]
    peer_lags, peer_flags = {}, {}
    if chosen & {"returns", "anomalies", "risk"}:
        for symbol in BENCHMARKS:
            key = symbol.lower()
            peer = (benchmarks or {}).get(symbol)
            if peer is None or peer.price_basis != series.price_basis:
                issue = MarketReason.MISSING_BENCHMARK if peer is None else MarketReason.INCOMPATIBLE_BENCHMARK_BASIS
                peer_lags[key] = {lag: (np.full(length, np.nan), np.full(length, np.nan), _reason(length, issue))
                                 for lag in stock_lags}
                peer_flags[f"{key}_{REASONS[issue]}"] = np.ones(length, dtype=bool)
            else:
                result = _prepare(peer, length, settings, mode == "strict")
                peer_lags[key] = {lag: _lag_returns(result, lag) for lag in stock_lags}
                for name in ("missing_session", "identity_discontinuity", "known_split", "suspect_price_discontinuity",
                             "unresolved_action_discontinuity", "historical_availability_or_basis_unverified"):
                    peer_flags[f"{key}_{name}"] = result.flags[name]

    if "returns" in chosen:
        for lag, (simple, logarithmic, reason) in stock_lags.items():
            emit(f"simple_return_{lag}", simple, reason)
            emit(f"log_return_{lag}", logarithmic, reason)
            for key, lags in peer_lags.items():
                benchmark_simple, _, benchmark_reason = lags[lag]
                emit(f"relative_return_{key}_{lag}", simple - benchmark_simple, _benchmark_reason(reason, benchmark_reason))

    pairs = {key: (lags[1][1], _benchmark_reason(stock_reason, lags[1][2])) for key, lags in peer_lags.items()}
    if "anomalies" in chosen:
        comparisons = {"return": (stock_log, stock_reason)}
        comparisons.update({f"market_relative_{key}": (stock_log - returns, reason)
                            for key, (returns, reason) in pairs.items()})
        for label, (daily, daily_reason) in comparisons.items():
            shifted = _shift(daily_reason, fill=MarketReason.INSUFFICIENT_HISTORY)
            for window, (mean, deviation) in _moments(_shift(daily), settings.anomaly_windows).items():
                history = _history_reason(shifted, window)
                z_reason = _prefer(daily_reason, _prefer(history, _denominator_reason(deviation, mean)))
                if label == "return":
                    names = [f"return_{stat}_{window}" for stat in ("mean", "std", "zscore")]
                else:
                    key = label.removeprefix("market_relative_")
                    names = [f"market_relative_{stat}_{key}_{window}" for stat in ("mean", "std", "zscore")]
                emit(names[0], mean, history)
                emit(names[1], deviation, history)
                emit(names[2], _ratio(daily - mean, deviation), z_reason)

    if "volume" in chosen:
        volume = prepared.volume
        emit("vendor_daily_volume", volume, prepared.volume_reason)
        comparison = np.where(prepared.volume_comparison_reason == 0, volume, np.nan)
        for window, (mean, deviation) in _moments(_shift(comparison), settings.anomaly_windows).items():
            prior = _window_reason(_shift(prepared.volume_comparison_reason, fill=MarketReason.INSUFFICIENT_HISTORY),
                                   _shift(prepared.volume_edge_reason, fill=MarketReason.INSUFFICIENT_HISTORY), window)
            current = _prefer(prepared.volume_comparison_reason, _prefer(prepared.volume_edge_reason, prior))
            emit(f"vendor_volume_mean_{window}", mean, prior)
            emit(f"vendor_volume_std_{window}", deviation, prior)
            emit(f"vendor_relative_volume_{window}", _ratio(volume, mean), _prefer(current, _denominator_reason(mean)))
            emit(f"vendor_volume_zscore_{window}", _ratio(volume - mean, deviation),
                 _prefer(current, _denominator_reason(deviation, mean)))

    if "trend" in chosen:
        price_frame = pl.DataFrame({"close": prepared.close}, nan_to_null=True)
        close = pl.col("close")
        trend = price_frame.select(
            *(close.rolling_mean(window).alias(f"moving_average_{window}") for window in AVERAGE_WINDOWS),
            *(close.rolling_max(window).alias(f"max_{window}") for window in EXTREME_WINDOWS),
            *(close.rolling_min(window).alias(f"min_{window}") for window in EXTREME_WINDOWS),
        )
        for window in AVERAGE_WINDOWS:
            reason = _window_reason(prepared.close_reason, prepared.edge_reason, window)
            average = trend[f"moving_average_{window}"].to_numpy()
            emit(f"moving_average_{window}", average, reason)
            emit(f"distance_moving_average_{window}", _ratio(prepared.close, average) - 1, reason)
        for window in EXTREME_WINDOWS:
            reason = _window_reason(prepared.close_reason, prepared.edge_reason, window)
            for label, operation in (("high", "max"), ("low", "min")):
                extreme = trend[f"{operation}_{window}"].to_numpy()
                emit(f"distance_trailing_{label}_{window}", _ratio(prepared.close, extreme) - 1, reason)
        high = _high_water(prepared, historical_high_anchor)
        emit("historical_high", high, prepared.close_reason)
        emit("historical_drawdown", _ratio(prepared.close, high) - 1, prepared.close_reason)

    if "risk" in chosen:
        tr_reason = _prefer(prepared.range_reason, prepared.edge_reason)
        previous = _shift(prepared.close)
        true_range = np.maximum.reduce((prepared.high - prepared.low, np.abs(prepared.high - previous),
                                        np.abs(prepared.low - previous)))
        emit("true_range", true_range, tr_reason)
        true_range = values["true_range"]
        period = settings.atr_period
        passed_range_reason = reasons["true_range"]
        omitted_prior_close = bool(length and prepared.range_reason[0] == 0 and
                                   prepared.edge_reason[0] == MarketReason.INSUFFICIENT_HISTORY)
        atr = _wilder(true_range, period, atr_anchor, omitted_prior_close=omitted_prior_close)
        atr_reason = np.where(np.isfinite(atr), MarketReason.VALID, _history_reason(passed_range_reason, period))
        emit(f"wilder_atr_{period}", atr, atr_reason)
        emit(f"atr_pct_{period}", _ratio(atr, prepared.close), atr_reason)
        statistics = _rolling_risk(stock_log, stock_reason, pairs, settings)
        for window in settings.risk_windows:
            minimum = settings.risk_minimum or window
            return_history = _history_reason(stock_reason, minimum)
            for name in (f"realized_volatility_{window}", f"downside_volatility_{window}"):
                emit(name, statistics[name].to_numpy(), return_history)
            price_history = _window_reason(prepared.close_reason, prepared.edge_reason, minimum)
            emit(f"rolling_max_drawdown_{window}", _rolling_drawdown(prepared, window, minimum), price_history)
            for key, (_, reason) in pairs.items():
                history = _history_reason(reason, minimum)
                stock_std = statistics[f"stock_std_{key}_{window}"].to_numpy()
                benchmark_std = statistics[f"benchmark_std_{key}_{window}"].to_numpy()
                covariance = statistics[f"covariance_{key}_{window}"].to_numpy()
                beta_reason = _prefer(history, _denominator_reason(benchmark_std))
                correlation_reason = _prefer(beta_reason, _denominator_reason(stock_std))
                emit(f"beta_{key}_{window}", _ratio(covariance, benchmark_std ** 2), beta_reason)
                emit(f"correlation_{key}_{window}", _ratio(covariance, stock_std * benchmark_std), correlation_reason)

    return MarketResult(values, {**prepared.flags, **peer_flags}, reasons)
