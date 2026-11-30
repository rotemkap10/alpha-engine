from math import log, sqrt
from statistics import covariance, mean, stdev, variance

import numpy as np
import pytest

from alpha_engine.features.market import MARKET, MarketReason, MarketSeries, MarketSettings, compute_market, market_definitions


def series(close, *, volume=None, **kwargs):
    close = np.asarray(close, dtype=float)
    return MarketSeries(close, close * 1.01, close * 0.99,
                        np.asarray(volume, dtype=float) if volume is not None else np.full(len(close), 100.0), **kwargs)


def varied_series(length=330):
    position = np.arange(length)
    stock = 55 + position * 0.08 + np.sin(position / 4) * 3
    benchmark = 115 + position * 0.11 + np.sin(position / 5 + 3) * 1.5
    volume = 1000 + 10 * position + (position % 13) * 23
    return stock, benchmark, volume


def max_drawdown(prices):
    return min(value / max(prices[:index + 1]) - 1 for index, value in enumerate(prices))


def test_full_daily_vector_against_independent_reference():
    stock, benchmark, volume = varied_series()
    result = compute_market(series(stock, volume=volume), {"SPY": series(benchmark), "IWM": series(benchmark * 0.8)})
    assert set(result.values) == set(result.reasons) == set(MARKET)
    at = 287
    observed = {name: values[at] for name, values in result.values.items()}
    stock_returns = [log(end / start) for start, end in zip(stock, stock[1:])]
    bench_returns = [log(end / start) for start, end in zip(benchmark, benchmark[1:])]
    for lag in (1, 5, 10, 20, 60, 120, 252):
        simple = stock[at] / stock[at - lag] - 1
        logarithmic = log(stock[at] / stock[at - lag])
        benchmark_simple = benchmark[at] / benchmark[at - lag] - 1
        assert observed[f"simple_return_{lag}"] == pytest.approx(simple, abs=1e-12)
        assert observed[f"log_return_{lag}"] == pytest.approx(logarithmic, abs=1e-12)
        assert observed[f"relative_return_spy_{lag}"] == pytest.approx(simple - benchmark_simple, abs=1e-12)

    for window in (20, 60):
        prior_returns = stock_returns[at - window - 1:at - 1]
        prior_volume = volume[at - window:at].tolist()
        prior_difference = [stock_value - bench_value for stock_value, bench_value in
                            zip(prior_returns, bench_returns[at - window - 1:at - 1])]
        difference = stock_returns[at - 1] - bench_returns[at - 1]
        assert observed[f"return_mean_{window}"] == pytest.approx(mean(prior_returns), abs=1e-12)
        assert observed[f"return_std_{window}"] == pytest.approx(stdev(prior_returns), abs=1e-12)
        assert observed[f"return_zscore_{window}"] == pytest.approx((stock_returns[at - 1] - mean(prior_returns)) / stdev(prior_returns))
        assert observed[f"vendor_volume_mean_{window}"] == pytest.approx(mean(prior_volume))
        assert observed[f"vendor_volume_std_{window}"] == pytest.approx(stdev(prior_volume))
        assert observed[f"vendor_relative_volume_{window}"] == pytest.approx(volume[at] / mean(prior_volume))
        assert observed[f"vendor_volume_zscore_{window}"] == pytest.approx((volume[at] - mean(prior_volume)) / stdev(prior_volume))
        assert observed[f"market_relative_zscore_spy_{window}"] == pytest.approx((difference - mean(prior_difference)) / stdev(prior_difference))

        stock_sample = stock_returns[at - window:at]
        bench_sample = bench_returns[at - window:at]
        assert observed[f"realized_volatility_{window}"] == pytest.approx(stdev(stock_sample) * sqrt(252))
        assert observed[f"downside_volatility_{window}"] == pytest.approx(sqrt(mean(min(r, 0) ** 2 for r in stock_sample) * 252))
        assert observed[f"beta_spy_{window}"] == pytest.approx(covariance(stock_sample, bench_sample) / variance(bench_sample))
        assert observed[f"correlation_iwm_{window}"] == pytest.approx(covariance(stock_sample, bench_sample) / (stdev(stock_sample) * stdev(bench_sample)))
        assert observed[f"rolling_max_drawdown_{window}"] == pytest.approx(max_drawdown(stock[at - window + 1:at + 1]))

    for window in (20, 50, 200):
        expected = mean(stock[at - window + 1:at + 1].tolist())
        assert observed[f"moving_average_{window}"] == pytest.approx(expected)
        assert observed[f"distance_moving_average_{window}"] == pytest.approx(stock[at] / expected - 1)
    for window in (20, 252):
        sample = stock[at - window + 1:at + 1]
        assert observed[f"distance_trailing_high_{window}"] == pytest.approx(stock[at] / max(sample) - 1)
        assert observed[f"distance_trailing_low_{window}"] == pytest.approx(stock[at] / min(sample) - 1)
    assert observed["historical_drawdown"] == pytest.approx(stock[at] / max(stock[:at + 1]) - 1)
    assert observed["vendor_daily_volume"] == volume[at]


def test_true_range_and_wilder_seed_and_recursive_state():
    close = np.array([100, 103, 99, 100, 108, 110, 107, 111], dtype=float)
    high = close + 2
    low = close - 1
    settings = MarketSettings(atr_period=3)
    result = compute_market(MarketSeries(close, high, low), settings=settings, groups=("risk",))
    tr = [max(high[index] - low[index], abs(high[index] - close[index - 1]), abs(low[index] - close[index - 1]))
          for index in range(1, len(close))]
    expected = [mean(tr[:3])]
    for value in tr[3:]:
        expected.append((2 * expected[-1] + value) / 3)
    np.testing.assert_allclose(result.values["true_range"][1:], tr, rtol=0, atol=1e-12)
    assert np.all(np.isnan(result.values["wilder_atr_3"][:3]))
    np.testing.assert_allclose(result.values["wilder_atr_3"][3:], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.values["atr_pct_3"][3:], np.array(expected) / close[3:], rtol=0, atol=1e-12)
    assert result.reasons["true_range"][0] == MarketReason.INSUFFICIENT_HISTORY


def test_constant_and_near_constant_windows_preserve_zero_variance_and_null_ratios():
    length = 85
    constant = np.ones(length)
    result = compute_market(series(constant * 100, volume=constant * 1e-15),
                            {"SPY": series(constant * 60 + np.arange(length) * 1e-14)})
    assert result.values["return_std_20"][-1] == 0
    assert result.values["realized_volatility_20"][-1] == 0
    assert result.values["rolling_max_drawdown_20"][-1] == 0
    for name in ("return_zscore_20", "vendor_relative_volume_20", "vendor_volume_zscore_20", "beta_spy_20", "correlation_spy_20"):
        assert np.isnan(result.values[name][-1])
        assert result.reasons[name][-1] == MarketReason.UNSTABLE_DENOMINATOR


def test_gaps_and_benchmark_alignment_with_configurable_minimum():
    stock = np.array([100, 101, 99, 102, 104, np.nan, 105, 106, 102, 103, 105, 108], dtype=float)
    benchmark = [80, 79, 81, 83, 82, 85, 82, 84, 83, 81, 85, 86]
    benchmark[8] = np.nan
    settings = MarketSettings(anomaly_windows=(3,), risk_windows=(5,), risk_minimum=2, atr_period=2)
    result = compute_market(series(stock, volume=np.where(np.isnan(stock), np.nan, 1000)),
                            {"SPY": series(benchmark, volume=np.where(np.isnan(benchmark), np.nan, 1000))}, settings)
    assert result.reasons["simple_return_1"][6] == MarketReason.MISSING_SESSION
    assert result.reasons["simple_return_5"][9] == MarketReason.MISSING_SESSION
    assert result.values["historical_drawdown"][6] == 0
    assert result.reasons["realized_volatility_5"][7] == MarketReason.MISSING_SESSION
    post_gap = [log(stock[7] / stock[6]), log(stock[8] / stock[7])]
    assert result.values["realized_volatility_5"][8] == pytest.approx(stdev(post_gap) * sqrt(252))
    assert result.reasons["relative_return_spy_1"][9] == MarketReason.MISSING_BENCHMARK_SESSION
    assert result.reasons["beta_spy_5"][10] == MarketReason.MISSING_BENCHMARK_SESSION
    assert np.isfinite(result.values["beta_spy_5"][11])
    assert result.reasons["wilder_atr_2"][7] == MarketReason.MISSING_SESSION
    assert np.isfinite(result.values["wilder_atr_2"][8])


def test_splits_identity_and_quarantine_do_not_leak_into_comparison_windows():
    source = np.r_[np.linspace(85, 104, 25), np.linspace(52, 55, 35)]
    split = np.arange(len(source)) == 25
    identity = np.arange(len(source)) == 51
    excluded = np.arange(len(source)) == 56
    raw = compute_market(series(source, split_before=split, identity_break=identity, excluded=excluded))
    assert raw.reasons["simple_return_1"][25] == MarketReason.KNOWN_SPLIT_DISCONTINUITY
    assert raw.reasons["true_range"][25] == MarketReason.KNOWN_SPLIT_DISCONTINUITY
    assert raw.reasons["moving_average_20"][43] == MarketReason.KNOWN_SPLIT_DISCONTINUITY
    assert np.isfinite(raw.values["moving_average_20"][44])
    assert raw.reasons["vendor_volume_mean_20"][25] == MarketReason.VALID
    assert raw.reasons["vendor_relative_volume_20"][25] == MarketReason.KNOWN_SPLIT_DISCONTINUITY
    assert raw.reasons["simple_return_5"][55] == MarketReason.IDENTITY_DISCONTINUITY
    assert raw.reasons["vendor_daily_volume"][56] == MarketReason.SOURCE_EXCLUSION
    assert raw.reasons["simple_return_1"][57] == MarketReason.SOURCE_EXCLUSION

    suspect = compute_market(series(source))
    assert suspect.flags["suspect_price_discontinuity"][25]
    assert suspect.reasons["simple_return_1"][25] == MarketReason.SUSPECT_PRICE_DISCONTINUITY
    assert suspect.reasons["vendor_relative_volume_20"][26] == MarketReason.SUSPECT_PRICE_DISCONTINUITY

    adjusted = source.copy()
    adjusted[:25] /= 2
    compatible = compute_market(series(adjusted, price_basis="split_adjusted_price", split_before=split),
                                {"SPY": series(source)})
    assert compatible.values["simple_return_1"][25] == pytest.approx(0)
    assert compatible.reasons["vendor_relative_volume_20"][25] == MarketReason.KNOWN_SPLIT_DISCONTINUITY
    assert compatible.reasons["relative_return_spy_1"][25] == MarketReason.INCOMPATIBLE_BENCHMARK_BASIS
    assert compatible.flags["spy_incompatible_benchmark_basis"][25]
    unresolved = compute_market(series(adjusted, price_basis="split_adjusted_price", action_break=split))
    assert unresolved.reasons["simple_return_1"][25] == MarketReason.UNRESOLVED_ACTION_DISCONTINUITY
    assert unresolved.reasons["vendor_relative_volume_20"][25] == MarketReason.UNRESOLVED_ACTION_DISCONTINUITY


def test_strict_market_does_not_include_unverified_stock_or_benchmark_observations():
    stock, benchmark, volume = varied_series()
    raw = series(stock, volume=volume)
    peer = series(benchmark)
    strict = compute_market(raw, {"SPY": peer}, mode="strict")
    exploratory = compute_market(raw, {"SPY": peer}, mode="exploratory")
    assert all(np.isnan(value).all() for value in strict.values.values())
    assert strict.reasons["simple_return_1"][-1] == MarketReason.UNVERIFIED_MARKET_AVAILABILITY_OR_BASIS
    assert np.isfinite(exploratory.values["simple_return_1"][-1])
    qualified = compute_market(series(stock, verified=True), {"SPY": peer}, mode="strict")
    assert np.isfinite(qualified.values["simple_return_1"][-1])
    assert qualified.reasons["relative_return_spy_1"][-1] == MarketReason.UNVERIFIED_BENCHMARK_AVAILABILITY_OR_BASIS


def test_future_observations_and_benchmarks_cannot_change_prior_market_features():
    stock, benchmark, volume = varied_series()
    cutoff = 280
    start = compute_market(series(stock, volume=volume), {"SPY": series(benchmark)})
    stock[cutoff + 1:] *= 4
    benchmark[cutoff + 1:] = 0
    volume[cutoff + 1:] *= 7
    after = compute_market(series(stock, volume=volume), {"SPY": series(benchmark)})
    for name, values in start.values.items():
        np.testing.assert_array_equal(after.values[name][:cutoff + 1], values[:cutoff + 1], err_msg=name)
        np.testing.assert_array_equal(after.reasons[name][:cutoff + 1], start.reasons[name][:cutoff + 1], err_msg=name)
    assert after.reasons["simple_return_1"][cutoff + 1] == MarketReason.SUSPECT_PRICE_DISCONTINUITY


def test_return_and_volume_baselines_exclude_current_observation():
    stock, benchmark, volume = varied_series()
    at = 100
    first = compute_market(series(stock, volume=volume), {"SPY": series(benchmark)})
    stock[at] *= 1.2
    benchmark[at] *= 1.1
    volume[at] *= 2
    second = compute_market(series(stock, volume=volume), {"SPY": series(benchmark)})
    for name in ("return_mean_20", "return_std_20", "market_relative_mean_spy_20", "market_relative_std_spy_20",
                 "vendor_volume_mean_20", "vendor_volume_std_20"):
        assert second.values[name][at] == first.values[name][at]
    for name in ("return_zscore_20", "market_relative_zscore_spy_20", "vendor_volume_zscore_20", "vendor_relative_volume_20"):
        assert second.values[name][at] != first.values[name][at]


def test_bounded_incremental_context_and_anchors_match_full_calculation():
    stock, benchmark, volume = varied_series(720)
    stock[:350] += 200
    stock[350:] += 150
    first = 425
    cutoff = 685
    full = compute_market(series(stock, volume=volume), {"SPY": series(benchmark)})
    saved = compute_market(series(stock[:cutoff], volume=volume[:cutoff]), {"SPY": series(benchmark[:cutoff])})
    anchor = first
    incremental = compute_market(series(stock[first:], volume=volume[first:]), {"SPY": series(benchmark[first:])},
                                 atr_anchor=(anchor - first, saved.values["wilder_atr_14"][anchor]),
                                 historical_high_anchor=(anchor - first, saved.values["historical_high"][anchor]))
    assert np.isnan(incremental.values["true_range"][0])
    for name, values in full.values.items():
        np.testing.assert_allclose(incremental.values[name][cutoff - first:], values[cutoff:], rtol=1e-9, atol=1e-10, err_msg=name)
        np.testing.assert_array_equal(incremental.reasons[name][cutoff - first:], full.reasons[name][cutoff:], err_msg=name)

    stock[410] *= 1.1
    corrected = compute_market(series(stock, volume=volume), {"SPY": series(benchmark)})
    assert corrected.values["wilder_atr_14"][500] != full.values["wilder_atr_14"][500]
    np.testing.assert_array_equal(corrected.values["wilder_atr_14"][:410], full.values["wilder_atr_14"][:410])


def test_selective_groups_and_explicit_invalid_row_policy():
    prices = MarketSeries(close=[10.0, np.nan, 10.0, 11.0, 12.0], high=[11.0] * 5, low=[10.0] * 5,
                          volume=[0, -1, 0, np.nan, 20], present=[True, True, True, False, True])
    settings = MarketSettings(anomaly_windows=(3,), risk_windows=(3,), atr_period=2)
    result = compute_market(prices, settings=settings, groups=("volume", "risk"))
    assert set(result.values) == {name for name, definition in market_definitions(settings).items()
                                  if definition["group"] in {"volume", "risk"}}
    assert result.values["vendor_daily_volume"][0] == 0
    assert result.reasons["vendor_daily_volume"][1] == MarketReason.INVALID_VOLUME
    assert result.reasons["vendor_daily_volume"][3] == MarketReason.MISSING_SESSION
    assert result.reasons["true_range"][4] == MarketReason.INVALID_OHLC_RANGE
    with pytest.raises(ValueError, match="same contiguous session axis"):
        compute_market(prices, {"SPY": series([100.0, 101.0])})

    invalid_close = compute_market(MarketSeries(close=[100, 101, 102, 0], volume=[10] * 4),
                                   settings=settings, groups=("volume",))
    assert invalid_close.values["vendor_daily_volume"][-1] == 10
    assert invalid_close.reasons["vendor_relative_volume_3"][-1] == MarketReason.INVALID_PRICE



def test_gap_has_no_daily_vector_even_when_prior_statistics_are_known():
    close, benchmark, volume = varied_series()
    volume = volume.astype(float)
    close[65] = volume[65] = np.nan
    result = compute_market(series(close, volume=volume), {"SPY": series(benchmark)})
    assert all(np.isnan(values[65]) for values in result.values.values())
    assert result.reasons["vendor_volume_mean_20"][65] == MarketReason.MISSING_SESSION
    assert result.reasons["return_mean_20"][65] == MarketReason.MISSING_SESSION
