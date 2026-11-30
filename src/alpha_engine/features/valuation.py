"""Historical valuation eligibility and formulas for separately verified inputs."""

from math import isfinite

from alpha_engine.features.fundamentals import VERIFIED
from alpha_engine.features.source import as_aware

VALUATION_NAMES = ("market_cap", "price_to_earnings", "price_to_sales", "earnings_yield",
                   "free_cash_flow_yield", "net_debt_to_market_cap")


def valuation_values(price, shares, fundamentals, *, cutoff):
    """Evaluate same-date verified unadjusted share evidence and already resolved financial inputs."""
    cutoff = as_aware(cutoff)
    missing = dict.fromkeys(VALUATION_NAMES)
    if price is None or shares is None:
        return missing, "missing_verified_price_or_share_count"
    if (price["security_id"] != shares["security_id"] or price["session"] != shares["measured_on"]
            or price["currency"] != "USD" or price["adjustment"] != "unadjusted_verified"):
        return missing, "incompatible_price_or_share_basis"
    clocks = price["available_at"], shares["availability_at"]
    if any(clock is None or as_aware(clock) >= cutoff for clock in clocks):
        return missing, "unverified_or_future_price_or_share_availability"
    if price["close"] is None or shares["shares"] is None:
        return missing, "missing_price_or_share_value"
    close, count = float(price["close"]), float(shares["shares"])
    cap = close * count
    if min(close, count, cap) <= 0 or not all(map(isfinite, (close, count, cap))):
        return missing, "invalid_price_or_share_count"

    def amount(name):
        record = fundamentals.get(name)
        if (record is None or record["availability_at"] is None or record["clock_basis"] != VERIFIED
                or as_aware(record["availability_at"]) >= cutoff or record["value"] is None):
            return None
        value = float(record["value"])
        return value if isfinite(value) else None

    earnings, sales = amount("ttm_net_income"), amount("ttm_revenue")
    fcf, debt = amount("ttm_free_cash_flow"), amount("net_debt")
    values = {"market_cap": cap, "price_to_earnings": cap / earnings if earnings and earnings > 0 else None,
              "price_to_sales": cap / sales if sales and sales > 0 else None,
              "earnings_yield": earnings / cap if earnings is not None else None,
              "free_cash_flow_yield": fcf / cap if fcf is not None else None,
              "net_debt_to_market_cap": debt / cap if debt is not None else None}
    return {name: value if value is None or isfinite(value) else None for name, value in values.items()}, None
