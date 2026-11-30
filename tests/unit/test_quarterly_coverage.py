from datetime import date, datetime, timezone
from decimal import Decimal

from scripts.audit_quarterly_fundamentals import measure, select_metric
from alpha_engine.data.universe import classify


def test_fund_name_with_common_share_suffix_keeps_etfs_separate():
    assert classify("Morgan Stanley Emerging Markets Domestic Debt Fund, Inc. Common Stock", "N") == "fund"
    assert classify("Example Income Fund Common Shares", "Y") == "etf"
    assert classify("Example Realty Trust Common Stock", "N") == "common_stock"


def test_ytd_differencing_does_not_subtract_eps_or_mix_units():
    start = date(2025, 1, 1)
    march, june = date(2025, 3, 31), date(2025, 6, 30)
    prior = (8100, "q1", march, march)
    current = (8101, "q2", june, june)
    cash = "NetCashProvidedByUsedInOperatingActivities"
    eps = "EarningsPerShareDiluted"
    data = {"q1": {(cash, "USD", start, march): {Decimal(10)}},
            "q2": {(cash, "USD", start, june): {Decimal(25)},
                   (eps, "USD/shares", start, june): {Decimal("1.5")}}}
    flag, inputs, _ = select_metric("operating_cash_flow", current, prior, data)
    assert flag == "derived"
    assert inputs[0][2] - inputs[1][2] == Decimal(15)
    assert select_metric("diluted_eps", current, prior, data)[0] == "ytd_only"
    assert select_metric("operating_cash_flow", current, None, data)[0] == "ytd_only"
    data["q1"] = {(cash, "CAD", start, march): {Decimal(10)}}
    assert select_metric("operating_cash_flow", current, prior, data)[0] == "ytd_only"


def test_audit_flags_missing_quarter_and_later_comparative():
    first, third = date(2025, 3, 31), date(2025, 9, 30)
    original = datetime(2025, 5, 1, tzinfo=timezone.utc)
    later = datetime(2025, 11, 1, tzinfo=timezone.utc)
    quarters = [(1, "first", first, original, 2025, "Q1", "10-Q"),
                (1, "third", third, later, 2025, "Q3", "10-Q")]
    eps = "EarningsPerShareDiluted"
    facts = [(1, acc, eps, "USD/shares", start, end, value, at)
             for acc, start, end, value, at in (
                 ("first", date(2025, 1, 1), first, "1", original),
                 ("third", date(2025, 1, 1), first, "2", later),
                 ("third", date(2025, 7, 1), third, "3", later),
             )]
    cells, issuers = measure(quarters, facts, [{"cik": 1}])
    eps_cells = [row for row in cells if row["metric"] == "diluted_eps"]
    assert [row["status"] for row in eps_cells] == ["direct", "missing_period", "direct"]
    assert eps_cells[0]["changed_value_in_later_filing"]
    assert issuers[0]["longest_direct_eps_run"] == 1
