from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def research_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_earnings_clock_defers_early_close_late_acceptances():
    from phase11_data import NY, event_session

    days = [date(2022, 11, 25), date(2022, 11, 28), date(2022, 11, 29)]
    index = {day: n for n, day in enumerate(days)}
    closes = [datetime.combine(day, datetime.min.time(), NY).replace(hour=hour)
              for day, hour in zip(days, (13, 16, 16), strict=True)]
    before = datetime(2022, 11, 25, 12, 44, tzinfo=NY)
    near_close = before.replace(minute=46)
    assert event_session(before, days, index, closes, earnings=True) == 0
    assert event_session(near_close, days, index, closes, earnings=True) == 1
    assert event_session(near_close, days, index, closes, earnings=False) == 0
    assert event_session(near_close.replace(hour=17, minute=30), days, index, closes, earnings=False) == 1
    assert event_session(before + timedelta(days=1), days, index, closes, earnings=True) == 1


def test_industry_factor_excludes_focal_and_requires_five_peers():
    from phase11_reversal import factors

    daily = np.array([.4, .01, .02, .03, .04, .05, .07])
    close = np.column_stack([np.ones(7), np.exp(daily)])
    industry = np.array([[5, 5]] * 6 + [[0, 0]])
    blocked = np.zeros_like(industry, dtype=bool)
    _, iwm, peers = factors(close, industry, blocked)
    assert peers[0, 1] == pytest.approx(.03)
    assert iwm[1] == pytest.approx(.07)
    blocked[3, 1] = True
    _, _, peers = factors(close, industry, blocked)
    assert np.isnan(peers[:, 1]).all()


def test_factor_residual_matches_prior_ols_and_ignores_future_rows():
    from phase11_reversal import regress

    rng = np.random.default_rng(5)
    market, industry = rng.normal(0, .01, (2, 180))
    shock = .7 * market + .3 * industry + rng.normal(0, .006, 180)
    now = 155
    design = np.column_stack([np.ones(180), market, industry])
    fit = slice(now - 130, now - 4)
    expected = np.linalg.lstsq(design[fit], shock[fit], rcond=None)[0]
    e = shock - design @ expected
    predicted = e[now - 4:now + 1].sum() / (e[now - 64:now - 4].std(ddof=1) * np.sqrt(5))
    days, ok, _, _, z, *_ = regress(shock, market, industry)
    idx = np.flatnonzero(days == now)[0]
    assert ok[idx]
    assert z[idx] == pytest.approx(predicted)
    shock[now + 1:] = 1
    assert regress(shock, market, industry)[4][idx] == pytest.approx(predicted)


def test_unpriced_entry_and_unresolved_terminal_stay_distinct():
    from phase11_outcomes import mark_panel

    close = np.full((2, 15), 10.)
    close[0, 11] = np.nan
    close[1, 1] = np.nan
    panel = {"days": list(range(15)), "marks": {"close": close},
             "actions": {"bad": np.zeros_like(close, dtype=bool), "halt_sessions": set(), "cash_terms": {}}}
    marks, fill, known, _ = mark_panel(panel, 0, [0, 1])
    assert fill.tolist() == [True, False]
    assert known.tolist() == [False, False]
    assert marks[0, -1] == 1
    assert np.isnan(marks[1]).all()
    assert not mark_panel(panel, 3, [0])[1].size


def test_same_close_sale_cannot_fund_new_sleeve():
    from phase11_outcomes import sleeve_portfolio

    days = [date(2020, 1, 2) + timedelta(days=i) for i in range(26)]
    panel = {"days": days, "marks": {"close": np.linspace(10, 11, len(days))[None, :]}}
    truth = np.array([True])
    first = (np.ones((1, 11)), truth, truth)
    second = (np.linspace(1, 2, 11)[None, :], truth, truth)
    orders = {0: first, 10: second}
    safe, _, _ = sleeve_portfolio(panel, orders, 0, 0)
    same_close, _, _ = sleeve_portfolio(panel, orders, 0, 0, settle_next_session=False)
    assert safe["total"] == pytest.approx(0)
    assert same_close["total"] == pytest.approx(.1)


def test_terminal_stress_targets_missing_exits_and_respects_market_halt():
    from phase11_outcomes import portfolio_terminal_mask

    prices = np.full((4, 15), 10.)
    prices[1, 11] = np.nan
    bad = np.zeros_like(prices, dtype=bool)
    bad[2, 5] = True
    halt = set()
    panel = {"marks": {"close": prices}, "actions": {"bad": bad, "halt_sessions": halt,
              "labels": {(2, 5): "terminal_cash_and_stock_entitlement"}}}
    idx = [0, 1, 2, 3]
    compatible = np.array([False, False, False, True])
    assert portfolio_terminal_mask(panel, 0, idx, compatible).tolist() == [True, False, False, True]
    halt.add(11)
    assert portfolio_terminal_mask(panel, 0, idx, compatible).all()


def test_item_one_graph_excludes_self_and_fits_local_vocabulary():
    from phase11_network import top_graph

    documents = {c: {"text": "banking finance" if c <= 6 else "cloud computing"} for c in range(1, 13)}
    graph, terms = top_graph(documents)
    assert terms == 4
    assert [item[0] for item in graph[1]] == [2, 3, 4, 5, 6]
    assert sum(item[1] for item in graph[1]) == pytest.approx(1)
    assert len(graph[12]) == 5


def test_refresh_is_outcome_locked_and_checks_actual_publication_clock():
    from phase11_data import NY
    from phase11_massive_refresh import readiness

    quiet = readiness(datetime(2026, 11, 27, 12, tzinfo=NY))
    assert quiet["due_daily_dates"] == []
    assert not any(r["due"] for r in quiet["short_interest_releases"])
    dates = readiness(datetime(2026, 12, 24, 18, tzinfo=NY))
    assert {r["publication_date"] for r in dates["short_interest_releases"] if r["due"]} == {"2026-12-09", "2026-12-24"}
    assert "2026-12-24" not in dates["due_daily_dates"]
    assert not dates["outcome_access"]
