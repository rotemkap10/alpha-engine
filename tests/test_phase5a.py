from datetime import date, timedelta

import duckdb
import pytest

from alpha_engine.features.research_benchmark import evaluate_momentum, rank_quintiles
from alpha_engine.features.research_universe import ActionWindow, Cover, action_terms, cover_claims, intervals_for
from alpha_engine.features.return_labels import Adjustment, Leg, Request, Window, evaluate, path_reasons, plan_window
from alpha_engine.features.source import RAW_BASIS
from alpha_engine.features.text_readiness import date_bridge


def test_cover_bookends_are_reusable_but_a_conflicting_ticker_breaks_span():
    ref = {"security_id": "id", "cik": 123, "ticker": "ACME", "exchange": "XNYS"}
    days = [date(2020, month, 1) for month in range(1, 6)]

    def point(day, symbol="ACME"):
        return Cover(day, symbol, "XNYS", "class a", str(day), "https://sec.example", "hash")

    points = [point(days[0]), point(days[1]), point(days[3]), point(days[4])]
    assert intervals_for(ref, points)[0].brackets(days[1], days[3])
    intervals = intervals_for(ref, [*points, point(days[2], "OTHER")])
    assert len(intervals) == 2 and not any(w.brackets(days[1], days[3]) for w in intervals)
    assert not intervals_for(ref, [point(days[0])])


def test_cover_does_not_promote_warrants_described_by_the_underlying_stock():
    body = b"""
      <ix:nonNumeric name="dei:EntityCentralIndexKey" contextRef="identity">0000000123</ix:nonNumeric>
      <ix:nonNumeric name="dei:TradingSymbol" contextRef="share">ACME</ix:nonNumeric>
      <ix:nonNumeric name="dei:Security12bTitle" contextRef="share">Warrants to purchase Common Stock</ix:nonNumeric>
      <ix:nonNumeric name="dei:SecurityExchangeName" contextRef="share">NYSE</ix:nonNumeric>
    """
    receipt = {"filed_date": "2020-01-20", "accession": "a", "document_url": "https://sec.example/a"}
    assert cover_claims(body, receipt, 123, "hash").pop().share_class == "other"


def test_a_split_needs_independent_terms_and_no_rebasing_at_entry():
    start, action, end = (date(2021, 1, d) for d in (4, 8, 15))
    terms = {"ex_date": str(action), "new_rate": 4, "old_rate": 1, "id": "provider"}
    evidence = ActionWindow(start, end, ("receipt",), (("forward_splits", terms),))
    official = {"market_session": str(action), "basis": "new_shares_per_old_share", "event_id": "official",
                "source_ids": ["filing"], "consideration_legs": [{"type": "share_ratio", "numerator": 4,
                                                                  "denominator": 1}]}
    changes, why = action_terms(evidence, [official], start, end, formation=False)
    assert changes == (Adjustment(action, ("provider", "official", "filing"), 4),) and not why
    assert action_terms(evidence, [official], action, end, formation=False) == ((), ())
    assert "split_in_raw_ranking_window" in action_terms(evidence, [official], start, end, formation=True)[1]
    assert "split_ratio_not_independently_reconciled" in action_terms(evidence, [], start, end, formation=False)[1]


class TestStore:
    __test__ = False
    read_only = True

    def __init__(self, db):
        self.db = db

    def query(self, sql, bind):
        cursor = self.db.execute(sql, bind)
        names = [x[0] for x in cursor.description]
        return [dict(zip(names, row)) for row in cursor.fetchall()]


def test_research_labels_keep_source_marks_bases_and_explicit_censors():
    db = duckdb.connect()
    db.execute("""CREATE TABLE daily_prices(security_id VARCHAR, session DATE, open DOUBLE, close DOUBLE,
        volume DOUBLE, provider VARCHAR, adjustment VARCHAR, currency VARCHAR, source_url VARCHAR,
        payload_sha256 VARCHAR, retrieved_at TIMESTAMPTZ)""")
    decision, entry, exit_, maturity = (date(2022, 12, d) for d in (6, 7, 14, 15))
    db.executemany("INSERT INTO daily_prices VALUES (?,?,?,999,100,'alpaca',?,'USD','source','digest',now())", [
        (sid, session, value, RAW_BASIS) for sid, session, value in
        [("a", entry, 50), ("a", exit_, 26), ("b", entry, 100), ("b", exit_, 105)]])
    evidence = ("source",)
    a = Leg("a", evidence, evidence, (Adjustment(exit_, evidence, 2, 1),), complete_total_return_evidence=True)
    b = Leg("b", evidence, evidence, complete_total_return_evidence=True)
    window = Window(decision, 5, entry, exit_, maturity)
    price = Request(window, a, b, "split_adjusted_price")
    total = Request(window, a, b, "total_return")
    missing = Request(window, Leg("missing", evidence, evidence), b, "split_adjusted_price")
    store = TestStore(db)
    requests = price, total, missing
    labels = evaluate(store, requests, registered_windows=requests)
    assert labels[0]["excess"] == pytest.approx(-.01)
    assert labels[1]["asset"] == pytest.approx(.08)
    assert labels[1]["excess"] == pytest.approx(.03)
    assert all(mark["payload_sha256"] == "digest" for mark in labels[0]["marks"])
    assert labels[2]["status"] == "missing"
    with pytest.raises(ValueError, match="registered windows"):
        evaluate(store, [total], registered_windows=[price])
    incomplete = Request(window, Leg("a", evidence, evidence), b, "total_return")
    assert path_reasons(incomplete) == ("asset:distribution_or_terminal_economics_unverified",)
    locked = Request(Window(decision, 5, entry, exit_, date(2023, 1, 3)), a, b, "total_return")
    assert evaluate(store, [locked], registered_windows=[locked])[0]["status"] == "censored"
    db.close()


def test_window_and_text_availability_use_session_positions_and_holdout():
    days = tuple(date(2022, 12, 12)+timedelta(days=i) for i in range(19) if i % 7 < 5)
    calendar = days, (), {d: i for i, d in enumerate(days)}
    assert date_bridge(date(2022, 12, 17), calendar) == date(2022, 12, 19)
    assert date_bridge(days[-1], calendar) is None
    assert plan_window(calendar, days[0], 5).maturity == days[7]
    assert not plan_window(calendar, days[-4], 5).mature
    with pytest.raises(ValueError, match="matching registration"):
        plan_window(calendar, days[0], 63)


def test_failed_momentum_gate_returns_without_access_to_rank_or_price_data(tmp_path):
    gate = {"passed": False}
    audit = {"expanded_cached_evidence": {"paired_benchmark_readiness": gate, "formation_readiness": gate}}
    assert not evaluate_momentum(None, None, tmp_path, audit, None)["evaluated"]
    assert not (tmp_path/"momentum_freeze.json").exists()
    day = date(2021, 1, 4)
    rows = [{"decision_session": day, "security_id": str(i), "signal": 0.2} for i in reversed(range(5))]
    assert [(r["security_id"], r["quintile"]) for r in rank_quintiles(rows)] == [(str(i), i+1) for i in range(5)]
