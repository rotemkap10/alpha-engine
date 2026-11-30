from datetime import UTC, date, datetime
import math

import numpy as np
import pytest

from alpha_engine.data.providers.transport import ProviderError
from alpha_engine.features.action_pilot import ActionsHTTP, action_window, compare_bars, split_check, verified_action
from alpha_engine.features.earnings_pilot import FilingHTML, eligible_decision, exhibit_url, timing_row
from alpha_engine.features.market import MarketSeries
from alpha_engine.features.momentum_readiness import historical_slices, monthly_schedule, open_presence, predictor, presence
from alpha_engine.features.regimes import HOLDOUT_START
from alpha_engine.features.source import grid, market_inputs


def make_bar(price, volume):
    return {**dict.fromkeys(("o","h","l","c"), price), "v":volume}


def test_split_factor_and_cash_event_validation():
    day = date(2020,8,31)
    raw = {date(2020,8,28):make_bar(400,130), day:make_bar(101,500)}
    adjusted = {date(2020,8,28):make_bar(100,520), day:make_bar(101,500)}
    result = compare_bars(raw, adjusted, day)
    assert split_check(result, 4)
    assert result["on_or_after"]["median_adjusted_to_raw"]["v"] == 1
    case = {"day":"2020-08-31","symbols":["ABC"],"type":"cash_dividend","amount":.23}
    good = {"symbol":"ABC","ex_date":"2020-08-31","rate":.23}
    wrong_date = {**good,"ex_date":"2023-01-03"}
    assert verified_action(case, [good,wrong_date]) == [(good, day)]
    assert not verified_action(case, [{**good,"rate":.25}])


def test_merge_effective_date_separate_and_hard_action_window_guard():
    case = {"day":"2022-10-27","symbols":["XYZ"],"type":"cash_merger","amount":54.2}
    action = {"acquiree_symbol":"XYZ","effective_date":"2022-10-28","rate":54.2}
    result = verified_action(case, [action])
    assert result[0][1] == date(2022,10,28)
    assert action_window(date(2022,10,27)) == (date(2022,10,20),date(2022,11,3))
    with pytest.raises(ValueError, match="holdout"):
        action_window(date(2022,12,27))


def test_alpaca_header_boundary():
    client = ActionsHTTP.__new__(ActionsHTTP)
    client._headers = {"APCA-API-KEY-ID":"fixture-only"}
    client.user_agent = "test"
    with pytest.raises(ProviderError, match="expected|Expected"):
        client._request("https://data.alpaca.markets/v2/orders?foo=1")
    with pytest.raises(ProviderError):
        client._request("https://some.example/v1/corporate-actions?symbols=ABC")
    req = client._request("https://data.alpaca.markets/v1/corporate-actions?symbols=ABC")
    assert req.headers["Apca-api-key-id"] == "fixture-only"


def test_sec_exhibit_selection_and_anchor_rejects_other_origins():
    path = "https://www.sec.gov/Archives/edgar/data/111/0000111/filing-index.html"
    html = FilingHTML("""<table>
      <tr><td>0</td><td>earnings release</td><td><a href="https://bad.example/ex.html">x</a></td><td>EX-99.1</td></tr>
      <tr><td>1</td><td>supplement</td><td><a href="sup.htm">sup</a></td><td>EX-99.2</td></tr>
      <tr><td>2</td><td>Earnings Release</td><td><a href="ex.htm">ex</a></td><td>EX-99.1</td></tr>
    </table>""")
    assert exhibit_url(path, html) == path.replace("filing-index.html","ex.htm")


def test_timing_keeps_date_only_unknown_and_distinguishes_open():
    days, opens, _ = grid(date(2022,7,25),date(2022,7,29))
    case = {"ticker":"ABC","cik":12,"release_date":"2022-07-26","period_end":"2022-06-30"}
    filing = {"form":"8-K","acceptance_at":datetime(2022,7,26,11,tzinfo=UTC)}
    early = {"time":"2022-07-26T06:55:00-04:00","precision":"minute"}
    result = timing_row(case, early, [filing], None, days, opens)
    assert result["public_release_decision_session"] == date(2022,7,26)
    assert result["item_2_02_decision_session"] == date(2022,7,26)
    date_only = timing_row(case, {"time":None,"precision":"date"}, [filing], None, days, opens)
    assert date_only["public_release_decision_session"] is None
    assert eligible_decision(datetime(2022,7,26,13,30,tzinfo=UTC),days,opens) == date(2022,7,27)
    with pytest.raises(ValueError, match="pre-holdout"):
        eligible_decision(datetime(2023,1,3,14,tzinfo=UTC),days,opens)


def make_series(close, volume=None, split=None):
    flags = np.zeros(len(close),dtype=bool)
    return MarketSeries(close=close, volume=volume if volume is not None else np.full(len(close),100.),
                        excluded=flags, split_before=split if split is not None else flags, identity_break=flags,
                        action_break=flags)


def momentum(series):
    return predictor(280,(series,*historical_slices(series)),252,21)


def test_momentum_skips_recent_month_and_ignores_postdecision_prices():
    close = np.arange(300,dtype=float) + 300
    signal = momentum(make_series(close))
    assert signal[0] == "eligible_exploratory"
    assert math.isclose(signal[1],close[259]/close[28]-1)
    changed = close.copy()
    changed[260:281] *= 1.03
    changed[281:] *= 10
    assert momentum(make_series(changed))[1] == signal[1]


def test_reject_zero_trade_placeholder_without_imputing_and_label_split():
    close = np.arange(300,dtype=float) + 300
    volume = np.full(len(close),100.)
    volume[100] = 0
    assert momentum(make_series(close,volume))[0] == "zero_vendor_volume_in_ranking_history"
    volume[280] = 0
    assert momentum(make_series(close,volume))[0] == "zero_vendor_volume_anchor"
    split = np.zeros(len(close),dtype=bool)
    split[270] = True
    assert momentum(make_series(close,split=split))[0] == "suspected_or_known_action_or_identity_break"


def test_momentum_presence_only_and_holdout_censoring():
    days, opens, _ = grid(date(2022,8,5),HOLDOUT_START)
    records = monthly_schedule(days,opens,1,63)
    sept, *_, dec = records
    assert sept["decision"] == date(2022,9,1)
    assert sept["exit"]-sept["entry"] == 63
    assert dec["exit"] is None
    has_open = np.ones(len(days),dtype=bool)
    assert presence(has_open,dec) == ("censored_before_holdout",True,False,False)
    assert presence(has_open,sept) == ("complete_presence",True,True,True)
    has_open[sept["entry"]+1] = False
    assert presence(has_open,sept) == ("missing_open_presence",True,True,False)


def test_momentum_store_projection_returns_no_numeric_open():
    calendar = grid(date(2022,8,5),HOLDOUT_START)
    calls = []
    class Recorder:
        def execute(self, query, params):
            calls.append((query,params))
            return self
        def fetchall(self):
            return []
        def query(self, query, params):
            calls.append((query,params))
            return []
    class StoreStub:
        db = Recorder()
        query = db.query
    open_presence(StoreStub(), ("x",), calendar[0][0], calendar)
    assert "SELECT security_id,session\n" in calls[0][0]
    assert "volume>0" in calls[0][0]
    assert HOLDOUT_START in calls[0][1]
    market_inputs(StoreStub(), ("x",), calendar[0][0], HOLDOUT_START,daily_fields=("close","volume"))
    assert "SELECT security_id,session,close,volume,adjustment" in calls[1][0]
    with pytest.raises(ValueError,match="projection"):
        market_inputs(StoreStub(),("x",),calendar[0][0],HOLDOUT_START,daily_fields=("future_return",))
