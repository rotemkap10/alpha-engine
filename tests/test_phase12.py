from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def research_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_trend_ties_share_top_fifth_before_missingness():
    from phase12_trend import ARMS, assign

    rows = [{"security_id":str(i),"momentum_log":1 if i>6 else 0,
             "trend_score":0,"compatibility":"missing" if i==8 else "compatible"} for i in range(10)]
    formed=assign(rows)
    for name in ARMS:
        assert sum(r[name] for r in formed)==pytest.approx(1.)
    assert formed[8]["momentum"]==pytest.approx(1/3)
    assert formed[8]["momentum_log"]==1
    assert formed[9]["momentum"]==pytest.approx(1/3)
    assert formed[8]["momentum_quintile"]==5


def test_trend_window_uses_next_open_and_next_session_maturity():
    from phase12_trend import window

    days=[date(2022,11,1)+timedelta(days=i) for i in range(26)]
    valid=window(days,1)
    assert valid.mature and valid.entry==days[2] and valid.exit==days[23] and valid.maturity==days[24]
    assert not window(days,3).mature


def test_weekly_portfolio_cannot_reuse_proceeds_at_the_sale_open():
    from phase12_trend_score import portfolio

    days=[date(2022,1,1)+timedelta(days=i) for i in range(46)]
    market=np.linspace(10,11,len(days))
    rising=np.linspace(1,2,22)
    plans={1:(0,np.ones(22),0.,1.),22:(0,rising,0.,1.)}
    result,nav=portfolio(days,0,plans,market,0,0)
    assert result["total"]==pytest.approx(0)
    assert nav[22]==pytest.approx(1)


def test_missing_trend_exit_stays_null_and_stressable(monkeypatch):
    import phase12_trend_score as score

    days=[date(2020,1,1)+timedelta(days=i) for i in range(112)]
    sec=SimpleNamespace(last=SimpleNamespace(day=days[-1]),cik=99)
    universe=SimpleNamespace(identity=lambda *_:sec,halt_sessions=set(),official={},actions={})
    monkeypatch.setattr(score,"action_terms",lambda *_args,**_kw:((),()))
    prices=np.full(len(days),10.)
    prices[87]=np.nan
    row={"security_id":"x","ticker":"X","compatibility":"missing_exit_open_or_volume"}
    values,fill,unresolved,outcome=score.path(universe,days,65,row,prices)
    assert fill and unresolved and outcome is None
    assert values[-1]==1
    universe.halt_sessions.add(str(days[87]))
    assert score.path(universe,days,65,row,prices)[2] is False


def test_overlapping_equal_arm_weights_cancel_with_issuer_bootstrap():
    from phase12_trend_score import inference

    t=np.array([3,3,7,7]); c=np.array([1,2,1,5]); v=np.array([.01,.03,-.02,.05]); w=np.full(4,.5)
    result=inference(t,c,v,w,w,21)
    assert result["mean"]==pytest.approx(0)
    assert result["ci95"]==pytest.approx([0,0])
