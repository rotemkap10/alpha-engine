from datetime import UTC, date, datetime
from pathlib import Path
import importlib.util

import numpy as np
import pytest

from alpha_engine.features.phase6a_evaluation import fit_model
from alpha_engine.features.phase6a_inputs import folds_for, prices
from alpha_engine.features.phase6a_metrics import nonoverlap
from alpha_engine.features.research_universe import grid
from alpha_engine.features.return_labels import Leg, Request, plan_window


def test_fold_excludes_labels_maturing_on_the_embargo_boundary():
    cal=grid(date(2020,1,1),date(2023,1,1))
    days,_,index=cal
    start=date(2021,4,1)
    embargo=index[start]-5
    on=days[embargo-62]
    before=days[embargo-63]
    rows=[{"decision_session":day} for day in (before,on,start)]
    windows=[plan_window(cal,r["decision_session"],60) for r in rows]
    fold=folds_for(rows,windows,cal,{"date_bounds":["2021-04-01","2021-09-01"],
                                   "embargo_sessions":5})[0]
    assert windows[1].maturity==days[embargo]
    assert fold["train"].tolist()==[True,False,False]
    assert fold["validation"].tolist()==[False,False,True]
    assert fold["purged"]==1


def test_pricing_rejects_locked_requests_before_db_access():
    cal=grid(date(2022,9,1),date(2023,1,1))
    window=plan_window(cal,date(2022,12,1),60)
    req=Request(window,Leg("asset-id",("identity",),("terms",)),
                Leg("seed-iwm",("identity",),("terms",)),"split_adjusted_price")
    class NoDatabase:
        read_only=True
        @property
        def db(self):
            pytest.fail("Held-out pricing accessed the database")
    with pytest.raises(ValueError,match="crossed an evidence gate"):
        prices(NoDatabase(),[{}],[(req,)])


def test_point_calibration_ignores_validation_outcomes_and_preserves_increasing_order():
    x={"raw_252_21_price_momentum":np.array([0.,1.,2.,3.,4.])}
    outcome=np.array([0.,.1,.2,1.,4.])
    train=np.array([True,True,True,False,False])
    valid=~train
    estimate,_=fit_model("momentum",x,outcome,train,valid,{})
    outcome[valid]=-50
    altered,_=fit_model("momentum",x,outcome,train,valid,{})
    np.testing.assert_array_equal(estimate,altered)
    assert estimate[1]>estimate[0]


def test_nonoverlap_never_compounds_a_conflicting_month():
    def row(start,stop,gross):
        return {"decision":date(2022,1,start),"entry":date(2022,1,start),"exit":date(2022,1,stop),
                "top":gross,"positions":{"a":(1.,gross)},"SPY":0.,"IWM":0.,"equal_weight":0.}
    out=nonoverlap([row(1,5,.20),row(3,10,20.),row(6,11,-.25)],(0,100))
    assert out["holdings"]==2
    assert out["portfolio"]["0"]["compound"]==pytest.approx(-.1)
    assert out["portfolio"]["0"]["endpoint_max_drawdown"]==pytest.approx(-.25)
    assert out["portfolio"]["100"]["compound"]==pytest.approx(1.19*.74-1)


def test_launchd_uses_exchange_clock_holiday_and_exclusive_cutoff():
    config_path=Path(__file__).resolve().parents[1]/"scripts/shadow_launchd.py"
    module=importlib.util.spec_from_file_location("shadow_launchd",config_path)
    wrapper=importlib.util.module_from_spec(module)
    module.loader.exec_module(wrapper)
    assert wrapper.eligible(datetime(2026,11,27,13,30,tzinfo=UTC))
    assert wrapper.eligible(datetime(2026,7,6,12,30,tzinfo=UTC))
    assert not wrapper.eligible(datetime(2026,11,26,13,30,tzinfo=UTC))
    assert not wrapper.eligible(datetime(2026,11,27,14,tzinfo=UTC))
    assert {"Minute":30} in wrapper.configuration()["StartCalendarInterval"]
