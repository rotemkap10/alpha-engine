"""Offline checks for the formation-first ranking protocol."""
from datetime import date
from pathlib import Path
import importlib.util

import numpy as np
import pytest

from alpha_engine.features.phase6a_inputs import folds_for
from alpha_engine.features.research_universe import LOCK, grid
from alpha_engine.features.return_labels import plan_window

spec = importlib.util.spec_from_file_location("rank_job", Path(__file__).resolve().parents[1]/"scripts/run_phase6d_rank.py")
if not spec.origin or not Path(spec.origin).is_file():
    spec = importlib.util.spec_from_file_location("rank_job", Path(__file__).with_name("run_phase6d_rank.py"))
rank_job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rank_job)


def test_ties_and_same_date_normalization():
    values = np.array([[1., 5.], [1., 0.], [4., 5.], [7000., 20.], [7010., 30.]])
    result = rank_job.current_ranks(values, np.array([1,1,1,2,2]))
    np.testing.assert_allclose(result[:3,0], [-1/6,-1/6,1/3])
    np.testing.assert_allclose(result[3:,0], [-.25,.25])
    np.testing.assert_allclose(result[:3,1], [1/6,-1/3,1/6])


def test_rank_fit_never_uses_validation_labels():
    raw = np.arange(12, dtype=float).reshape(-1, 1)
    labels = np.array([1., 3., 2., 2., 3., 4., 3., -1., 10., 4., 2., 6.])
    dates = np.repeat([1,2,3], 4)
    train, validation = dates<3, dates==3
    policy = {"outlier_quantiles":[.01,.99], "min_feature_observations":4, "penalty":.1}
    prediction, trace = rank_job.fit_rank(raw, labels, dates, train, validation, ["signal"], policy)
    labels[validation] *= -1000
    again, trace_again = rank_job.fit_rank(raw, labels, dates, train, validation, ["signal"], policy)
    np.testing.assert_array_equal(prediction, again)
    assert trace == trace_again


def test_formation_cutoff_stays_fixed_after_censoring():
    score = np.arange(10, dtype=float)
    observed = score != 9
    formed, weights, missing = rank_job.scored_weights(score, observed, .2)
    assert formed[-2:].tolist() == [.5, .5]
    assert missing == .5
    assert weights.tolist() == [0.]*8+[1.]
    with pytest.raises(ValueError):
        rank_job.scored_weights(score, score < 8, .2)


def test_five_session_embargo_applies_to_maturity_and_excludes_holdout():
    cal = grid(date(2020, 1, 1), LOCK)
    dates = [date(2020,11,2), date(2021,1,4), date(2021,4,1)]
    windows = [plan_window(cal, d, 60) for d in dates]
    folds = folds_for([{"decision_session":d} for d in dates], windows, cal,
                      {"date_bounds":["2021-04-01","2023-01-01"], "embargo_sessions":5})
    assert folds[0]["train"].tolist() == [True, False, False]
    assert folds[0]["validation"].tolist() == [False, False, True]
    assert all(w.maturity < LOCK for w in windows)
    assert not plan_window(cal, date(2022,11,1), 60).mature
