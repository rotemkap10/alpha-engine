import numpy as np
import pytest

from alpha_engine.features.classification import binary_scores, predict_arm, within_month_ranks

POLICY = {"logistic_l2": .05, "logistic_max_steps": 50, "logistic_tolerance": 1e-9,
          "outlier_quantiles": [.01, .99], "market_features": ["x"], "fundamental_features": ["f"],
          "probability_threshold": .5, "probability_epsilon": 1e-12, "calibration_bins": 10}


def test_formation_ranks_use_entire_month_and_average_ties():
    ranks = within_month_ranks(np.array([1., 1., 4., 9., -1., 1.]), np.array([1, 1, 1, 1, 2, 2]))
    np.testing.assert_allclose(ranks, [-.25, -.25, .125, .375, -.25, .25])


def test_classifier_does_not_use_validation_classes():
    dates = np.array([1,1,1,2,2,2,3,3,3])
    x = np.array([-.2,0,.2,-.2,0,.2,-.2,.1,.2])
    predictors = {"x":x,"f":x[::-1],"raw_momentum":x}
    labels = np.array([0,0,1,0,1,1,0,0,1])
    train = dates<3
    for arm in ("training_probability","momentum","logistic_market","logistic_combined"):
        p, score, info = predict_arm(arm, predictors, dates, labels, train, ~train, POLICY)
        modified = labels.copy()
        modified[~train] = 1-modified[~train]
        new_p, new_score, new_info = predict_arm(arm, predictors, dates, modified, train, ~train, POLICY)
        np.testing.assert_array_equal(p, new_p)
        np.testing.assert_array_equal(score, new_score)
        assert info == new_info


def test_momentum_probability_is_monotone_even_when_historical_slope_is_negative():
    dates = np.array([1,1,2,2,3,3])
    x = np.array([0.,1.,0.,1.,0.,1.])
    classes = np.array([1,0,1,0,1,0])
    p, ranking, details = predict_arm("momentum", {"raw_momentum":x}, dates, classes, dates<3, dates==3, POLICY)
    np.testing.assert_array_equal(p, [.5,.5])
    np.testing.assert_array_equal(ranking, [0.,1.])
    assert details["coefficients"]["raw_momentum"] == 0


def test_constant_scores_match_prevalence_and_discrimination_math():
    y = np.array([0,0,1,1])
    p = np.array([.1,.4,.35,.8])
    metrics = binary_scores(y, p, p, POLICY, excess=np.array([-.2,-.01,.02,.03]))
    assert metrics["roc_auc"] == pytest.approx(.75)
    assert metrics["average_precision"] == pytest.approx(5/6)
    assert metrics["balanced_accuracy"] == pytest.approx(.75)
    assert metrics["brier"] == pytest.approx(np.mean((p-y)**2))
    assert sum(b["rows"] for b in metrics["calibration"]) == 4
    constant = binary_scores(y, np.ones(4)*.5, np.ones(4)*.5, POLICY)
    assert constant["roc_auc"] == .5 and constant["average_precision"] == .5
