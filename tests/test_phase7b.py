"""Phase 7B price boundary, training clock and formation behavior."""
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from alpha_engine.features.downside_evaluation import forecast, label_loss, selection_weights
from alpha_engine.features.downside_inputs import trailing_risk


def test_terminal_loss_includes_exact_threshold_and_censors_missing():
    price_return = np.array([-.11, -.1, -.0999, .3, np.nan])
    assert_array_equal(label_loss(price_return), [1, 1, 0, 0, np.nan])


def test_trailing_risk_uses_twenty_returns_from_twenty_one_closes():
    returns = np.tile([-.02, .01], 10)
    market = 10*np.exp(np.r_[0, returns].cumsum())
    stock = 100*np.exp(np.r_[0, returns*2].cumsum())
    volume = np.r_[np.full(20, 100), 150]
    x = trailing_risk(stock[None, :], volume[None, :], market[None, :])[0]
    assert_allclose(x, [(returns*2).std(ddof=1)*np.sqrt(252), .04*np.sqrt(126),
                        1-stock.min()/stock[0], .5, market[-1]/market[0]-stock[-1]/stock[0],
                        2., np.log(np.median(stock[1:]*volume[1:])), 1.5])


def test_selection_uses_fixed_capacity_and_stable_identity_ties():
    ids = np.array(['e','a','b','c','d','f'])
    weights = selection_weights(np.array([5.,8.,8.,4.,3.,2.]), np.array([1.,9.,8.,2.,3.,4.]),
                                np.array([0.,2.,3.,1.,4.,5.]), ids, .2, .2)
    assert_allclose(weights['equal_weight'], [1/6]*6)
    assert_array_equal(weights['momentum'], [0,.5,.5,0,0,0])
    assert_array_equal(weights['volatility_filter'], [.5,0,0,.5,0,0])
    assert_array_equal(weights['learned_filter'], weights['momentum'])
    # An unpriced selected security remains in the formation weights with no replacement.
    assert weights['momentum'][np.array([True,False,True,True,True,True])].sum() == .5


def test_logistic_preprocessing_and_training_ignore_validation_outcomes():
    config = Path(__file__).resolve().parents[1]/'config/phase7b_downside_v1.json'
    policy = json.loads(config.read_text())
    n = 100
    days = np.arange(n)//10
    train = np.arange(n)<80
    valid = ~train
    y = (np.arange(n)%3==0).astype(float)
    values = np.linspace(-5., 5., n)
    x = {name:values.copy() for name in policy['market_features'] + policy['fundamentals']}
    secondary = policy['fundamentals'][1]
    x[secondary][::2] = np.nan
    expected = np.nanmedian(x[secondary][train])
    first = forecast('combined_logistic', x, days, y, train, valid, policy)
    y[valid] = 1-y[valid]
    second = forecast('combined_logistic', x, days, y, train, valid, policy)
    assert_allclose(first[0], second[0])
    assert first[2]['train_medians'][secondary] == expected
    assert secondary+'__missing' in first[2]['coefficients']
