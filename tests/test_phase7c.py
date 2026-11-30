"""Tests for ex-ante universes and within-date target construction."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from alpha_engine.features.cross_sectional import center_targets, contextual_ranks
from alpha_engine.features.linear_metrics import top_weights


def test_ranks_use_finite_formation_before_outcome_censor_and_share_ties():
    values = np.array([1., 2., 2., 3., np.nan, 10., 8., 11.])
    dates = np.array([1, 1, 1, 1, 1, 2, 2, 2])
    formation = np.array([True, True, True, True, True, True, True, False])
    would_mark = np.array([True, True, False, False, True, True, True, False])
    ranks = contextual_ranks(values, dates, formation)
    assert_allclose(ranks, [-.375, 0., 0., .375, np.nan, .25, -.25, np.nan])
    omitted = contextual_ranks(values, dates, formation & would_mark)
    assert ranks[1] != omitted[1]
    assert np.isnan(ranks[4]) and np.isnan(ranks[7])


def test_centered_label_respects_mark_and_fold_reference():
    dates = np.array([1, 1, 1, 2, 2, 3])
    target = np.array([.25, -.25, np.nan, .10, -.40, .90])
    train = np.array([True, True, False, True, True, False])
    assert_allclose(center_targets(target, dates, train), [.25, -.25, np.nan, .25, -.25, np.nan])
    changed = target.copy()
    changed[-1] = 100.
    assert_array_equal(center_targets(changed, dates, train), center_targets(target, dates, train))


def test_top_weight_is_high_score_and_unpriced_tied_member_is_not_replaced():
    original = top_weights(np.array([8., 9., 9., 1., 0.]), .2)
    assert_allclose(original, [0., .5, .5, 0., 0.])
    observed = np.array([True, True, False, True, True])
    assert_allclose(original[observed] / original[observed].sum(), [0., 1., 0., 0.])
