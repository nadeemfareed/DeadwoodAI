"""Checks for smoothed distributions and spatial proxy metrics."""
import numpy as np

from deadwoodai.learning.ablation import metrics
from deadwoodai.learning.distributions import all_features, smooth_density, NAMES


def test_smoothed_density_integrates_and_is_finite():
    x, density, bandwidth = smooth_density(np.array([0., .1, .3, .8, 1.]), (0, 1))
    assert bandwidth > 0
    assert np.isfinite(density).all()
    assert np.isclose(density.sum()*(x[1]-x[0]), 1)


def test_feature_and_metric_shapes():
    features = all_features(np.array([[0, 255], [0, 120], [0, 50]], dtype=np.uint8))
    assert set(features) == set(NAMES)
    assert all(np.isfinite(v).all() for v in features.values())
    m = metrics(np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9]))
    assert m["auc"] == 1
