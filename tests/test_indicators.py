"""Known-answer tests for debt/indicators.py. Run: python -m pytest tests"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from debt.indicators import (
    centroid_drift, scaler_staleness, segment_churn, forecast_mse,
)

CENTROIDS = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])


def test_centroid_drift_ignores_cluster_order():
    assert centroid_drift(CENTROIDS[[2, 0, 1]], CENTROIDS) == 0.0


def test_centroid_drift_grows_with_displacement():
    small = centroid_drift(CENTROIDS + 0.5, CENTROIDS)
    large = centroid_drift(CENTROIDS + 5.0, CENTROIDS)
    assert 0.0 < small < large


def test_scaler_staleness_zero_for_window_own_scaler():
    raw = np.random.RandomState(0).normal(5.0, 2.0, size=(200, 3))
    assert scaler_staleness(raw.mean(axis=0), raw.std(axis=0), raw) < 1e-12


def test_scaler_staleness_positive_for_shifted_window():
    raw = np.random.RandomState(0).normal(5.0, 2.0, size=(200, 3))
    assert scaler_staleness(raw.mean(axis=0), raw.std(axis=0), raw + 3.0) > 0.1


def test_segment_churn_matches_customers_by_id():
    prev_ids, prev_labels = ["a", "b", "c", "d"], np.array([0, 0, 1, 1])
    # Same customers in a different order, with the label names swapped:
    # the segmentation is identical, so churn must be zero.
    cur_ids, cur_labels = ["d", "c", "b", "a", "new"], np.array([0, 0, 1, 1, 1])
    churn, n_common = segment_churn(prev_ids, prev_labels, cur_ids, cur_labels)
    assert n_common == 4
    assert abs(churn) < 1e-12


def test_segment_churn_detects_reassignment():
    ids = list(range(8))
    churn, _ = segment_churn(ids, np.array([0, 0, 0, 0, 1, 1, 1, 1]),
                             ids, np.array([0, 1, 0, 1, 0, 1, 0, 1]))
    assert churn > 0.9


def test_segment_churn_nan_without_overlap():
    churn, n_common = segment_churn(["a"], np.array([0]), ["b"], np.array([0]))
    assert n_common == 0 and np.isnan(churn)


def test_forecast_mse():
    assert forecast_mse(np.array([[1.0, 2.0]]), np.array([[1.0, 4.0]])) == 2.0
