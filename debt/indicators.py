"""
Repaired maintenance indicators.

Each function measures one quantity directly from what an architecture
actually did in a window. Nothing is assigned by construction, and every
architecture is scored by the same function.


"""
from typing import Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from sklearn.metrics import adjusted_rand_score


def centroid_drift(current: np.ndarray, ideal: np.ndarray) -> float:
    """
    Distance between the centroids in use and a fresh fit on the window.

    Centroids are paired one-to-one (Hungarian assignment) before the
    distance is taken, so an arbitrary ordering of clusters costs nothing.
    The mean matched distance is divided by the mean spacing between the
    ideal centroids: 0 means identical, 1 means off by a typical
    inter-cluster distance.
    """
    cost = cdist(current, ideal)
    rows, cols = linear_sum_assignment(cost)
    matched = cost[rows, cols].mean()
    spacing = pdist(ideal).mean() if len(ideal) > 1 else 1.0
    return float(matched / spacing) if spacing > 1e-12 else 0.0


def scaler_staleness(
    scaler_mean: np.ndarray, scaler_std: np.ndarray, raw_window: np.ndarray
) -> float:
    """
    Relative distance between the scaler parameters an architecture applied
    to this window and the parameters the window itself would give.
    """
    cur = np.concatenate([raw_window.mean(axis=0), raw_window.std(axis=0)])
    ref = np.concatenate([scaler_mean, scaler_std])
    norm = np.linalg.norm(cur)
    return float(np.linalg.norm(ref - cur) / norm) if norm > 1e-12 else 0.0


def segment_churn(
    prev_ids: Sequence, prev_labels: np.ndarray,
    cur_ids: Sequence, cur_labels: np.ndarray,
) -> Tuple[float, int]:
    """
    1 - ARI between consecutive segmentations, computed only on customers
    present in both windows and matched by customer ID.

    Returns (churn, number of common customers). Churn is NaN when fewer
    than two customers are shared.
    """
    prev = dict(zip(prev_ids, prev_labels))
    cur = dict(zip(cur_ids, cur_labels))
    common = [c for c in prev if c in cur]
    if len(common) < 2:
        return float("nan"), len(common)
    a = [prev[c] for c in common]
    b = [cur[c] for c in common]
    return float(1.0 - adjusted_rand_score(a, b)), len(common)


def forecast_mse(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Mean squared error of a row-aligned forecast."""
    return float(np.mean((np.asarray(predicted) - np.asarray(actual)) ** 2))
