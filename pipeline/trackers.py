"""
Window-level centroid trackers.

One family covers the adaptation regimes:

    c_t = (1 - lam_t) * c_{t-1} + lam_t * xbar_t

where xbar_t is the mean of the points assigned to the cluster in window t.

* static         lam_t = 0            (never updated after the first window)
* cumulative     lam_t = n_t / N_t    (count-based rate; running mean of all data)
* forgetting     lam_t = lam          (constant forgetting factor; lam = 1 is a
                                       single warm-started assignment-and-update step)
* adaptive       lam_t chosen each window from the estimated drift-to-noise
                 ratio r_t = ||delta||^2 / v.
                   target="current": root of r (1 - lam)(2 - lam)^2 = lam^3
                   target="next":    root of r (2 - lam)^2 = lam^3, lam = 1 if r >= 1
                 noise="trace":  v = tr(S) / n         (sample covariance)
                 noise="robust": v = sum_f (1.4826 MAD_f)^2 / n
"""
from typing import Optional

import numpy as np
from sklearn.cluster import KMeans

LAMBDA_MIN = 0.05


def _bisect(f) -> float:
    lo, hi = 1e-6, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def optimal_lambda(r: float, target: str = "current") -> float:
    """Rate minimising the steady-state error for the current or the next window."""
    if r <= 0:
        return LAMBDA_MIN
    if target == "next":
        if r >= 1:
            return 1.0
        lam = _bisect(lambda x: r * (2 - x) ** 2 - x ** 3)
    else:
        lam = _bisect(lambda x: r * (1 - x) * (2 - x) ** 2 - x ** 3)
    return float(np.clip(lam, LAMBDA_MIN, 1.0))


class CentroidTracker:
    def __init__(self, n_clusters: int, mode: str = "forgetting", lam: float = 0.5,
                 random_state: int = 0, ewma: float = 0.5,
                 noise: str = "trace", target: str = "current", truncate: str = "before"):
        assert mode in ("static", "cumulative", "forgetting", "adaptive")
        assert noise in ("trace", "robust") and target in ("current", "next")
        self.k, self.mode, self.lam, self.seed, self.ewma = n_clusters, mode, lam, random_state, ewma
        self.noise, self.target, self.truncate = noise, target, truncate
        assert truncate in ("before", "after")
        self.centroids: Optional[np.ndarray] = None
        self.counts = np.zeros(n_clusters)
        self._prev_means: Optional[np.ndarray] = None
        self._drift_sq: Optional[float] = None
        self.last_lambda = float("nan")
        self.last_noise = 0.0
        self.lambda_history = []
        self.r_history = []

    def _assign(self, X: np.ndarray) -> np.ndarray:
        d = ((X[:, None, :] - self.centroids[None, :, :]) ** 2).sum(axis=2)
        return d.argmin(axis=1)

    def _noise(self, pts: np.ndarray) -> float:
        if self.noise == "robust":
            mad = np.median(np.abs(pts - np.median(pts, axis=0)), axis=0)
            return float(((1.4826 * mad) ** 2).sum() / len(pts))
        return float(pts.var(axis=0).sum() / len(pts))

    def update(self, X: np.ndarray) -> np.ndarray:
        """Process one window; returns the labels under the updated centroids."""
        if self.centroids is None:
            km = KMeans(n_clusters=self.k, random_state=self.seed, n_init=10).fit(X)
            self.centroids = km.cluster_centers_.copy()
            self.counts = np.bincount(km.labels_, minlength=self.k).astype(float)
            self._prev_means = self.centroids.copy()
            return km.labels_
        if self.mode == "static":
            return self._assign(X)

        labels = self._assign(X)
        n = np.bincount(labels, minlength=self.k).astype(float)
        means = self.centroids.copy()
        noise = np.zeros(self.k)
        for j in range(self.k):
            if n[j] > 0:
                pts = X[labels == j]
                means[j] = pts.mean(axis=0)
                noise[j] = self._noise(pts)

        if self.mode == "cumulative":
            lam = n / np.maximum(self.counts + n, 1.0)
        elif self.mode == "forgetting":
            lam = np.full(self.k, self.lam)
        else:  # adaptive
            seen = n > 0
            v = float(noise[seen].mean()) if seen.any() else 0.0
            self.last_noise = v
            step_sq = float(((means - self._prev_means) ** 2).sum(axis=1)[seen].mean()) if seen.any() else 0.0
            # E||xbar_t - xbar_{t-1}||^2 = ||delta||^2 + 2v. Truncating each window's estimate at zero
            # before smoothing biases it upwards by an amount proportional to v; truncating the
            # smoothed value instead keeps the average unbiased.
            raw = step_sq - 2.0 * v
            drift_sq = max(0.0, raw) if self.truncate == "before" else raw
            self._drift_sq = drift_sq if self._drift_sq is None else (
                (1 - self.ewma) * self._drift_sq + self.ewma * drift_sq)
            r = max(0.0, self._drift_sq) / v if v > 0 else np.inf
            self.r_history.append(float(r))
            lam = np.full(self.k, optimal_lambda(r, self.target))
        lam = np.where(n > 0, lam, 0.0)
        self.last_lambda = float(lam[n > 0].mean()) if (n > 0).any() else 0.0
        self.lambda_history.append(self.last_lambda)

        self.centroids = (1 - lam)[:, None] * self.centroids + lam[:, None] * means
        self.counts += n
        self._prev_means = means
        return self._assign(X)
