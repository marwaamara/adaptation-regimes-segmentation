"""
Synthetic validation of the tracking analysis.

k Gaussian clusters in R^d whose means move by a fixed vector delta per
window (gradual drift) or jump once by Delta (abrupt drift). Every tracker
sees the same windows; the error is the squared distance between each
tracker's centroid and the true cluster mean, averaged over clusters.

The measured mean squared error is compared with the closed forms:

    retrain (lam = 1)     v
    cumulative            ||delta||^2 (t-1)^2 / 4 + v / t
    forgetting lam        ||delta||^2 (1-lam)^2 / lam^2 + v lam / (2 - lam)   (steady state)

with v = d sigma^2 / n.

Usage (from sepa/):  python evaluation/theory_validation.py
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import OUTPUT_DIR
from pipeline.trackers import CentroidTracker, optimal_lambda

D, K, SIGMA, N_PER_CLUSTER, T, SEEDS = 3, 4, 1.0, 250, 24, 30
V = D * SIGMA ** 2 / N_PER_CLUSTER
BASE = 8.0 * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
DIRECTION = np.array([1.0, 0.0, 0.0])
LAMBDAS = [0.3, 0.5, 0.7, 0.9, 1.0]


class HoltTracker:
    """Double exponential smoothing of the window means (level + trend).
    Included to show what lies outside the first-order family of window-level trackers."""

    def __init__(self, k, alpha=0.5, beta=0.3, random_state=0):
        self.inner = CentroidTracker(k, "forgetting", lam=1.0, random_state=random_state)
        self.alpha, self.beta = alpha, beta
        self.centroids = None
        self.trend = None

    def update(self, X):
        if self.centroids is None:
            self.inner.update(X)
            self.centroids = self.inner.centroids.copy()
            self.trend = np.zeros_like(self.centroids)
            return
        self.inner.centroids = self.centroids + self.trend      # assign around the forecast
        self.inner.update(X)                                     # lam = 1: centroids become window means
        means = self.inner.centroids
        level = self.alpha * means + (1 - self.alpha) * (self.centroids + self.trend)
        self.trend = self.beta * (level - self.centroids) + (1 - self.beta) * self.trend
        self.centroids = level

    def forecast(self):
        return self.centroids + self.trend


def trackers(seed):
    out = {"static": CentroidTracker(K, "static", random_state=seed),
           "cumulative": CentroidTracker(K, "cumulative", random_state=seed),
           "adaptive": CentroidTracker(K, "adaptive", random_state=seed)}
    for lam in LAMBDAS:
        out[f"forgetting_{lam}"] = CentroidTracker(K, "forgetting", lam=lam, random_state=seed)
    out["holt"] = HoltTracker(K, random_state=seed)
    return out


def true_means(t, delta, jump, jump_at):
    shift = delta * t + (jump if (jump_at is not None and t >= jump_at) else 0.0)
    return BASE + shift * DIRECTION


PRED = {}


def run(delta=0.0, jump=0.0, jump_at=None):
    """Returns {tracker: array (SEEDS, T) of squared error}, and adaptive lambdas."""
    err = {}
    PRED.clear()
    lam_trace = np.zeros((SEEDS, T))
    for seed in range(SEEDS):
        rng = np.random.RandomState(seed)
        tr = trackers(seed)
        for t in range(T):
            mu = true_means(t, delta, jump, jump_at)
            X = np.vstack([rng.normal(m, SIGMA, size=(N_PER_CLUSTER, D)) for m in mu])
            for name, tracker in tr.items():
                tracker.update(X)
                cost = cdist(tracker.centroids, mu) ** 2
                r, c = linear_sum_assignment(cost)
                err.setdefault(name, np.zeros((SEEDS, T)))[seed, t] = cost[r, c].mean()
                nxt = true_means(t + 1, delta, jump, jump_at)
                held = tracker.forecast() if hasattr(tracker, "forecast") else tracker.centroids
                cost2 = cdist(held, nxt) ** 2
                r2, c2 = linear_sum_assignment(cost2)
                PRED.setdefault(name, np.zeros((SEEDS, T)))[seed, t] = cost2[r2, c2].mean()
            lam_trace[seed, t] = tr["adaptive"].last_lambda
    return err, lam_trace


def theory_pred(name, delta, t):
    """Closed-form one-step predictive MSE (centroid after window t against the mean of window t+1)."""
    if name == "cumulative":
        return delta ** 2 * (t + 2) ** 2 / 4 + V / (t + 1)
    if name.startswith("forgetting_"):
        lam = float(name.split("_")[1])
        return delta ** 2 / lam ** 2 + V * lam / (2 - lam)
    return float("nan")


def theory(name, delta, t):
    """Closed-form MSE at window index t (0-based; t+1 windows seen)."""
    if name == "cumulative":
        return delta ** 2 * t ** 2 / 4 + V / (t + 1)
    if name.startswith("forgetting_"):
        lam = float(name.split("_")[1])
        return delta ** 2 * (1 - lam) ** 2 / lam ** 2 + V * lam / (2 - lam)
    if name == "static":
        return delta ** 2 * t ** 2 + V
    return float("nan")


def main():
    results = {"config": {"d": D, "k": K, "sigma": SIGMA, "n_per_cluster": N_PER_CLUSTER,
                          "windows": T, "seeds": SEEDS, "v": V}, "gradual": {}, "abrupt": {}}
    print(f"v = {V:.4f}")
    for delta in [0.0, 0.05, 0.1, 0.2, 0.4]:
        err, lam_trace = run(delta=delta)
        r = delta ** 2 / V
        row = {"r": r, "lambda_star": optimal_lambda(r),
               "adaptive_lambda_mean": float(np.nanmean(lam_trace[:, T // 2:])), "trackers": {}}
        print(f"\ndelta={delta}  r={r:.2f}  lambda*={row['lambda_star']:.2f}  "
              f"adaptive lambda={row['adaptive_lambda_mean']:.2f}")
        for name, e in err.items():
            last = e[:, T // 2:].mean()           # steady-state half
            final = e[:, -1].mean()
            th_last = np.mean([theory(name, delta, t) for t in range(T // 2, T)])
            row["trackers"][name] = {
                "mse_steady": float(last), "mse_steady_sd": float(e[:, T // 2:].mean(axis=1).std()),
                "mse_final": float(final), "theory_steady": float(th_last),
                "theory_final": float(theory(name, delta, T - 1)),
                "per_window": e.mean(axis=0).tolist(),
                "pred_steady": float(PRED[name][:, T // 2:].mean()),
                "pred_theory": float(np.mean([theory_pred(name, delta, t) for t in range(T // 2, T)])),
            }
            print(f"  {name:<16} measured {last:.4f}  theory {th_last:.4f}   predictive {row['trackers'][name]['pred_steady']:.4f}  theory {row['trackers'][name]['pred_theory']:.4f}")
        results["gradual"][str(delta)] = row

    jump, jump_at = 2.0, 12
    err, lam_trace = run(jump=jump, jump_at=jump_at)
    results["abrupt"] = {"jump": jump, "jump_at": jump_at,
                         "adaptive_lambda": lam_trace.mean(axis=0).tolist(),
                         "trackers": {n: e.mean(axis=0).tolist() for n, e in err.items()}}
    print("\nabrupt jump: squared error 1, 3, 6 and 11 windows after the jump")
    for name, e in err.items():
        m = e.mean(axis=0)
        print(f"  {name:<16} " + "  ".join(f"{m[jump_at + s]:.4f}" for s in (0, 2, 5, 11)))

    out_dir = os.path.join(OUTPUT_DIR, "tables_repaired")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "theory_validation.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
