"""
Out-of-sample test of the tracker family on the real streams.

In-sample scores (Silhouette of window t under centroids fitted to window t,
distance to a refit of window t) reward a regime for fitting the sampling
noise of the window. For every regime we therefore take the centroids
available after window t and measure the mean squared distance of the points
of window t+1 to their nearest centroid (next-window quantisation error).
All regimes are scored on the same standardised window X_{t+1}.

Besides the tracker family the script runs the controls that separate the
effects of warm start, convergence and restarts:

    retrain          k-means++, ten restarts, to convergence   (cold, full)
    cold_single      k-means++, one restart, to convergence
    warm_converged   k-means started from the previous centroids, to convergence
    forgetting_1.0   one assignment-and-update step from the previous centroids

and a two-by-two ablation of the library mini-batch defaults
(initialisation x random reassignment).

Per-window errors are stored so that paired differences can be tested.

Usage (from sepa/):  python evaluation/oos_quantisation.py
"""
import json
import os
import sys

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import K_VALUES, MINIBATCH_SIZE
from pipeline.stage1_ingestion import normalize_rfm
from pipeline.trackers import CentroidTracker
from evaluation.temporal_simulator import TemporalSimulator
from evaluation.repaired_runner import REPAIRED_DIR, set_seed
from evaluation.computing_runner import load_dataset

LAMBDAS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
SEEDS = 10


def quantisation_error(X: np.ndarray, centroids: np.ndarray) -> float:
    d = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return float(d.min(axis=1).mean())


def run(sim: TemporalSimulator, k: int, seed: int):
    trackers = {"cumulative": CentroidTracker(k, "cumulative", random_state=seed),
                "adaptive": CentroidTracker(k, "adaptive", random_state=seed)}
    for lam in LAMBDAS:
        trackers[f"forgetting_{lam}"] = CentroidTracker(k, "forgetting", lam=lam, random_state=seed)

    mb = None           # the four mini-batch variants, created on the first window
    warm = None         # centroids of the warm-started converged k-means
    errors = {}
    r_hat = []
    prev = None
    for t in range(sim.num_months):
        rfm_t, _ = sim.get_monthly_data(t)
        X_t, _ = normalize_rfm(rfm_t)
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X_t)
        if prev is not None:
            for name, cents in prev.items():
                errors.setdefault(name, []).append(quantisation_error(X_t, cents))
            errors.setdefault("in_sample_floor", []).append(float(km.inertia_ / len(X_t)))

        for tr in trackers.values():
            tr.update(X_t)
        ad = trackers["adaptive"]
        if t > 0 and ad._drift_sq is not None and ad.last_noise > 0:
            r_hat.append(ad._drift_sq / ad.last_noise)

        if mb is None:
            mk = lambda init, n_init, reassign: MiniBatchKMeans(
                n_clusters=k, batch_size=MINIBATCH_SIZE, random_state=seed,
                init=init, n_init=n_init, reassignment_ratio=reassign)
            mb = {"minibatch": mk("k-means++", "auto", 0.01),            # library defaults
                  "minibatch_init_only": mk(km.cluster_centers_, 1, 0.01),   # good initialisation only
                  "minibatch_noreassign_only": mk("k-means++", "auto", 0.0),  # reassignment off only
                  "minibatch_fixed": mk(km.cluster_centers_, 1, 0.0)}        # both
        for m in mb.values():
            m.partial_fit(X_t)

        warm = (km.cluster_centers_.copy() if warm is None else
                KMeans(n_clusters=k, init=warm, n_init=1).fit(X_t).cluster_centers_)
        cold = KMeans(n_clusters=k, random_state=seed, n_init=1).fit(X_t).cluster_centers_

        prev = {n: tr.centroids.copy() for n, tr in trackers.items()}
        prev["retrain"] = km.cluster_centers_.copy()
        prev["cold_single"] = cold
        prev["warm_converged"] = warm.copy()
        for n, m in mb.items():
            prev[n] = m.cluster_centers_.copy()
    lam_mean = float(np.mean([x for x in trackers["adaptive"].lambda_history]))
    return errors, lam_mean, float(np.median(r_hat)) if r_hat else float("nan")


def paired(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0):
    """Mean relative difference (a-b)/b over windows with a bootstrap 95% interval."""
    d = (a - b) / b
    rng = np.random.RandomState(seed)
    boots = d[rng.randint(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return {"mean": float(d.mean()), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "wins": int((d < 0).sum()), "n": int(len(d))}


def main():
    out = {"seeds": SEEDS, "lambdas": LAMBDAS, "datasets": {}}
    for name in ("or_a", "or_b", "olist"):
        tx = load_dataset(name)
        sim = TemporalSimulator(tx, tx["YearMonth"].nunique())
        out["datasets"][name] = {}
        for k in K_VALUES:
            runs, lams, rs = [], [], []
            for seed in range(SEEDS):
                set_seed(seed)
                e, lam, r = run(sim, k, seed)
                runs.append(e)
                lams.append(lam)
                rs.append(r)
            res = {}
            for n in runs[0]:
                per_run = [float(np.mean(r[n])) for r in runs]
                res[n] = {"mean": float(np.mean(per_run)), "std": float(np.std(per_run))}
            # per-window error averaged over seeds, for paired tests across windows
            win = {n: np.mean([r[n] for r in runs], axis=0) for n in runs[0]}
            res["paired_vs_retrain"] = {n: paired(win[n], win["retrain"])
                                        for n in ("forgetting_1.0", "warm_converged", "cold_single",
                                                  "adaptive", "cumulative", "forgetting_0.7")}
            res["adaptive_lambda"] = {"mean": float(np.mean(lams)), "std": float(np.std(lams))}
            res["r_hat_median"] = float(np.nanmedian(rs))
            out["datasets"][name][str(k)] = res
            show = ["retrain", "cold_single", "warm_converged", "forgetting_1.0", "cumulative", "minibatch",
                    "minibatch_init_only", "minibatch_noreassign_only", "minibatch_fixed"]
            print(name, "k =", k, {n: round(res[n]["mean"], 3) for n in show},
                  "r_hat", round(res["r_hat_median"], 2),
                  "paired(f1.0)", {a: round(b, 3) if isinstance(b, float) else b
                                   for a, b in res["paired_vs_retrain"]["forgetting_1.0"].items()}, flush=True)
    with open(os.path.join(REPAIRED_DIR, "oos_quantisation.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
