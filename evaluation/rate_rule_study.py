"""
Direct test of the rate rule on real streams.

The analysis says the best rate depends on r = ||delta||^2 / v with
v = tr(Sigma) / n. Two manipulations change r in a known direction while the
population stays the same:

* subsampling  - the tracker sees only a fraction f of each window's customers,
                 so v grows by 1/f and r falls by f; the best rate should fall;
* window length - weekly instead of monthly windows hold fewer customers and
                 less drift per window.

Every regime is trained on the (sub)sample and scored on the FULL next window,
so the evaluation noise does not change with f.

Feature designs: "raw" RFM and "log" (log1p of each feature), both standardised
per window.

Usage (from sepa/):  python evaluation/rate_rule_study.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.trackers import CentroidTracker
from evaluation.temporal_simulator import TemporalSimulator
from evaluation.repaired_runner import REPAIRED_DIR
from evaluation.computing_runner import load_dataset
from evaluation.oos_quantisation import quantisation_error, paired

LAMBDAS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
FRACTIONS = [0.05, 0.1, 0.25, 0.5, 1.0]
K_VALUES = [3, 4]
SEEDS = 10
COLS = ["Recency", "Frequency", "Monetary"]
TUNERS = {"tuned_trace_current": ("trace", "current"), "tuned_robust_current": ("robust", "current"),
          "tuned_trace_next": ("trace", "next"), "tuned_robust_next": ("robust", "next")}


def windows(name: str, freq: str, features: str):
    """List of feature matrices, one per window, in time order."""
    tx = load_dataset(name).copy()
    if freq == "W":
        tx["YearMonth"] = tx["InvoiceDate"].dt.to_period("W")
    sim = TemporalSimulator(tx, tx["YearMonth"].nunique())
    out = []
    for t in range(sim.num_months):
        raw = sim.get_monthly_rfm(t)[COLS].values.astype(np.float64)
        out.append(np.log1p(raw) if features == "log" else raw)
    return out


def run(wins, k: int, seed: int, frac: float):
    rng = np.random.RandomState(1000 * seed + 7)
    regimes = {f"forgetting_{l}": CentroidTracker(k, "forgetting", lam=l, random_state=seed) for l in LAMBDAS}
    regimes["cumulative"] = CentroidTracker(k, "cumulative", random_state=seed)
    for name, (noise, target) in TUNERS.items():
        regimes[name] = CentroidTracker(k, "adaptive", random_state=seed, noise=noise, target=target)
    errors, prev = {}, None
    for X_raw in wins:
        X_full = StandardScaler().fit_transform(X_raw)
        if prev is not None:
            for name, cents in prev.items():
                errors.setdefault(name, []).append(quantisation_error(X_full, cents))
        n = len(X_raw)
        m = max(5 * k, int(round(frac * n)))
        idx = rng.choice(n, size=min(m, n), replace=False) if frac < 1.0 else np.arange(n)
        X_sub = StandardScaler().fit_transform(X_raw[idx])
        for tr in regimes.values():
            tr.update(X_sub)
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X_sub)
        prev = {name: tr.centroids.copy() for name, tr in regimes.items()}
        prev["retrain"] = km.cluster_centers_.copy()
    lam = {name: float(np.mean(regimes[name].lambda_history)) for name in TUNERS}
    rhat = {name: float(np.median(regimes[name].r_history)) for name in TUNERS}
    return errors, lam, rhat


def study(name, freq, features, fractions):
    wins = windows(name, freq, features)
    sizes = [len(w) for w in wins]
    res = {"windows": len(wins), "median_customers": float(np.median(sizes)), "by_k": {}}
    for k in K_VALUES:
        res["by_k"][str(k)] = {}
        for frac in fractions:
            runs = [run(wins, k, seed, frac) for seed in range(SEEDS)]
            names = list(runs[0][0])
            win = {n: np.mean([r[0][n] for r in runs], axis=0) for n in names}   # per window, mean over seeds
            mean = {n: float(win[n].mean()) for n in names}
            const = {l: mean[f"forgetting_{l}"] for l in LAMBDAS}
            best = min(const, key=const.get)
            cell = {"mean": mean, "lambda_best": best,
                    "lambda": {n: float(np.mean([r[1][n] for r in runs])) for n in TUNERS},
                    "r_hat": {n: float(np.median([r[2][n] for r in runs])) for n in TUNERS},
                    "vs_best_constant": {n: paired(win[n], win[f"forgetting_{best}"]) for n in TUNERS},
                    "vs_retrain": {n: paired(win[n], win["retrain"])
                                   for n in list(TUNERS) + ["forgetting_1.0", f"forgetting_{best}"]}}
            res["by_k"][str(k)][str(frac)] = cell
            print(name, freq, features, "k", k, "f", frac, "best", best,
                  {n.replace("tuned_", ""): (round(cell["lambda"][n], 2), round(cell["r_hat"][n], 2)) for n in TUNERS},
                  "gap%", {n.replace("tuned_", ""): round(100 * cell["vs_best_constant"][n]["mean"], 1) for n in TUNERS},
                  "best_vs_retrain%", round(100 * cell["vs_retrain"][f"forgetting_{best}"]["mean"], 1), flush=True)
    return res


def main():
    out = {"lambdas": LAMBDAS, "fractions": FRACTIONS, "seeds": SEEDS, "studies": {}}
    for name in ("or_a", "or_b", "olist"):
        for features in ("raw", "log"):
            out["studies"][f"{name}|M|{features}"] = study(name, "M", features, FRACTIONS)
    for name in ("or_a", "or_b"):
        out["studies"][f"{name}|W|log"] = study(name, "W", "log", [1.0])
    with open(os.path.join(REPAIRED_DIR, "rate_rule_study.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
