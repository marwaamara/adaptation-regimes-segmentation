"""
Experiments on the real streams.

For one dataset (twelve or more full monthly windows) this runs, over several
seeds and cluster counts:

* the tracker family  (static, cumulative, MiniBatchKMeans partial_fit,
  forgetting-factor lambda, adaptive lambda, full retraining);
* the deep pipeline   (CNN encoder + LSTM forecaster + PCA + Ward) and its
  ablations, via ``repaired_runner.run_sepa``;
* the forecast-admissibility analysis (lag-1 correlation, population-mean,
  persistence, shrinkage and LSTM forecasts on the same customers).

Datasets
    or_a   Online Retail II, Dec 2009 - Nov 2010
    or_b   Online Retail II, Dec 2010 - Nov 2011
    olist  Olist Brazilian e-commerce, Jan 2017 - Aug 2018

Usage (from sepa/):  python evaluation/computing_runner.py --dataset or_a --seeds 10
"""
import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import K_VALUES, MINIBATCH_SIZE, DATA_DIR, DATASET_FILENAME, LSTM_SEQ_LENGTH
from pipeline.stage1_ingestion import normalize_rfm
from pipeline.stage2_clustering import IncrementalClusterer
from pipeline.trackers import CentroidTracker
from debt.indicators import centroid_drift, scaler_staleness, segment_churn, forecast_mse
from evaluation.temporal_simulator import TemporalSimulator
from evaluation.metrics import compute_silhouette
from evaluation.repaired_runner import (
    REPAIRED_DIR, set_seed, ideal_centroids, raw_sequences, normalise_on_history,
    run_sepa, summarise, per_month,
)

OLIST_DIR = os.environ.get("OLIST_DIR", os.path.join(DATA_DIR, "olist"))
LAMBDAS = [0.3, 0.5, 0.7, 1.0]
SIL_SAMPLE = 0   # 0 = all points; set by --sil-sample for large windows


def silhouette(X, labels, idx):
    return compute_silhouette(X, labels) if idx is None else compute_silhouette(X[idx], labels[idx])


# ── Data ─────────────────────────────────────────────────────────────


def _clean_retail(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["Customer ID"])
    df = df[~df["Invoice"].astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)].copy()
    df["Revenue"] = df["Quantity"] * df["Price"]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def load_dataset(name: str) -> pd.DataFrame:
    """Transactions with columns Customer ID, Invoice, InvoiceDate, Revenue, YearMonth."""
    cache = os.path.join(DATA_DIR, f"cache_{name}.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)

    if name in ("or_a", "or_b"):
        # The two sheets overlap on 1-9 Dec 2010; each period uses one sheet only.
        sheet, start, end = (("Year 2009-2010", "2009-12-01", "2010-12-01") if name == "or_a"
                             else ("Year 2010-2011", "2010-12-01", "2011-12-01"))
        df = _clean_retail(pd.read_excel(os.path.join(DATA_DIR, DATASET_FILENAME),
                                         sheet_name=sheet, engine="openpyxl"))
    elif name == "olist":
        start, end = "2017-01-01", "2018-09-01"
        orders = pd.read_csv(os.path.join(OLIST_DIR, "olist_orders_dataset.csv"))
        orders = orders[~orders["order_status"].isin(["canceled", "unavailable"])]
        customers = pd.read_csv(os.path.join(OLIST_DIR, "olist_customers_dataset.csv"))
        pay = (pd.read_csv(os.path.join(OLIST_DIR, "olist_order_payments_dataset.csv"))
               .groupby("order_id", as_index=False)["payment_value"].sum())
        df = orders.merge(customers, on="customer_id").merge(pay, on="order_id")
        df = pd.DataFrame({
            "Customer ID": df["customer_unique_id"],
            "Invoice": df["order_id"],
            "InvoiceDate": pd.to_datetime(df["order_purchase_timestamp"]),
            "Revenue": df["payment_value"],
        })
        df = df[df["Revenue"] > 0]
    else:
        raise ValueError(name)

    df = df[(df["InvoiceDate"] >= start) & (df["InvoiceDate"] < end)].copy()
    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M")
    df = df[["Customer ID", "Invoice", "InvoiceDate", "Revenue", "YearMonth"]]
    df.to_pickle(cache)
    return df


# ── Trackers ─────────────────────────────────────────────────────────


def run_trackers(sim: TemporalSimulator, k: int, seed: int) -> Dict[str, List[Dict]]:
    """Every tracker sees each window standardised by that window's own scaler,
    except `static`, which keeps the scaler and centroids of the first window."""
    rfm_0, _ = sim.get_monthly_data(0)
    X_0, scaler_0 = normalize_rfm(rfm_0)

    trackers = {"cumulative": CentroidTracker(k, "cumulative", random_state=seed),
                "adaptive": CentroidTracker(k, "adaptive", random_state=seed)}
    for lam in LAMBDAS:
        trackers[f"forgetting_{lam}"] = CentroidTracker(k, "forgetting", lam=lam, random_state=seed)
    static_km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X_0)
    minibatch = IncrementalClusterer(n_clusters=k, batch_size=MINIBATCH_SIZE, random_state=seed)

    names = list(trackers) + ["static", "retrain", "minibatch"]
    rows = {n: [] for n in names}
    prev = {}

    for t in range(sim.num_months):
        rfm_t, raw_t = sim.get_monthly_data(t)
        ids = rfm_t["CustomerID"].values
        X_t, scaler_t = normalize_rfm(rfm_t)
        ideal = ideal_centroids(X_t, k, seed) if t > 0 else None
        # Same evaluation subsample for every regime in this window.
        sil_idx = (np.random.RandomState(1000 * seed + t).choice(len(X_t), SIL_SAMPLE, replace=False)
                   if SIL_SAMPLE and len(X_t) > SIL_SAMPLE else None)

        out = {}  # name -> (labels, centroids, own-space X, scaler)
        for name, tr in trackers.items():
            labels = tr.update(X_t)
            out[name] = (labels, tr.centroids, X_t, scaler_t)
        X_static, _ = normalize_rfm(rfm_t, scaler=scaler_0)
        out["static"] = (static_km.predict(X_static), static_km.cluster_centers_, X_static, scaler_0)
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X_t)
        out["retrain"] = (km.labels_, km.cluster_centers_, X_t, scaler_t)
        out["minibatch"] = (minibatch.partial_fit(X_t), minibatch.centroids, X_t, scaler_t)

        for name, (labels, cents, X_own, scaler) in out.items():
            if t > 0:
                own_ideal = ideal if name != "static" else ideal_centroids(X_own, k, seed)
                churn, n_common = segment_churn(prev[name][0], prev[name][1], ids, labels)
                row = {
                    "month": t,
                    "silhouette_common": silhouette(X_t, labels, sil_idx),
                    "centroid_drift": centroid_drift(cents, own_ideal),
                    "scaler_staleness": scaler_staleness(scaler.mean_, scaler.scale_, raw_t),
                    "segment_churn": churn,
                    "n_common": n_common,
                }
                if name == "adaptive":
                    row["lambda"] = trackers["adaptive"].last_lambda
                rows[name].append(row)
            prev[name] = (ids, labels)
    return rows


# ── Forecast admissibility ───────────────────────────────────────────


def forecast_analysis(sim: TemporalSimulator, seq: int = LSTM_SEQ_LENGTH) -> List[Dict]:
    """Leakage-safe comparison of trivial forecasters, with the lag-1 correlation
    that the analysis says governs them. Deterministic (no seed)."""
    rows = []
    for t in range(seq, sim.num_months):
        arr, ids = raw_sequences(sim, t, seq)
        if len(ids) < 30:
            continue
        norm = normalise_on_history(arr)
        inputs, target = norm[:, :-1, :], norm[:, -1, :]
        last, before = inputs[:, -1, :], inputs[:, -2, :]
        # rho estimated on history only; rho_realised is reported for reference.
        rho_hist = np.array([np.corrcoef(before[:, j], last[:, j])[0, 1] for j in range(3)])
        rho_real = np.array([np.corrcoef(last[:, j], target[:, j])[0, 1] for j in range(3)])
        rho_hist = np.nan_to_num(rho_hist)
        rows.append({
            "month": t,
            "n_customers": len(ids),
            "rho_history": float(np.mean(rho_hist)),
            "rho_realised": float(np.nanmean(rho_real)),
            "mse_population_mean": forecast_mse(np.zeros_like(target), target),
            "mse_persistence": forecast_mse(last, target),
            "mse_own_history_mean": forecast_mse(inputs.mean(axis=1), target),
            "mse_shrinkage": forecast_mse(last * rho_hist[None, :], target),
        })
    return rows


def window_table(sim: TemporalSimulator) -> List[Dict]:
    out = []
    for t in range(sim.num_months):
        rfm_t, _ = sim.get_monthly_data(t)
        out.append({"month": t, "period": str(sim.months[t]), "n_customers": int(len(rfm_t))})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["or_a", "or_b", "olist"])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--k", type=int, nargs="*", default=K_VALUES)
    parser.add_argument("--no-deep", action="store_true")
    parser.add_argument("--sil-sample", type=int, default=0)
    args = parser.parse_args()
    global SIL_SAMPLE
    SIL_SAMPLE = args.sil_sample

    tx = load_dataset(args.dataset)
    sim = TemporalSimulator(tx, tx["YearMonth"].nunique())
    results = {"dataset": args.dataset, "seeds": args.seeds, "windows": window_table(sim),
               "forecast_analysis": forecast_analysis(sim), "by_k": {}}
    for w in results["windows"]:
        print(w)

    for k in args.k:
        tracker_runs: Dict[str, List] = {}
        deep_runs, lstm_runs = [], []
        for seed in range(args.seeds):
            t0 = time.perf_counter()
            set_seed(seed)
            for name, rows in run_trackers(sim, k, seed).items():
                tracker_runs.setdefault(name, []).append(rows)
            if not args.no_deep:
                deep_rows, lstm_rows = run_sepa(sim, k, seed)
                deep_runs.append(deep_rows)
                lstm_runs.append(lstm_rows)
            print(f"{args.dataset} k={k} seed={seed} {time.perf_counter() - t0:.0f}s", flush=True)

        res = {"trackers": {n: {"summary": summarise(r), "per_month": per_month(r)}
                            for n, r in tracker_runs.items()}}
        if deep_runs:
            res["deep"] = {"summary": summarise(deep_runs), "per_month": per_month(deep_runs)}
        if lstm_runs and lstm_runs[0]:
            res["lstm"] = {"summary": summarise(lstm_runs), "per_month": per_month(lstm_runs)}
        results["by_k"][str(k)] = res

    os.makedirs(REPAIRED_DIR, exist_ok=True)
    path = os.path.join(REPAIRED_DIR, f"computing_{args.dataset}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
