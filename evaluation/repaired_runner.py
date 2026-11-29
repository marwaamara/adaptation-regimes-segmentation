"""
Repaired longitudinal experiment (multi-seed).

Runs the static baseline, the monthly batch-retrained baseline and SEPA on
the same monthly windows and scores all three with the indicators in
``debt/indicators.py``. Differences from ``experiment_runner.py``:

* segment churn is computed on customers matched by ID;
* centroid drift is measured for every architecture against an independent
  fresh fit, with centroids matched before the distance is taken;
* scaler staleness uses the scaler each architecture actually applied;
* the forecaster is scored out of sample: the forecast for window t is made
  before the model has seen window t, rows are aligned by customer, and it
  is compared against persistence and history-mean forecasts on the same
  customers;
* Silhouette is also reported in one common feature space (the window's
  standardised RFM), so the three architectures are comparable;
* every number is reported as mean and standard deviation over seeds.

Usage (from the sepa/ directory):
    python evaluation/repaired_runner.py --seeds 10
"""
import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    K_VALUES, MINIBATCH_SIZE, DATA_DIR, OUTPUT_DIR,
    CNN_OUT_CHANNELS, CNN_KERNEL_SIZE, CNN_LEARNING_RATE, CNN_EPOCHS,
    LSTM_HIDDEN_SIZE, LSTM_NUM_LAYERS, LSTM_LEARNING_RATE, LSTM_EPOCHS,
    LSTM_SEQ_LENGTH, PCA_N_COMPONENTS,
)
from pipeline.stage1_ingestion import normalize_rfm
from pipeline.stage2_clustering import IncrementalClusterer
from pipeline.stage3_deep_learning import DeepLearningCore
from pipeline.stage4_fusion import fuse_features
from pipeline.stage5_segmentation import adaptive_segment
from debt.indicators import (
    centroid_drift, scaler_staleness, segment_churn, forecast_mse,
)
from evaluation.temporal_simulator import TemporalSimulator
from evaluation.metrics import compute_silhouette

REPAIRED_DIR = os.path.join(OUTPUT_DIR, "tables_repaired")
RFM_COLS = ["Recency", "Frequency", "Monetary"]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_transactions() -> pd.DataFrame:
    """Load the cleaned transactions, caching them next to the dataset."""
    cache = os.path.join(DATA_DIR, "transactions_clean.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    from data.download_dataset import load_online_retail
    df = load_online_retail()
    df.to_pickle(cache)
    return df


def ideal_centroids(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fresh fit on the window, with a seed independent of every architecture."""
    return KMeans(n_clusters=k, random_state=seed + 1000, n_init=10).fit(X).cluster_centers_


def raw_sequences(
    sim: TemporalSimulator, t: int, seq: int
) -> Tuple[np.ndarray, List]:
    """
    Raw RFM sequences over windows t-seq..t for customers present in all of
    them. Shape (n_customers, seq+1, 3); the last step is window t.
    """
    frames = [sim.get_monthly_rfm(i).set_index("CustomerID")[RFM_COLS]
              for i in range(t - seq, t + 1)]
    common = frames[0].index
    for f in frames[1:]:
        common = common.intersection(f.index)
    if len(common) == 0:
        return np.empty((0, seq + 1, 3)), []
    arr = np.stack([f.loc[common].values.astype(np.float64) for f in frames], axis=1)
    return arr, list(common)


def normalise_on_history(arr: np.ndarray) -> np.ndarray:
    """Z-score using the input steps only, so the target never leaks."""
    hist = arr[:, :-1, :].reshape(-1, arr.shape[2])
    return (arr - hist.mean(axis=0)) / (hist.std(axis=0) + 1e-10)


# ── Architectures ────────────────────────────────────────────────────


def run_static(sim: TemporalSimulator, k: int, seed: int) -> List[Dict]:
    rfm_0, _ = sim.get_monthly_data(0)
    X_0, scaler_0 = normalize_rfm(rfm_0)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X_0)
    prev_ids, prev_labels = rfm_0["CustomerID"].values, km.labels_

    rows = []
    for t in range(1, sim.num_months):
        rfm_t, raw_t = sim.get_monthly_data(t)
        ids = rfm_t["CustomerID"].values
        X_own, _ = normalize_rfm(rfm_t, scaler=scaler_0)
        X_common, _ = normalize_rfm(rfm_t)
        labels = km.predict(X_own)
        churn, n_common = segment_churn(prev_ids, prev_labels, ids, labels)
        rows.append({
            "month": t,
            "silhouette_own": compute_silhouette(X_own, labels),
            "silhouette_common": compute_silhouette(X_common, labels),
            "centroid_drift": centroid_drift(km.cluster_centers_, ideal_centroids(X_own, k, seed)),
            "scaler_staleness": scaler_staleness(scaler_0.mean_, scaler_0.scale_, raw_t),
            "segment_churn": churn,
            "n_common": n_common,
        })
        prev_ids, prev_labels = ids, labels
    return rows


def run_batch(sim: TemporalSimulator, k: int, seed: int) -> List[Dict]:
    rfm_0, _ = sim.get_monthly_data(0)
    X_0, _ = normalize_rfm(rfm_0)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X_0)
    prev_ids, prev_labels = rfm_0["CustomerID"].values, km.labels_

    rows = []
    for t in range(1, sim.num_months):
        rfm_t, raw_t = sim.get_monthly_data(t)
        ids = rfm_t["CustomerID"].values
        X_t, scaler_t = normalize_rfm(rfm_t)
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X_t)
        labels = km.labels_
        churn, n_common = segment_churn(prev_ids, prev_labels, ids, labels)
        sil = compute_silhouette(X_t, labels)
        rows.append({
            "month": t,
            "silhouette_own": sil,
            "silhouette_common": sil,
            "centroid_drift": centroid_drift(km.cluster_centers_, ideal_centroids(X_t, k, seed)),
            "scaler_staleness": scaler_staleness(scaler_t.mean_, scaler_t.scale_, raw_t),
            "segment_churn": churn,
            "n_common": n_common,
        })
        prev_ids, prev_labels = ids, labels
    return rows


def run_sepa(sim: TemporalSimulator, k: int, seed: int, first_stage=None) -> Tuple[List[Dict], List[Dict]]:
    """Returns (per-window indicator rows, per-window forecast rows)."""
    # first_stage: any object with partial_fit(X) -> labels and a .centroids property
    clusterer = first_stage or IncrementalClusterer(n_clusters=k, batch_size=MINIBATCH_SIZE, random_state=seed)
    dl = DeepLearningCore(
        n_clusters=k,
        cnn_out_channels=CNN_OUT_CHANNELS, cnn_kernel_size=CNN_KERNEL_SIZE,
        cnn_lr=CNN_LEARNING_RATE, cnn_epochs=CNN_EPOCHS,
        lstm_hidden_size=LSTM_HIDDEN_SIZE, lstm_num_layers=LSTM_NUM_LAYERS,
        lstm_lr=LSTM_LEARNING_RATE, lstm_epochs=LSTM_EPOCHS,
    )
    seq = LSTM_SEQ_LENGTH
    lstm_trained = False
    prev = {}  # variant -> (ids, labels)
    rows, forecast_rows = [], []

    for t in range(sim.num_months):
        rfm_t, raw_t = sim.get_monthly_data(t)
        ids = rfm_t["CustomerID"].values
        X_t, scaler_t = normalize_rfm(rfm_t)

        stage2_labels = clusterer.partial_fit(X_t)
        dl.train_cnn(X_t, stage2_labels)
        cnn_features = dl.get_cnn_features(X_t)

        lstm_features: Optional[np.ndarray] = None
        if t >= seq:
            arr, seq_ids = raw_sequences(sim, t, seq)
            if len(seq_ids) > 0:
                norm = normalise_on_history(arr)
                inputs, target = norm[:, :-1, :], norm[:, -1, :]

                # Out-of-sample score: the model has not yet seen window t.
                if lstm_trained:
                    pred, _ = dl.get_lstm_predictions(list(inputs))
                    forecast_rows.append({
                        "month": t,
                        "n_customers": len(seq_ids),
                        "mse_lstm": forecast_mse(pred, target),
                        "mse_persistence": forecast_mse(inputs[:, -1, :], target),
                        "mse_history_mean": forecast_mse(inputs.mean(axis=1), target),
                    })

                dl.train_lstm(list(norm))
                lstm_trained = True

                # Next-window forecast used as a Stage 4 feature (as in the
                # original pipeline): zeros for customers without history.
                nxt, _ = dl.get_lstm_predictions(list(norm[:, 1:, :]))
                lstm_features = np.zeros((len(X_t), 3))
                pos = {cid: i for i, cid in enumerate(ids)}
                for i, cid in enumerate(seq_ids):
                    lstm_features[pos[cid]] = nxt[i]

        X_fused, _ = fuse_features(cnn_features, lstm_features, n_components=PCA_N_COMPONENTS)
        final_labels, _, sil_own = adaptive_segment(X_fused, n_clusters=k)

        # Ablation: same pipeline without the forecaster feature.
        X_nolstm, _ = fuse_features(cnn_features, None, n_components=PCA_N_COMPONENTS)
        nolstm_labels, _, _ = adaptive_segment(X_nolstm, n_clusters=k)

        variants = {
            "full": final_labels,
            "no_lstm": nolstm_labels,
            "stage2_only": stage2_labels,
        }
        if t > 0:
            row = {
                "month": t,
                "silhouette_own": sil_own,
                "centroid_drift": centroid_drift(clusterer.centroids, ideal_centroids(X_t, k, seed)),
                "scaler_staleness": scaler_staleness(scaler_t.mean_, scaler_t.scale_, raw_t),
            }
            for name, labels in variants.items():
                churn, n_common = segment_churn(prev[name][0], prev[name][1], ids, labels)
                suffix = "" if name == "full" else f"_{name}"
                row[f"silhouette_common{suffix}"] = compute_silhouette(X_t, labels)
                row[f"segment_churn{suffix}"] = churn
                row["n_common"] = n_common
            rows.append(row)
        prev = {name: (ids, labels) for name, labels in variants.items()}

    return rows, forecast_rows


# ── Aggregation ──────────────────────────────────────────────────────


def summarise(per_seed: List[List[Dict]]) -> Dict:
    """Mean and standard deviation over seeds of the per-run window mean."""
    keys = [key for key in per_seed[0][0] if key not in ("month", "n_common", "n_customers")]
    out = {}
    for key in keys:
        run_means = [np.nanmean([row[key] for row in run]) for run in per_seed]
        out[key] = {"mean": float(np.mean(run_means)), "std": float(np.std(run_means))}
    return out


def per_month(per_seed: List[List[Dict]]) -> List[Dict]:
    """Mean over seeds for every window."""
    out = []
    for i, first in enumerate(per_seed[0]):
        row = {"month": first["month"]}
        for key in first:
            if key != "month":
                row[key] = float(np.nanmean([run[i][key] for run in per_seed]))
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--k", type=int, nargs="*", default=K_VALUES)
    args = parser.parse_args()

    sim = TemporalSimulator(load_transactions(), 12)
    windows = []
    for t in range(sim.num_months):
        rfm_t, _ = sim.get_monthly_data(t)
        txns = sim.transactions[sim.transactions["YearMonth"] == sim.months[t]]
        windows.append({
            "month": t, "period": str(sim.months[t]),
            "n_customers": int(len(rfm_t)),
            "last_transaction": str(txns["InvoiceDate"].max().date()),
        })
        print(windows[-1])

    results = {"seeds": args.seeds, "windows": windows, "by_k": {}}
    for k in args.k:
        runs = {"static": [], "batch_retrained": [], "sepa": [], "forecast": []}
        for seed in range(args.seeds):
            t0 = time.perf_counter()
            set_seed(seed)
            runs["static"].append(run_static(sim, k, seed))
            runs["batch_retrained"].append(run_batch(sim, k, seed))
            sepa_rows, forecast_rows = run_sepa(sim, k, seed)
            runs["sepa"].append(sepa_rows)
            runs["forecast"].append(forecast_rows)
            print(f"k={k} seed={seed} done in {time.perf_counter() - t0:.0f}s", flush=True)
        results["by_k"][str(k)] = {
            name: {"summary": summarise(r), "per_month": per_month(r)}
            for name, r in runs.items()
        }

    os.makedirs(REPAIRED_DIR, exist_ok=True)
    path = os.path.join(REPAIRED_DIR, "repaired_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {path}")

    for k, res in results["by_k"].items():
        print(f"\n== k={k} (mean ± sd over {args.seeds} seeds) ==")
        for name in ("static", "batch_retrained", "sepa", "forecast"):
            print(f"  {name}")
            for key, v in res[name]["summary"].items():
                print(f"    {key:<32} {v['mean']:.3f} ± {v['std']:.3f}")


if __name__ == "__main__":
    main()
