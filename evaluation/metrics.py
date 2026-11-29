"""
Evaluation Metrics — Silhouette score, scalability profiling, LSTM accuracy.
"""
import time
import tracemalloc
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score
from typing import Dict, List


def compute_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute silhouette score, handling edge cases."""
    n_unique = len(set(labels))
    if n_unique < 2 or n_unique >= len(X):
        return 0.0
    return float(silhouette_score(X, labels))


def scalability_benchmark(
    X_full: np.ndarray,
    volumes: List[int],
    n_clusters: int = 4,
    batch_size: int = 1000,
    random_state: int = 42,
) -> Dict[str, List[Dict]]:
    """
    Benchmark KMeans vs MiniBatchKMeans at different data volumes.

    Returns dict with keys 'kmeans' and 'minibatch', each a list of
    dicts with keys: volume, time_seconds, memory_mb.
    """
    results = {"kmeans": [], "minibatch": []}

    for vol in volumes:
        n = min(vol, len(X_full))
        # Subsample or repeat to reach target volume
        if n <= len(X_full):
            indices = np.random.RandomState(random_state).choice(
                len(X_full), size=n, replace=False
            )
            X = X_full[indices]
        else:
            repeats = vol // len(X_full) + 1
            X = np.tile(X_full, (repeats, 1))[:vol]

        # ── Standard KMeans ──
        tracemalloc.start()
        t0 = time.perf_counter()
        KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10).fit(X)
        km_time = time.perf_counter() - t0
        _, km_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        results["kmeans"].append({
            "volume": vol,
            "time_seconds": round(km_time, 3),
            "memory_mb": round(km_peak / 1024 / 1024, 1),
        })

        # ── MiniBatchKMeans ──
        tracemalloc.start()
        t0 = time.perf_counter()
        MiniBatchKMeans(
            n_clusters=n_clusters, batch_size=batch_size,
            random_state=random_state, n_init="auto"
        ).fit(X)
        mb_time = time.perf_counter() - t0
        _, mb_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        results["minibatch"].append({
            "volume": vol,
            "time_seconds": round(mb_time, 3),
            "memory_mb": round(mb_peak / 1024 / 1024, 1),
        })

        print(f"  Volume {vol:>7,}: KMeans={km_time:.2f}s/{km_peak/1024/1024:.0f}MB  "
              f"MiniBatch={mb_time:.2f}s/{mb_peak/1024/1024:.0f}MB")

    return results


def lstm_prediction_accuracy(
    predicted: np.ndarray, actual: np.ndarray
) -> Dict[str, float]:
    """
    Compute LSTM prediction accuracy metrics.

    Returns dict with mse, mae, and correlation.
    """
    mse = float(np.mean((predicted - actual) ** 2))
    mae = float(np.mean(np.abs(predicted - actual)))

    # Per-feature correlation
    correlations = []
    for i in range(predicted.shape[1]):
        if np.std(actual[:, i]) > 1e-10 and np.std(predicted[:, i]) > 1e-10:
            corr = np.corrcoef(predicted[:, i], actual[:, i])[0, 1]
            correlations.append(corr)
    avg_corr = float(np.mean(correlations)) if correlations else 0.0

    return {"mse": mse, "mae": mae, "avg_correlation": avg_corr}
