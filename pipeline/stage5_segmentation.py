"""
Stage 5: Adaptive Segmentation — Agglomerative Hierarchical Clustering.

Uses Ward linkage to dynamically discover cluster structure from the
fused feature space. Unlike K-means, discovers non-convex boundaries
and can determine optimal cluster count from data.

Distance metric: d(C_i, C_j) = sqrt[(|C_i|+|C_j|)/T] · ||x̄_i - x̄_j||²
"""
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, fcluster
from typing import Tuple


def adaptive_segment(
    X: np.ndarray,
    n_clusters: int = None,
    find_optimal_k: bool = False,
    k_range: tuple = (2, 8),
) -> Tuple[np.ndarray, int, float]:
    """
    Perform agglomerative hierarchical clustering with Ward linkage.

    Parameters
    ----------
    X : (N, D) feature matrix (output of Stage 4 fusion).
    n_clusters : int, optional
        Fixed number of clusters. If None and find_optimal_k is True,
        the optimal k is discovered automatically.
    find_optimal_k : bool
        If True and n_clusters is None, search for optimal k using
        silhouette score.
    k_range : tuple
        Range of k values to search when finding optimal k.

    Returns
    -------
    labels : (N,) cluster assignments
    k : int — number of clusters used
    sil_score : float — silhouette score of the result
    """
    if n_clusters is not None:
        model = AgglomerativeClustering(
            n_clusters=n_clusters, linkage="ward"
        )
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels) if len(set(labels)) > 1 else 0.0
        return labels, n_clusters, float(sil)

    if find_optimal_k:
        best_k, best_sil, best_labels = 2, -1.0, None

        for k in range(k_range[0], k_range[1] + 1):
            model = AgglomerativeClustering(n_clusters=k, linkage="ward")
            labels = model.fit_predict(X)
            sil = silhouette_score(X, labels) if k > 1 else 0.0
            if sil > best_sil:
                best_k, best_sil, best_labels = k, sil, labels

        return best_labels, best_k, float(best_sil)

    # Default: use distance threshold for automatic k discovery
    Z = linkage(X, method="ward")
    # Use median distance as threshold
    threshold = np.median(Z[:, 2])
    labels = fcluster(Z, t=threshold, criterion="distance") - 1  # 0-indexed
    k = len(set(labels))
    sil = silhouette_score(X, labels) if k > 1 else 0.0

    return labels, k, float(sil)
