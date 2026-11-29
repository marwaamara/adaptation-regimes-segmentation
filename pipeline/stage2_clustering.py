"""
Stage 2: Scalable Clustering — MiniBatchKMeans with Incremental Centroid Updates.

Achieves O(b) computational complexity where b = mini-batch size,
enabling continuous centroid evolution without full dataset recomputation.
Learning rate: η = 1/(n_j + 1) (built into sklearn's MiniBatchKMeans).
"""
import numpy as np
from sklearn.cluster import MiniBatchKMeans


class IncrementalClusterer:
    """Wraps MiniBatchKMeans for incremental centroid evolution."""

    def __init__(self, n_clusters: int, batch_size: int = 1000, random_state: int = 42):
        self.n_clusters = n_clusters
        self.model = MiniBatchKMeans(
            n_clusters=n_clusters,
            batch_size=batch_size,
            random_state=random_state,
            n_init="auto",
        )
        self._previous_centroids = None
        self._is_fitted = False

    def partial_fit(self, X: np.ndarray) -> np.ndarray:
        """
        Incrementally update centroids with new data batch.

        Returns cluster labels for X.
        """
        # Store previous centroids for drift measurement
        if self._is_fitted:
            self._previous_centroids = self.model.cluster_centers_.copy()

        self.model.partial_fit(X)
        self._is_fitted = True

        return self.model.predict(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign samples to nearest centroid."""
        return self.model.predict(X)

    @property
    def centroids(self) -> np.ndarray:
        """Current centroid positions."""
        return self.model.cluster_centers_.copy()

    @property
    def previous_centroids(self) -> np.ndarray | None:
        """Centroids before the last partial_fit call."""
        return self._previous_centroids

    def centroid_drift(self) -> float:
        """
        Euclidean distance between previous and current centroids.
        Returns 0.0 if no previous centroids exist.
        """
        if self._previous_centroids is None:
            return 0.0
        return float(np.mean(
            np.linalg.norm(self.model.cluster_centers_ - self._previous_centroids, axis=1)
        ))
