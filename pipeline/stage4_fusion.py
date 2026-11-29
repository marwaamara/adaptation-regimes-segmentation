"""
Stage 4: Feature Fusion — Concatenation + PCA Synthesis.

Merges spatial features (CNN) and temporal predictions (LSTM) into a
unified representation, then reduces dimensionality via PCA to remove
redundant variance.

V_final = PCA( Concat(Z_cnn, H_lstm) )
"""
import numpy as np
from sklearn.decomposition import PCA
from typing import Tuple, Optional


def fuse_features(
    cnn_features: np.ndarray,
    lstm_predictions: Optional[np.ndarray],
    n_components: int = 3,
    pca_model: PCA = None,
) -> Tuple[np.ndarray, PCA]:
    """
    Fuse CNN and LSTM features, then apply PCA.

    Parameters
    ----------
    cnn_features : (N, cnn_dim)
        Learned features from CNN feature extractor.
    lstm_predictions : (N, 3) or None
        LSTM predicted next-month RFM. None if LSTM not yet active
        (first few months without enough history).
    n_components : int
        Number of PCA components to retain.
    pca_model : PCA, optional
        If provided, use this fitted PCA (for consistency across windows).
        If None, fit a new PCA.

    Returns
    -------
    X_fused : (N, n_components)
        Fused and reduced feature matrix.
    pca_model : PCA
        The fitted PCA object.
    """
    if lstm_predictions is not None and len(lstm_predictions) == len(cnn_features):
        combined = np.hstack([cnn_features, lstm_predictions])
    else:
        # LSTM not available — use CNN features only, pad with zeros
        padding = np.zeros((cnn_features.shape[0], 3))
        combined = np.hstack([cnn_features, padding])

    # Ensure n_components doesn't exceed feature count or sample count
    max_components = min(n_components, combined.shape[1], combined.shape[0])

    if pca_model is None:
        pca_model = PCA(n_components=max_components)
        X_fused = pca_model.fit_transform(combined)
    else:
        X_fused = pca_model.transform(combined)

    return X_fused, pca_model
