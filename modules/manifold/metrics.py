"""
Manifold Learning Quality & Class Separability Metrics
"""
from __future__ import annotations

from typing import Dict, Optional
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier


def compute_continuity(X_high: np.ndarray, X_low: np.ndarray, n_neighbors: int = 10) -> float:
    """
    Measures neighborhood preservation from low-dimensional embedding back to high-dimensional space
    (symmetric counterpart to Trustworthiness; 0.0 -> 1.0, higher is better).
    """
    return float(trustworthiness(X_low, X_high, n_neighbors=min(n_neighbors, max(1, len(X_high) // 2 - 1))))


def evaluate_manifold_embedding(
    X_high: np.ndarray,
    X_low: np.ndarray,
    labels: Optional[np.ndarray] = None,
    n_neighbors: int = 10,
) -> Dict[str, float]:
    """
    Computes:
    - trustworthiness (0..1)
    - continuity (0..1)
    - distance_correlation (Spearman r between pairwise distances)
    - silhouette_score (-1..1, if labels provided)
    - knn_accuracy (5-fold 5-NN classification accuracy in embedding space, if labels provided)
    """
    n = len(X_high)
    k = min(n_neighbors, max(1, n // 2 - 1))

    trust = float(trustworthiness(X_high, X_low, n_neighbors=k))
    cont = compute_continuity(X_high, X_low, n_neighbors=k)

    # Distance correlation on up to 600 points for speed
    if n > 600:
        idx = np.random.default_rng(42).choice(n, size=600, replace=False)
        d_high = pdist(X_high[idx])
        d_low = pdist(X_low[idx])
    else:
        d_high = pdist(X_high)
        d_low = pdist(X_low)

    dist_corr = 0.0
    if len(d_high) > 2:
        r_val, _ = spearmanr(d_high, d_low)
        if not np.isnan(r_val):
            dist_corr = float(r_val)

    sil = 0.0
    knn_acc = 0.0
    if labels is not None and len(np.unique(labels)) >= 2:
        try:
            sil = float(silhouette_score(X_low, labels))
        except Exception:
            sil = 0.0

        try:
            unique_counts = np.bincount(labels)
            min_cls = int(np.min(unique_counts[unique_counts > 0]))
            n_splits = min(5, max(2, min_cls))
            if min_cls >= 2:
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                preds = np.zeros_like(labels)
                for tr, te in skf.split(X_low, labels):
                    clf = KNeighborsClassifier(n_neighbors=min(5, len(tr)))
                    clf.fit(X_low[tr], labels[tr])
                    preds[te] = clf.predict(X_low[te])
                knn_acc = float(accuracy_score(labels, preds))
        except Exception:
            knn_acc = 0.0

    return {
        "trustworthiness": round(trust, 4),
        "continuity": round(cont, 4),
        "distance_correlation": round(dist_corr, 4),
        "silhouette_score": round(sil, 4),
        "knn_accuracy": round(knn_acc * 100.0, 2),
    }
