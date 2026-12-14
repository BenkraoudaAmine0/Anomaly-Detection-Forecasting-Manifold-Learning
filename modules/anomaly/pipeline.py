"""
Anomaly Detection Pipeline & Evaluation Suite
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from modules.anomaly.models import build_anomaly_model

MODEL_LABELS = {
    "ocsvm": "One-Class SVM",
    "iforest": "Isolation Forest",
    "lof": "Local Outlier Factor (LOF)",
    "ee": "Elliptic Envelope (EE)"
}


def rank_normalize(scores: np.ndarray) -> np.ndarray:
    """Normalize raw scores to [0, 1] via empirical CDF percentile ranking."""
    n = len(scores)
    if n <= 1:
        return np.zeros_like(scores)
    ranks = stats.rankdata(scores, method="average")
    return (ranks - 1.0) / (n - 1.0)


def compute_jaccard_similarity(pred1: np.ndarray, pred2: np.ndarray) -> float:
    """Computes Jaccard similarity index between two boolean anomaly indicator masks."""
    intersection = np.logical_and(pred1 == 1, pred2 == 1).sum()
    union = np.logical_or(pred1 == 1, pred2 == 1).sum()
    if union == 0:
        return 1.0
    return round(float(intersection / union), 4)


def run_anomaly_pipeline(
    X: np.ndarray,
    contamination: float = 0.05,
    models_config: Optional[Dict[str, Dict[str, Any]]] = None,
    max_3d_points: int = 1500
) -> Dict[str, Any]:
    """
    Executes training and evaluation for the 4 anomaly detection models:
    - Fits models and measures training time
    - Normalizes anomaly scores (0 to 1, where 1 is highest anomaly)
    - Computes binary predictions (1 = anomaly, 0 = normal)
    - Calculates multi-model consensus ensemble and pairwise agreement
    - Computes 3D PCA coordinates for interactive Three.js point cloud
    """
    if models_config is None:
        models_config = {
            "ocsvm": {"kernel": "rbf", "nu": contamination, "gamma": "scale"},
            "iforest": {"n_estimators": 150, "contamination": contamination, "random_state": 42},
            "lof": {"n_neighbors": 20, "contamination": contamination, "metric": "minkowski"},
            "ee": {"contamination": contamination, "support_fraction": None, "assume_centered": False}
        }

    n_samples, n_features = X.shape
    c = float(min(max(contamination, 0.001), 0.5))

    model_results: Dict[str, Dict[str, Any]] = {}
    normalized_scores: Dict[str, np.ndarray] = {}
    binary_preds: Dict[str, np.ndarray] = {}

    for model_key in ("iforest", "lof", "ee"):
        params = models_config.get(model_key, {})
        start_t = time.perf_counter()

        model = build_anomaly_model(model_key, params, c)

        try:
            model.fit(X)
            if hasattr(model, "decision_function"):
                anomaly_raw = -model.decision_function(X)
            elif hasattr(model, "score_samples"):
                anomaly_raw = -model.score_samples(X)
            elif hasattr(model, "negative_outlier_factor_"):
                anomaly_raw = -model.negative_outlier_factor_
            else:
                raw_pred = model.predict(X)
                anomaly_raw = (raw_pred == -1).astype(float)

            raw_preds = model.predict(X)
            is_anomaly = (raw_preds == -1).astype(int)

        except Exception as e:
            if model_key == "ee":
                from sklearn.covariance import EmpiricalCovariance
                ec = EmpiricalCovariance().fit(X)
                mahal = ec.mahalanobis(X)
                anomaly_raw = mahal
                cutoff = float(np.quantile(mahal, 1.0 - c))
                is_anomaly = (mahal >= cutoff).astype(int)
            else:
                raise e

        exec_time = round(time.perf_counter() - start_t, 4)
        norm_score = rank_normalize(anomaly_raw)

        outlier_count = int(is_anomaly.sum())
        outlier_pct = round(outlier_count / n_samples * 100, 2)

        model_results[model_key] = {
            "name": MODEL_LABELS[model_key],
            "key": model_key,
            "outliers_count": outlier_count,
            "outliers_pct": outlier_pct,
            "exec_time_sec": exec_time,
            "mean_anomaly_score": round(float(np.mean(norm_score)), 4),
            "max_anomaly_score": round(float(np.max(norm_score)), 4)
        }
        normalized_scores[model_key] = norm_score
        binary_preds[model_key] = is_anomaly

    # One-Class SVM: Multi-Kernel x Multi-Gamma tuning with auto-best selection
    ocsvm_params = models_config.get("ocsvm", {})
    raw_kernels = ocsvm_params.get("kernels") or [ocsvm_params.get("kernel", "rbf")]
    raw_gammas = ocsvm_params.get("gammas") or [ocsvm_params.get("gamma", "scale")]
    ocsvm_nu = float(ocsvm_params.get("nu", c))

    combos: List[Tuple[str, Any]] = []
    seen_linear = False
    for k_val in raw_kernels:
        if k_val == "linear":
            if not seen_linear:
                combos.append(("linear", "auto"))
                seen_linear = True
        else:
            for g_val in raw_gammas:
                combos.append((k_val, g_val))
    if not combos:
        combos = [("rbf", "scale")]

    ocsvm_tuning: List[Dict[str, Any]] = []
    best_ocsvm: Optional[Dict[str, Any]] = None
    best_norm_score: Optional[np.ndarray] = None
    best_is_anomaly: Optional[np.ndarray] = None

    for k_val, g_val in combos:
        start_t = time.perf_counter()
        model = build_anomaly_model("ocsvm", {"kernel": k_val, "gamma": g_val, "nu": ocsvm_nu}, c)
        model.fit(X)
        if hasattr(model, "decision_function"):
            anomaly_raw = -model.decision_function(X)
        else:
            anomaly_raw = (model.predict(X) == -1).astype(float)
        is_anomaly = (model.predict(X) == -1).astype(int)
        exec_time = round(time.perf_counter() - start_t, 4)
        norm_score = rank_normalize(anomaly_raw)

        outlier_count = int(is_anomaly.sum())
        outlier_pct = round(outlier_count / n_samples * 100, 2)
        mean_jacc = round(
            float(np.mean([compute_jaccard_similarity(is_anomaly, binary_preds[m]) for m in ("iforest", "lof", "ee")])),
            4,
        )
        label = "LINEAR" if k_val == "linear" else f"{k_val.upper()} · γ={g_val}"
        entry = {
            "label": label,
            "kernel": k_val,
            "gamma": "—" if k_val == "linear" else str(g_val),
            "outliers_count": outlier_count,
            "outliers_pct": outlier_pct,
            "mean_jaccard": mean_jacc,
            "exec_time_sec": exec_time,
            "is_best": False,
        }
        ocsvm_tuning.append(entry)

        if (
            best_ocsvm is None
            or mean_jacc > best_ocsvm["mean_jaccard"]
            or (mean_jacc == best_ocsvm["mean_jaccard"] and exec_time < best_ocsvm["exec_time_sec"])
        ):
            best_ocsvm = entry
            best_norm_score = norm_score
            best_is_anomaly = is_anomaly

    assert best_ocsvm is not None and best_norm_score is not None and best_is_anomaly is not None
    best_ocsvm["is_best"] = True

    model_results["ocsvm"] = {
        "name": f"One-Class SVM ({best_ocsvm['label']})",
        "key": "ocsvm",
        "outliers_count": best_ocsvm["outliers_count"],
        "outliers_pct": best_ocsvm["outliers_pct"],
        "exec_time_sec": best_ocsvm["exec_time_sec"],
        "mean_anomaly_score": round(float(np.mean(best_norm_score)), 4),
        "max_anomaly_score": round(float(np.max(best_norm_score)), 4),
    }
    normalized_scores["ocsvm"] = best_norm_score
    binary_preds["ocsvm"] = best_is_anomaly

    # Multi-Model Consensus Ensemble
    score_matrix = np.vstack([normalized_scores[k] for k in ("ocsvm", "iforest", "lof", "ee")])
    consensus_scores = np.mean(score_matrix, axis=0)
    pred_matrix = np.vstack([binary_preds[k] for k in ("ocsvm", "iforest", "lof", "ee")])
    votes = np.sum(pred_matrix, axis=0)  # 0 to 4

    # Flagged if at least 2 models agree, or score above 1-c quantile
    consensus_cutoff = float(np.quantile(consensus_scores, 1.0 - c))
    consensus_flags = ((votes >= 2) | (consensus_scores >= consensus_cutoff)).astype(int)

    consensus_count = int(consensus_flags.sum())
    model_results["consensus"] = {
        "name": "Consensus Ensemble",
        "key": "consensus",
        "outliers_count": consensus_count,
        "outliers_pct": round(consensus_count / n_samples * 100, 2),
        "exec_time_sec": round(sum(m["exec_time_sec"] for m in model_results.values()), 4),
        "mean_anomaly_score": round(float(np.mean(consensus_scores)), 4),
        "max_anomaly_score": round(float(np.max(consensus_scores)), 4)
    }

    # Pairwise Jaccard Agreement Matrix
    keys = ["ocsvm", "iforest", "lof", "ee", "consensus"]
    agreement_matrix: Dict[str, Dict[str, float]] = {}
    for k1 in keys:
        agreement_matrix[k1] = {}
        for k2 in keys:
            p1 = consensus_flags if k1 == "consensus" else binary_preds[k1]
            p2 = consensus_flags if k2 == "consensus" else binary_preds[k2]
            agreement_matrix[k1][k2] = compute_jaccard_similarity(p1, p2)

    # 3D PCA Projection for Three.js Point Cloud
    pca = PCA(n_components=min(3, n_features))
    coords_3d = pca.fit_transform(X)
    if coords_3d.shape[1] < 3:
        # Pad with zeros if fewer than 3 dimensions
        coords_3d = np.pad(coords_3d, ((0, 0), (0, 3 - coords_3d.shape[1])))

    # Normalize 3D coordinates to [-15, 15] box for comfortable Three.js viewing
    mins = coords_3d.min(axis=0)
    maxs = coords_3d.max(axis=0)
    ranges = np.where((maxs - mins) == 0, 1.0, (maxs - mins))
    scaled_3d = ((coords_3d - mins) / ranges - 0.5) * 30.0

    # Subsample points if dataset is huge so Three.js renders at 60fps smoothly
    step = max(1, n_samples // max_3d_points)
    sampled_indices = list(range(0, n_samples, step))

    points_3d = []
    for idx in sampled_indices:
        points_3d.append({
            "idx": int(idx),
            "x": round(float(scaled_3d[idx, 0]), 3),
            "y": round(float(scaled_3d[idx, 1]), 3),
            "z": round(float(scaled_3d[idx, 2]), 3),
            "signal_val": round(float(X[idx, 0]), 3),
            "scores": {
                "ocsvm": round(float(normalized_scores["ocsvm"][idx]), 3),
                "iforest": round(float(normalized_scores["iforest"][idx]), 3),
                "lof": round(float(normalized_scores["lof"][idx]), 3),
                "ee": round(float(normalized_scores["ee"][idx]), 3),
                "consensus": round(float(consensus_scores[idx]), 3)
            },
            "flags": {
                "ocsvm": int(binary_preds["ocsvm"][idx]),
                "iforest": int(binary_preds["iforest"][idx]),
                "lof": int(binary_preds["lof"][idx]),
                "ee": int(binary_preds["ee"][idx]),
                "consensus": int(consensus_flags[idx])
            }
        })

    # Generate Score Distribution Histograms (10 bins per model)
    score_histograms: Dict[str, Any] = {}
    for k in ("ocsvm", "iforest", "lof", "ee", "consensus"):
        scores_arr = consensus_scores if k == "consensus" else normalized_scores[k]
        counts, bin_edges = np.histogram(scores_arr, bins=10, range=(0.0, 1.0))
        bin_labels = [f"{round(bin_edges[i], 1)}-{round(bin_edges[i+1], 1)}" for i in range(len(counts))]
        score_histograms[k] = {
            "bins": bin_labels,
            "counts": [int(c) for c in counts]
        }

    return {
        "models": model_results,
        "ocsvm_tuning": ocsvm_tuning,
        "agreement_matrix": agreement_matrix,
        "points_3d": points_3d,
        "score_histograms": score_histograms,
        "total_samples": n_samples,
        "contamination": c,
        "explained_variance_ratio": [round(float(v), 3) for v in pca.explained_variance_ratio_]
    }
