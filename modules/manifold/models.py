"""
Manifold Learning Models & Benchmarking Pipeline
Algorithms:
- MDS (Multidimensional Scaling: Metric & Non-Metric)
- Kernel PCA (KPCA: RBF, Poly, Cosine, Sigmoid)
- t-SNE
- Isomap (Range of geodesic neighbors K)
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.decomposition import KernelPCA
from sklearn.manifold import Isomap, MDS, TSNE
from modules.manifold.metrics import evaluate_manifold_embedding

MANIFOLD_NAMES = {
    "mds": "MDS (Multidimensional Scaling)",
    "kpca": "Kernel PCA",
    "tsne": "t-SNE",
    "isomap": "Isomap",
}


def build_manifold_model(model_key: str, params: Dict[str, Any], n_components: int, n_samples: int):
    """Instantiates one of the 4 manifold learning algorithms."""
    if model_key == "mds":
        metric = bool(params.get("metric", True))
        max_iter = int(params.get("max_iter", 200))
        return MDS(
            n_components=n_components,
            metric=metric,
            max_iter=max_iter,
            n_init=1,
            normalized_stress="auto",
            random_state=42,
        )

    elif model_key == "kpca":
        kernel = params.get("kernel", "rbf")
        gamma = params.get("gamma", None)
        if gamma not in (None, "", "auto"):
            try:
                gamma = float(gamma)
            except ValueError:
                gamma = None
        else:
            gamma = None
        return KernelPCA(
            n_components=n_components,
            kernel=kernel,
            gamma=gamma,
            random_state=42,
        )

    elif model_key == "tsne":
        perplexity = float(params.get("perplexity", 30.0))
        perplexity = min(perplexity, max(5.0, (n_samples - 1) / 3.0))
        max_iter = int(params.get("max_iter", 500))
        learning_rate = params.get("learning_rate", "auto")
        if learning_rate != "auto":
            try:
                learning_rate = float(learning_rate)
            except ValueError:
                learning_rate = "auto"
        return TSNE(
            n_components=n_components,
            perplexity=perplexity,
            max_iter=max_iter,
            learning_rate=learning_rate,
            init="pca",
            random_state=42,
        )

    elif model_key == "isomap":
        n_neighbors = int(params.get("n_neighbors", 10))
        n_neighbors = min(max(2, n_neighbors), max(2, n_samples - 2))
        metric = params.get("metric", "minkowski")
        return Isomap(
            n_components=n_components,
            n_neighbors=n_neighbors,
            metric=metric,
        )

    else:
        raise ValueError(f"Unknown manifold learning algorithm: {model_key}")


def _scale_to_box(coords: np.ndarray, box_half: float = 14.0) -> np.ndarray:
    """Scales coordinates into [-box_half, box_half] for clean Three.js rendering."""
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    ranges = np.where((maxs - mins) == 0, 1.0, (maxs - mins))
    return ((coords - mins) / ranges - 0.5) * (2.0 * box_half)


def _fit_single_manifold(
    model_key: str,
    params: Dict[str, Any],
    X: np.ndarray,
    labels: Optional[np.ndarray],
    n_samples: int,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Fits 3D & 2D embeddings for one manifold configuration and computes quality metrics."""
    start_t = time.perf_counter()
    model_3d = build_manifold_model(model_key, params, n_components=3, n_samples=n_samples)
    coords_3d = model_3d.fit_transform(X)

    if model_key == "tsne":
        model_2d = build_manifold_model(model_key, params, n_components=2, n_samples=n_samples)
        coords_2d = model_2d.fit_transform(X)
    else:
        coords_2d = coords_3d[:, :2]

    exec_time = round(time.perf_counter() - start_t, 4)
    metrics = evaluate_manifold_embedding(X, coords_2d, labels=labels)
    metrics["exec_time_sec"] = exec_time
    return metrics, coords_2d, coords_3d


def _pack_points(
    coords_2d: np.ndarray,
    coords_3d: np.ndarray,
    labels: Optional[np.ndarray],
    class_names: List[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    scaled_3d = _scale_to_box(coords_3d, box_half=14.0)
    pts_2d, pts_3d = [], []
    for i in range(len(coords_2d)):
        cls_id = int(labels[i]) if labels is not None else 0
        cls_label = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
        pts_2d.append({
            "idx": i,
            "x": round(float(coords_2d[i, 0]), 4),
            "y": round(float(coords_2d[i, 1]), 4),
            "cls_id": cls_id,
            "cls_name": cls_label,
        })
        pts_3d.append({
            "idx": i,
            "x": round(float(scaled_3d[i, 0]), 3),
            "y": round(float(scaled_3d[i, 1]), 3),
            "z": round(float(scaled_3d[i, 2]), 3),
            "cls_id": cls_id,
            "cls_name": cls_label,
        })
    return pts_2d, pts_3d


def run_manifold_pipeline(
    X: np.ndarray,
    labels: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    models_config: Optional[Dict[str, Dict[str, Any]]] = None,
    max_points: int = 1200,
) -> Dict[str, Any]:
    """
    Runs MDS (Metric & Non-Metric), Kernel PCA (multiple kernels), t-SNE,
    and Isomap (range of K values) on X. Automatically selects the best variant
    for each algorithm (by Trustworthiness) for the main leaderboard and 2D/3D views.
    """
    if models_config is None:
        models_config = {}

    n_samples = len(X)
    if n_samples > max_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(n_samples, size=max_points, replace=False)
        X = X[idx]
        if labels is not None:
            labels = labels[idx]
        n_samples = len(X)

    if class_names is None:
        if labels is not None:
            class_names = [f"Class {c}" for c in sorted(np.unique(labels))]
        else:
            class_names = ["All Samples"]
            labels = np.zeros(n_samples, dtype=int)

    leaderboard: List[Dict[str, Any]] = []
    embeddings_2d: Dict[str, List[Dict[str, Any]]] = {}
    embeddings_3d: Dict[str, List[Dict[str, Any]]] = {}

    # 1. MDS (Metric &/or Non-Metric)
    mds_cfg = models_config.get("mds", {})
    mds_modes = mds_cfg.get("modes")
    if not mds_modes:
        mds_modes = [bool(mds_cfg.get("metric", True))]
    mds_iter = int(mds_cfg.get("max_iter", 200))

    mds_tuning: List[Dict[str, Any]] = []
    best_mds, best_mds_2d, best_mds_3d = None, None, None
    for is_metric in mds_modes:
        m, c2d, c3d = _fit_single_manifold(
            "mds", {"metric": bool(is_metric), "max_iter": mds_iter}, X, labels, n_samples
        )
        mode_label = "Metric MDS" if is_metric else "Non-Metric MDS"
        m.update({"mode": mode_label, "label": mode_label, "is_best": False})
        mds_tuning.append(m)
        if best_mds is None or m["trustworthiness"] > best_mds["trustworthiness"]:
            best_mds, best_mds_2d, best_mds_3d = m, c2d, c3d

    best_mds["is_best"] = True
    mds_entry = dict(best_mds)
    mds_entry.update({"model_key": "mds", "model_name": f"MDS ({best_mds['label'].replace(' MDS', '')})"})
    leaderboard.append(mds_entry)
    embeddings_2d["mds"], embeddings_3d["mds"] = _pack_points(best_mds_2d, best_mds_3d, labels, class_names)

    # 2. Kernel PCA (Multiple Kernels)
    kpca_cfg = models_config.get("kpca", {})
    kpca_kernels = kpca_cfg.get("kernels") or [kpca_cfg.get("kernel", "rbf")]
    kpca_tuning: List[Dict[str, Any]] = []
    best_kpca, best_kpca_2d, best_kpca_3d = None, None, None
    for kern in kpca_kernels:
        m, c2d, c3d = _fit_single_manifold("kpca", {"kernel": kern}, X, labels, n_samples)
        m.update({"kernel": kern, "label": kern.upper(), "is_best": False})
        kpca_tuning.append(m)
        if best_kpca is None or m["trustworthiness"] > best_kpca["trustworthiness"]:
            best_kpca, best_kpca_2d, best_kpca_3d = m, c2d, c3d

    best_kpca["is_best"] = True
    kpca_entry = dict(best_kpca)
    kpca_entry.update({"model_key": "kpca", "model_name": f"Kernel PCA ({best_kpca['label']})"})
    leaderboard.append(kpca_entry)
    embeddings_2d["kpca"], embeddings_3d["kpca"] = _pack_points(best_kpca_2d, best_kpca_3d, labels, class_names)

    # 3. t-SNE
    tsne_cfg = models_config.get("tsne", {})
    tsne_m, tsne_2d, tsne_3d = _fit_single_manifold("tsne", tsne_cfg, X, labels, n_samples)
    tsne_m.update({"model_key": "tsne", "model_name": MANIFOLD_NAMES["tsne"]})
    leaderboard.append(tsne_m)
    embeddings_2d["tsne"], embeddings_3d["tsne"] = _pack_points(tsne_2d, tsne_3d, labels, class_names)

    # 4. Isomap (Range of K neighbors)
    iso_cfg = models_config.get("isomap", {})
    iso_ks = iso_cfg.get("k_values") or [int(iso_cfg.get("n_neighbors", 10))]
    iso_ks = sorted({min(max(2, int(k)), max(2, n_samples - 2)) for k in iso_ks})
    isomap_tuning: List[Dict[str, Any]] = []
    best_iso, best_iso_2d, best_iso_3d = None, None, None
    for k in iso_ks:
        m, c2d, c3d = _fit_single_manifold("isomap", {"n_neighbors": k}, X, labels, n_samples)
        m.update({"k": k, "label": f"K={k}", "is_best": False})
        isomap_tuning.append(m)
        if best_iso is None or m["trustworthiness"] > best_iso["trustworthiness"]:
            best_iso, best_iso_2d, best_iso_3d = m, c2d, c3d

    best_iso["is_best"] = True
    iso_entry = dict(best_iso)
    iso_entry.update({"model_key": "isomap", "model_name": f"Isomap (Best K={best_iso['k']})"})
    leaderboard.append(iso_entry)
    embeddings_2d["isomap"], embeddings_3d["isomap"] = _pack_points(best_iso_2d, best_iso_3d, labels, class_names)

    # Sort leaderboard by Trustworthiness descending
    leaderboard = sorted(leaderboard, key=lambda x: x["trustworthiness"], reverse=True)

    return {
        "leaderboard": leaderboard,
        "mds_tuning": mds_tuning,
        "kpca_tuning": kpca_tuning,
        "isomap_tuning": isomap_tuning,
        "embeddings_2d": embeddings_2d,
        "embeddings_3d": embeddings_3d,
        "class_names": class_names,
        "n_samples": n_samples,
        "n_features": int(X.shape[1]),
    }
