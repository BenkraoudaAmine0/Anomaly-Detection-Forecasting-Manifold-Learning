"""
Time Series Forecasting Model Execution Suite
Classical Models:
- K-Nearest Neighbors (KNN) with multi-K selection
- Support Vector Machine (SVR) with multi-kernel selection
- Decision Tree Regressor

Ensemble Models:
- XGBoost
- LightGBM
- Random Forest

Supports both 1-step (y is 1D) and Multi-step Horizon forecasting (y is 2D: H = 3, 6, 12, 24).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
import xgboost as xgb
from modules.forecasting.metrics import calculate_regression_metrics

MODEL_NAMES = {
    "knn": "KNN Regressor",
    "svm": "SVM Regressor (SVR)",
    "dtree": "Decision Tree Regressor",
    "xgboost": "XGBoost Regressor",
    "lightgbm": "LightGBM Regressor",
    "rf": "Random Forest Regressor",
}

MODEL_CATEGORIES = {
    "knn": "classical",
    "svm": "classical",
    "dtree": "classical",
    "xgboost": "ensemble",
    "lightgbm": "ensemble",
    "rf": "ensemble",
}


def build_forecaster(model_key: str, params: Dict[str, Any], is_multistep: bool = False):
    """Instantiate regressor (wrapped with MultiOutputRegressor when horizon > 1)."""
    if model_key == "knn":
        n_neighbors = max(1, int(params.get("n_neighbors", 5)))
        weights = params.get("weights", "uniform")
        base = Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights, n_jobs=-1)),
        ])
        return MultiOutputRegressor(base, n_jobs=-1) if is_multistep else base

    elif model_key == "svm":
        kernel = params.get("kernel", "rbf")
        c_val = float(params.get("C", 1.0))
        epsilon = float(params.get("epsilon", 0.1))
        base = Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVR(kernel=kernel, C=c_val, epsilon=epsilon)),
        ])
        return MultiOutputRegressor(base, n_jobs=-1) if is_multistep else base

    elif model_key == "dtree":
        max_depth = int(params.get("max_depth", 10)) if params.get("max_depth") else None
        min_samples_split = max(2, int(params.get("min_samples_split", 2)))
        base = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=int(params.get("random_state", 42)),
        )
        return base  # DecisionTreeRegressor natively supports 2D multi-output

    elif model_key == "xgboost":
        base = xgb.XGBRegressor(
            n_estimators=int(params.get("n_estimators", 150)),
            max_depth=int(params.get("max_depth", 6)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            random_state=int(params.get("random_state", 42)),
            n_jobs=-1,
        )
        return MultiOutputRegressor(base, n_jobs=-1) if is_multistep else base

    elif model_key == "lightgbm":
        base = lgb.LGBMRegressor(
            n_estimators=int(params.get("n_estimators", 150)),
            max_depth=int(params.get("max_depth", -1)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            num_leaves=int(params.get("num_leaves", 31)),
            random_state=int(params.get("random_state", 42)),
            verbose=-1,
            n_jobs=-1,
        )
        return MultiOutputRegressor(base, n_jobs=-1) if is_multistep else base

    elif model_key == "rf":
        base = RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 150)),
            max_depth=int(params.get("max_depth", 10)) if params.get("max_depth") else None,
            min_samples_split=int(params.get("min_samples_split", 2)),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            random_state=int(params.get("random_state", 42)),
            n_jobs=-1,
        )
        return base  # RandomForestRegressor natively supports 2D multi-output

    else:
        raise ValueError(f"Unknown forecasting model: {model_key}")


def _extract_feature_importances(regressor, feature_names: List[str]) -> Optional[List[Dict[str, Any]]]:
    """Extracts normalized feature importances from tree-based or MultiOutputRegressor models."""
    raw_imp = None
    if hasattr(regressor, "feature_importances_"):
        raw_imp = regressor.feature_importances_
    elif hasattr(regressor, "estimators_") and regressor.estimators_:
        imps = [est.feature_importances_ for est in regressor.estimators_ if hasattr(est, "feature_importances_")]
        if imps:
            raw_imp = np.mean(imps, axis=0)

    if raw_imp is None:
        return None

    total_imp = np.sum(raw_imp)
    norm_imp = raw_imp / total_imp if total_imp > 0 else raw_imp
    return [
        {"feature": fname, "importance": round(float(val), 4)}
        for fname, val in sorted(zip(feature_names, norm_imp), key=lambda x: x[1], reverse=True)[:10]
    ]


def _fit_and_score(
    model_key: str,
    params: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    is_multistep: bool,
):
    """Fits a single regressor configuration and returns (metrics_dict, y_pred, fitted_regressor)."""
    regressor = build_forecaster(model_key, params, is_multistep=is_multistep)

    if model_key == "svm" and len(X_train) > 4000:
        X_fit, y_fit = X_train[-4000:], y_train[-4000:]
    else:
        X_fit, y_fit = X_train, y_train

    start_fit = time.perf_counter()
    regressor.fit(X_fit, y_fit)
    fit_duration = round(time.perf_counter() - start_fit, 4)

    start_pred = time.perf_counter()
    y_pred = regressor.predict(X_test)
    pred_duration = round((time.perf_counter() - start_pred) * 1000.0, 2)

    y_true_flat = y_test.ravel()
    y_pred_flat = y_pred.ravel()
    metrics = calculate_regression_metrics(y_true_flat, y_pred_flat)
    metrics.update({
        "fit_time_sec": fit_duration,
        "inference_time_ms": pred_duration,
    })
    return metrics, y_pred, regressor


def _summarize_family(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes aggregate summary metrics for a model family (classical or ensemble)."""
    if not items:
        return {
            "count": 0, "avg_rmse": 0.0, "best_rmse": 0.0, "best_model": "-",
            "avg_mae": 0.0, "avg_mape": 0.0, "avg_r2": 0.0, "best_r2": 0.0,
            "avg_fit_time_sec": 0.0, "avg_inference_ms": 0.0,
        }
    best = min(items, key=lambda x: x["rmse"])
    return {
        "count": len(items),
        "avg_rmse": round(float(np.mean([m["rmse"] for m in items])), 4),
        "best_rmse": best["rmse"],
        "best_model": best["model_name"],
        "avg_mae": round(float(np.mean([m["mae"] for m in items])), 4),
        "avg_mape": round(float(np.mean([m["mape"] for m in items])), 2),
        "avg_r2": round(float(np.mean([m["r2"] for m in items])), 4),
        "best_r2": round(float(max(m["r2"] for m in items)), 4),
        "avg_fit_time_sec": round(float(np.mean([m["fit_time_sec"] for m in items])), 4),
        "avg_inference_ms": round(float(np.mean([m["inference_time_ms"] for m in items])), 2),
    }


def run_forecasting_pipeline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    test_timestamps: List[str],
    models_config: Optional[Dict[str, Dict[str, Any]]] = None,
    max_plot_points: int = 500,
) -> Dict[str, Any]:
    """
    Trains and compares 6 forecasting models (supports 1-step & multi-step horizons):
    - Classical: KNN (tunes multiple K values & picks best), SVM (tunes multiple kernels & picks best), Decision Tree
    - Ensemble: XGBoost, LightGBM, Random Forest
    """
    if models_config is None:
        models_config = {}

    is_multistep = (y_train.ndim == 2 and y_train.shape[1] > 1)
    horizon_steps = y_train.shape[1] if is_multistep else 1

    leaderboard = []
    model_predictions: Dict[str, List[float]] = {}
    feature_importances: Dict[str, List[Dict[str, Any]]] = {}
    residuals: Dict[str, List[float]] = {}
    knn_tuning: List[Dict[str, Any]] = []
    svm_tuning: List[Dict[str, Any]] = []

    # 1. KNN Multi-K Tuning & Best Selection
    knn_cfg = models_config.get("knn", {})
    k_values = knn_cfg.get("k_values") or [int(knn_cfg.get("n_neighbors", 5))]
    k_values = sorted({max(1, int(k)) for k in k_values})
    knn_weights = knn_cfg.get("weights", "uniform")

    best_knn = None
    best_knn_pred = None
    for k in k_values:
        m, y_p, _ = _fit_and_score(
            "knn", {"n_neighbors": k, "weights": knn_weights},
            X_train, y_train, X_test, y_test, is_multistep
        )
        m.update({"k": k, "label": f"K={k}", "is_best": False})
        knn_tuning.append(m)
        if best_knn is None or m["rmse"] < best_knn["rmse"]:
            best_knn = m
            best_knn_pred = y_p

    best_knn["is_best"] = True
    knn_entry = dict(best_knn)
    knn_entry.update({
        "model_key": "knn",
        "model_name": f"KNN (Best K={best_knn['k']})",
        "category": "classical",
    })
    leaderboard.append(knn_entry)
    y_test_1d = y_test[:, 0] if is_multistep else y_test
    best_knn_1d = best_knn_pred[:, 0] if is_multistep else best_knn_pred
    model_predictions["knn"] = [round(float(v), 3) for v in best_knn_1d]
    residuals["knn"] = [round(float(y_test_1d[i] - best_knn_1d[i]), 3) for i in range(len(y_test_1d))]

    # 2. SVM Multi-Kernel Tuning & Best Selection
    svm_cfg = models_config.get("svm", {})
    kernels = svm_cfg.get("kernels") or [svm_cfg.get("kernel", "rbf")]
    svm_c = float(svm_cfg.get("C", 1.0))

    best_svm = None
    best_svm_pred = None
    for kern in kernels:
        m, y_p, _ = _fit_and_score(
            "svm", {"kernel": kern, "C": svm_c},
            X_train, y_train, X_test, y_test, is_multistep
        )
        m.update({"kernel": kern, "label": kern.upper(), "is_best": False})
        svm_tuning.append(m)
        if best_svm is None or m["rmse"] < best_svm["rmse"]:
            best_svm = m
            best_svm_pred = y_p

    best_svm["is_best"] = True
    svm_entry = dict(best_svm)
    svm_entry.update({
        "model_key": "svm",
        "model_name": f"SVM ({best_svm['kernel'].upper()})",
        "category": "classical",
    })
    leaderboard.append(svm_entry)
    best_svm_1d = best_svm_pred[:, 0] if is_multistep else best_svm_pred
    model_predictions["svm"] = [round(float(v), 3) for v in best_svm_1d]
    residuals["svm"] = [round(float(y_test_1d[i] - best_svm_1d[i]), 3) for i in range(len(y_test_1d))]

    # 3. Remaining Models: Decision Tree (Classical) + XGBoost, LightGBM, Random Forest (Ensemble)
    for model_key in ("dtree", "xgboost", "lightgbm", "rf"):
        params = models_config.get(model_key, {})
        metrics, y_pred, reg = _fit_and_score(
            model_key, params, X_train, y_train, X_test, y_test, is_multistep
        )
        metrics.update({
            "model_key": model_key,
            "model_name": MODEL_NAMES[model_key],
            "category": MODEL_CATEGORIES[model_key],
        })
        leaderboard.append(metrics)

        fi = _extract_feature_importances(reg, feature_names)
        if fi:
            feature_importances[model_key] = fi

        pred_1d = y_pred[:, 0] if is_multistep else y_pred
        model_predictions[model_key] = [round(float(v), 3) for v in pred_1d]
        residuals[model_key] = [round(float(y_test_1d[i] - pred_1d[i]), 3) for i in range(len(y_test_1d))]

    # Sort leaderboard by RMSE ascending
    leaderboard = sorted(leaderboard, key=lambda x: x["rmse"])

    # Family comparison: Classical vs Ensemble
    classical_items = [m for m in leaderboard if m["category"] == "classical"]
    ensemble_items = [m for m in leaderboard if m["category"] == "ensemble"]
    classical_summary = _summarize_family(classical_items)
    ensemble_summary = _summarize_family(ensemble_items)

    winner = "ensemble" if ensemble_summary["best_rmse"] <= classical_summary["best_rmse"] else "classical"
    loser_best = max(classical_summary["best_rmse"], ensemble_summary["best_rmse"])
    winner_best = min(classical_summary["best_rmse"], ensemble_summary["best_rmse"])
    improvement_pct = round(((loser_best - winner_best) / loser_best) * 100.0, 2) if loser_best > 0 else 0.0

    family_comparison = {
        "classical": classical_summary,
        "ensemble": ensemble_summary,
        "winner": winner,
        "rmse_improvement_pct": improvement_pct,
    }

    # Downsample points for test chart plotting
    n_test = len(y_test_1d)
    step = max(1, n_test // max_plot_points)
    plot_indices = list(range(0, n_test, step))

    chart_timestamps = [test_timestamps[i] for i in plot_indices]
    chart_actuals = [round(float(y_test_1d[i]), 3) for i in plot_indices]
    chart_predictions = {
        k: [model_predictions[k][i] for i in plot_indices] for k in model_predictions
    }
    chart_residuals = {
        k: [residuals[k][i] for i in plot_indices] for k in residuals
    }

    return {
        "leaderboard": leaderboard,
        "family_comparison": family_comparison,
        "knn_tuning": knn_tuning,
        "svm_tuning": svm_tuning,
        "horizon_steps": horizon_steps,
        "feature_importances": feature_importances,
        "chart_data": {
            "timestamps": chart_timestamps,
            "actuals": chart_actuals,
            "predictions": chart_predictions,
            "residuals": chart_residuals,
        },
        "test_sample_count": n_test,
        "train_sample_count": len(X_train),
    }
