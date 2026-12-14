"""
Flask Web Application & REST API
Dual-Engine Anomaly Detection & Time Series Forecasting Studio
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from flask import Flask, jsonify, render_template, request, send_from_directory
import numpy as np
import pandas as pd
from werkzeug.utils import secure_filename

import config
from database.db import init_db
from database.repo import (
    clear_all_runs,
    delete_run,
    get_all_datasets,
    get_all_saved_runs,
    get_anomaly_run_by_id,
    get_anomaly_runs,
    get_dataset_by_id,
    get_forecasting_run_by_id,
    get_forecasting_runs,
    get_manifold_run_by_id,
    save_anomaly_run,
    save_dataset,
    save_forecasting_run,
    save_manifold_run,
)
from modules.anomaly.pipeline import run_anomaly_pipeline
from modules.eda import compute_eda_summary, infer_column_types
from modules.forecasting.models import run_forecasting_pipeline
from modules.forecasting.sliding_window import create_sliding_window_dataset
from modules.manifold.image_loader import load_image_feature_matrix, scan_image_dataset
from modules.manifold.models import run_manifold_pipeline
from modules.preprocessor import TabularPreprocessor

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 250 * 1024 * 1024  # 250MB limit

# Ensure database is initialized
init_db()

# In-memory session cache for fast access to active dataset
_ACTIVE_DATASET: Dict[str, Any] = {
    "df": None,
    "name": "weatherHistory.csv",
    "file_path": None,
    "columns_meta": None,
    "eda_summary": None,
    "dataset_id": None,
    "is_image_dataset": False,
    "image_eda": None
}


def load_dataframe_safely(file_path: Path) -> pd.DataFrame:
    """Loads CSV, Excel, or Parquet file into a Pandas DataFrame."""
    suffix = file_path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(file_path)
    elif suffix == ".parquet":
        return pd.read_parquet(file_path)
    else:
        # Default CSV / TSV with automatic delimiter detection
        try:
            return pd.read_csv(file_path, sep=None, engine="python")
        except Exception:
            return pd.read_csv(file_path)


def index_sample_datasets() -> List[Dict[str, Any]]:
    """Discovers available CSV and Image datasets in the repository."""
    samples = []
    # 0. Check Alzheimer's MRI Image Dataset
    alz_dir = config.DATASETS_DIR / "Alzheimer's Dataset" / "Alzheimer_s Dataset"
    if alz_dir.exists() and alz_dir.is_dir():
        samples.append({
            "name": "Alzheimer's MRI Dataset (6,400 images · 4 classes)",
            "path": str(alz_dir),
            "size_mb": 34.0,
            "is_sample": True,
            "is_image_dataset": True
        })

    # 1. Check Datasets/weather-dataset
    wh = config.REPO_ROOT / "ML-Benchmark-Dashboard" / "weatherHistory.csv"
    if not wh.exists():
        wh = config.DATASETS_DIR / "weather-dataset" / "weatherHistory.csv"
    if wh.exists():
        samples.append({
            "name": "weatherHistory.csv",
            "path": str(wh),
            "size_mb": round(wh.stat().st_size / (1024 * 1024), 2),
            "is_sample": True
        })

    # 2. Check alcohol dataset
    alc = config.DATASETS_DIR / "alcohol" / "alcohol" / "alcohol.csv"
    if alc.exists():
        samples.append({
            "name": "alcohol.csv",
            "path": str(alc),
            "size_mb": round(alc.stat().st_size / (1024 * 1024), 2),
            "is_sample": True
        })

    # 3. Search other datasets
    for p in config.DATASETS_DIR.glob("**/*.csv"):
        if "weatherHistory" in p.name or "alcohol" in p.name:
            continue
        if p.is_file() and p.stat().st_size < 50 * 1024 * 1024:
            samples.append({
                "name": p.name,
                "path": str(p),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "is_sample": True
            })
        if len(samples) >= 8:
            break

    return samples


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/datasets", methods=["GET"])
def list_datasets():
    """Returns sample datasets and previously uploaded datasets."""
    samples = index_sample_datasets()
    db_datasets = get_all_datasets()
    return jsonify({
        "status": "success",
        "samples": samples,
        "saved": db_datasets,
        "active_dataset": {
            "name": _ACTIVE_DATASET["name"],
            "dataset_id": _ACTIVE_DATASET["dataset_id"],
            "is_loaded": _ACTIVE_DATASET["df"] is not None
        }
    })


@app.route("/api/datasets/select", methods=["POST"])
def select_dataset():
    """Loads a selected dataset by path or id, infers column types, and computes EDA."""
    data = request.get_json() or {}
    path_str = data.get("path")
    dataset_id = data.get("id")

    file_path = None
    name = "Dataset"

    if dataset_id:
        record = get_dataset_by_id(int(dataset_id))
        if record:
            file_path = Path(record["file_path"])
            name = record["name"]
    elif path_str:
        file_path = Path(path_str)
        name = file_path.name
    else:
        # Default to weatherHistory if available
        wh = config.REPO_ROOT / "ML-Benchmark-Dashboard" / "weatherHistory.csv"
        if wh.exists():
            file_path = wh
            name = "weatherHistory.csv"

    if not file_path or not file_path.exists():
        return jsonify({"status": "error", "message": f"Dataset file not found: {file_path}"}), 404

    try:
        # Handle Image Folder Dataset (e.g. Alzheimer's MRI Dataset)
        if file_path.is_dir():
            img_eda = scan_image_dataset(file_path)
            f_hash = hashlib.sha256(str(file_path).encode("utf-8")).hexdigest()[:16]
            ds_name = "Alzheimer's MRI Dataset" if "Alzheimer" in str(file_path) else file_path.name
            db_id = save_dataset(
                name=ds_name,
                file_path=str(file_path),
                file_hash=f_hash,
                n_rows=img_eda["total_images"],
                n_cols=img_eda["n_classes"],
                columns_meta={"is_image_dataset": True, "classes": img_eda["classes"]}
            )
            _ACTIVE_DATASET.update({
                "df": None,
                "name": ds_name,
                "file_path": str(file_path),
                "columns_meta": {},
                "eda_summary": None,
                "dataset_id": db_id,
                "is_image_dataset": True,
                "image_eda": img_eda
            })
            return jsonify({
                "status": "success",
                "is_image_dataset": True,
                "dataset_id": db_id,
                "name": ds_name,
                "image_eda": img_eda
            })

        df = load_dataframe_safely(file_path)
        # Limit rows for fast interactive response if dataset is extremely large
        if len(df) > 100000:
            df = df.iloc[:100000]

        file_bytes = file_path.read_bytes()[:100000]
        file_hash = hashlib.sha256(file_bytes).hexdigest()[:16]

        columns_meta = infer_column_types(df)
        eda_summary = compute_eda_summary(df, columns_meta)

        db_id = save_dataset(
            name=name,
            file_path=str(file_path),
            file_hash=file_hash,
            n_rows=len(df),
            n_cols=len(df.columns),
            columns_meta=columns_meta
        )

        _ACTIVE_DATASET["df"] = df
        _ACTIVE_DATASET["name"] = name
        _ACTIVE_DATASET["file_path"] = str(file_path)
        _ACTIVE_DATASET["columns_meta"] = columns_meta
        _ACTIVE_DATASET["eda_summary"] = eda_summary
        _ACTIVE_DATASET["dataset_id"] = db_id
        _ACTIVE_DATASET["is_image_dataset"] = False
        _ACTIVE_DATASET["image_eda"] = None

        return jsonify({
            "status": "success",
            "dataset_id": db_id,
            "name": name,
            "shape": {"n_rows": len(df), "n_cols": len(df.columns)},
            "columns_meta": columns_meta,
            "eda_summary": eda_summary
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/datasets/upload", methods=["POST"])
def upload_dataset():
    """Handles dataset file upload."""
    if "file" not in request.files:
        return jsonify({"status": "error", "message": "No file part in the request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"status": "error", "message": "No file selected"}), 400

    filename = secure_filename(file.filename)
    save_path = config.UPLOADS_DIR / filename

    try:
        file.save(str(save_path))
        df = load_dataframe_safely(save_path)

        file_bytes = save_path.read_bytes()[:100000]
        file_hash = hashlib.sha256(file_bytes).hexdigest()[:16]

        columns_meta = infer_column_types(df)
        eda_summary = compute_eda_summary(df, columns_meta)

        db_id = save_dataset(
            name=filename,
            file_path=str(save_path),
            file_hash=file_hash,
            n_rows=len(df),
            n_cols=len(df.columns),
            columns_meta=columns_meta
        )

        _ACTIVE_DATASET["df"] = df
        _ACTIVE_DATASET["name"] = filename
        _ACTIVE_DATASET["file_path"] = str(save_path)
        _ACTIVE_DATASET["columns_meta"] = columns_meta
        _ACTIVE_DATASET["eda_summary"] = eda_summary
        _ACTIVE_DATASET["dataset_id"] = db_id

        return jsonify({
            "status": "success",
            "dataset_id": db_id,
            "name": filename,
            "shape": {"n_rows": len(df), "n_cols": len(df.columns)},
            "columns_meta": columns_meta,
            "eda_summary": eda_summary
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/eda/recalculate", methods=["POST"])
def recalculate_eda():
    """Recalculates EDA summary with updated user column overrides."""
    if _ACTIVE_DATASET["df"] is None:
        return jsonify({"status": "error", "message": "No dataset currently active"}), 400

    data = request.get_json() or {}
    updated_meta = data.get("columns_meta", _ACTIVE_DATASET["columns_meta"])

    try:
        df = _ACTIVE_DATASET["df"]
        eda_summary = compute_eda_summary(df, updated_meta)
        _ACTIVE_DATASET["columns_meta"] = updated_meta
        _ACTIVE_DATASET["eda_summary"] = eda_summary

        return jsonify({
            "status": "success",
            "columns_meta": updated_meta,
            "eda_summary": eda_summary
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/preprocess/preview", methods=["POST"])
def preview_preprocessing():
    """Previews preprocessed matrix shape and columns."""
    if _ACTIVE_DATASET["df"] is None:
        return jsonify({"status": "error", "message": "No dataset active"}), 400

    data = request.get_json() or {}
    columns_meta = data.get("columns_meta", _ACTIVE_DATASET["columns_meta"])
    num_impute = data.get("numeric_imputation", "knn")
    knn_k = int(data.get("knn_neighbors", 5))
    cat_impute = data.get("categorical_imputation", "mode")
    scaling = data.get("scaling", "standard")
    encoding = data.get("categorical_encoding", "onehot")

    try:
        preprocessor = TabularPreprocessor(
            columns_meta=columns_meta,
            numeric_imputation=num_impute,
            knn_neighbors=knn_k,
            categorical_imputation=cat_impute,
            scaling=scaling,
            categorical_encoding=encoding
        )
        matrix, feat_names, clean_df = preprocessor.fit_transform(_ACTIVE_DATASET["df"])

        sample_preview = []
        for i in range(min(5, len(clean_df))):
            sample_preview.append({
                col: (round(float(clean_df[col].iloc[i]), 3) if pd.api.types.is_numeric_dtype(clean_df[col]) else str(clean_df[col].iloc[i]))
                for col in clean_df.columns[:10]
            })

        return jsonify({
            "status": "success",
            "matrix_shape": list(matrix.shape),
            "feature_names": feat_names,
            "sample_preview": sample_preview
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/api/anomaly/train", methods=["POST"])
def train_anomaly():
    """Trains and benchmarks the 4 Anomaly Detection models."""
    if _ACTIVE_DATASET["df"] is None:
        return jsonify({"status": "error", "message": "No dataset active"}), 400

    data = request.get_json() or {}
    columns_meta = data.get("columns_meta", _ACTIVE_DATASET["columns_meta"])
    contamination = float(data.get("contamination", 0.05))
    models_config = data.get("models_config", {})
    scaling = data.get("scaling", "standard")
    knn_k = int(data.get("knn_neighbors", 5))

    try:
        # 1. Preprocess
        preprocessor = TabularPreprocessor(
            columns_meta=columns_meta,
            numeric_imputation="knn",
            knn_neighbors=knn_k,
            scaling=scaling
        )
        matrix, feat_names, _ = preprocessor.fit_transform(_ACTIVE_DATASET["df"])

        # 2. Run pipeline
        results = run_anomaly_pipeline(
            X=matrix,
            contamination=contamination,
            models_config=models_config
        )

        return jsonify({
            "status": "success",
            "results": results
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/forecasting/train", methods=["POST"])
def train_forecasting():
    """Generates sliding window and trains XGBoost, LightGBM, and Random Forest."""
    if _ACTIVE_DATASET["df"] is None:
        return jsonify({"status": "error", "message": "No dataset active"}), 400

    data = request.get_json() or {}
    target_col = data.get("target_column")
    datetime_col = data.get("datetime_column")
    raw_windows = data.get("window_sizes")
    if raw_windows and isinstance(raw_windows, list):
        window_sizes = sorted({max(2, int(w)) for w in raw_windows})
    else:
        window_sizes = [max(2, int(data.get("window_size", 12)))]

    raw_horizons = data.get("horizons")
    if raw_horizons and isinstance(raw_horizons, list):
        horizons = sorted({max(1, int(h)) for h in raw_horizons})
    else:
        horizons = [max(1, int(data.get("horizon", 1)))]
    step_size = int(data.get("step_size", 1))
    include_rolling = bool(data.get("include_rolling_stats", True))
    split_ratio = float(data.get("split_ratio", 0.8))
    forecast_mode = data.get("forecast_mode", "multivariate")
    models_config = data.get("models_config", {})

    if not target_col:
        return jsonify({"status": "error", "message": "Please specify a target column for forecasting."}), 400

    try:
        results_by_config: Dict[str, Any] = {}
        results_by_horizon: Dict[str, Any] = {}
        phase_3d = None
        last_sw_meta: Dict[str, Any] = {}

        for w in window_sizes:
            for h in horizons:
                sw_data = create_sliding_window_dataset(
                    df=_ACTIVE_DATASET["df"],
                    target_col=target_col,
                    datetime_col=datetime_col,
                    window_size=w,
                    horizon=h,
                    step_size=step_size,
                    include_rolling_stats=include_rolling,
                    split_ratio=split_ratio,
                    forecast_mode=forecast_mode
                )
                if phase_3d is None:
                    phase_3d = sw_data["phase_3d"]

                h_results = run_forecasting_pipeline(
                    X_train=sw_data["X_train"],
                    y_train=sw_data["y_train"],
                    X_test=sw_data["X_test"],
                    y_test=sw_data["y_test"],
                    feature_names=sw_data["feature_names"],
                    test_timestamps=sw_data["test_timestamps"],
                    models_config=models_config
                )
                h_results["sliding_window_meta"] = {
                    "window_size": w,
                    "horizon": h,
                    "train_samples": sw_data["train_samples"],
                    "test_samples": sw_data["test_samples"],
                    "feature_count": len(sw_data["feature_names"]),
                    "target_column": target_col
                }
                results_by_config[f"{w}_{h}"] = h_results
                if w == window_sizes[0]:
                    results_by_horizon[str(h)] = h_results
                last_sw_meta = h_results["sliding_window_meta"]

        default_w = window_sizes[0]
        default_h = horizons[0]
        payload = {
            "window_sizes": window_sizes,
            "horizons": horizons,
            "default_window": default_w,
            "default_horizon": default_h,
            "results_by_config": results_by_config,
            "results_by_horizon": results_by_horizon,
            "phase_3d": phase_3d,
            "sliding_window_meta": {
                **last_sw_meta,
                "window_sizes": window_sizes,
                "horizons": horizons,
                "window_size": default_w,
                "target_column": target_col
            }
        }

        return jsonify({
            "status": "success",
            "results": payload
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/manifold/train", methods=["POST"])
def train_manifold():
    """Runs MDS, Kernel PCA, t-SNE, and Isomap on the active image or tabular dataset."""
    data = request.get_json() or {}
    models_config = data.get("models_config", {})
    max_samples = int(data.get("max_samples", 600))
    image_size = int(data.get("image_size", 32))
    split = data.get("split", "all")

    try:
        if _ACTIVE_DATASET.get("is_image_dataset") and _ACTIVE_DATASET.get("file_path"):
            X, labels, class_names, sampled_counts = load_image_feature_matrix(
                dataset_dir=Path(_ACTIVE_DATASET["file_path"]),
                split=split,
                image_size=image_size,
                max_samples=max_samples,
            )
            results = run_manifold_pipeline(
                X=X,
                labels=labels,
                class_names=class_names,
                models_config=models_config,
                max_points=max_samples,
            )
            results["is_image_dataset"] = True
            results["image_size"] = image_size
            results["sampled_counts"] = sampled_counts
            if _ACTIVE_DATASET.get("image_eda"):
                results["previews"] = _ACTIVE_DATASET["image_eda"].get("previews", {})
                results["class_counts"] = _ACTIVE_DATASET["image_eda"].get("class_counts", {})
        elif _ACTIVE_DATASET.get("df") is not None:
            columns_meta = data.get("columns_meta", _ACTIVE_DATASET["columns_meta"])
            preprocessor = TabularPreprocessor(
                columns_meta=columns_meta,
                scaling=data.get("scaling", "standard"),
            )
            matrix, _, _ = preprocessor.fit_transform(_ACTIVE_DATASET["df"])
            results = run_manifold_pipeline(
                X=matrix,
                labels=None,
                class_names=None,
                models_config=models_config,
                max_points=min(max_samples, 1000),
            )
            results["is_image_dataset"] = False
        else:
            return jsonify({"status": "error", "message": "No dataset currently active."}), 400

        return jsonify({
            "status": "success",
            "results": results,
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/history", methods=["GET"])
def get_history():
    """Returns past runs from SQLite."""
    anomaly_history = get_anomaly_runs()
    forecasting_history = get_forecasting_runs()
    all_saved = get_all_saved_runs()
    return jsonify({
        "status": "success",
        "anomaly_runs": anomaly_history,
        "forecasting_runs": forecasting_history,
        "all_saved_runs": all_saved
    })


@app.route("/api/runs/all", methods=["GET"])
def api_get_all_runs():
    """Returns all saved runs for the home page load section."""
    all_runs = get_all_saved_runs()
    return jsonify({
        "status": "success",
        "runs": all_runs
    })


@app.route("/api/runs/save", methods=["POST"])
def api_save_run():
    """Explicitly saves current active run to SQLite database."""
    data = request.get_json() or {}
    run_type = data.get("run_type")
    run_name = data.get("run_name") or f"Saved {run_type.capitalize()} Run"
    results = data.get("results") or {}
    cfg = data.get("config") or {}

    dataset_id = _ACTIVE_DATASET.get("dataset_id") or data.get("dataset_id")
    if not dataset_id:
        all_ds = get_all_datasets()
        if all_ds:
            dataset_id = all_ds[0]["id"]
        else:
            return jsonify({"status": "error", "message": "No dataset registered yet"}), 400

    try:
        if run_type == "anomaly":
            run_id = save_anomaly_run(
                dataset_id=dataset_id,
                run_name=run_name,
                contamination=float(cfg.get("contamination", 0.05)),
                selected_features=cfg.get("selected_features", []),
                models_config=cfg.get("models_config", {}),
                results_summary=results.get("models", {}),
                predictions=results
            )
        elif run_type == "forecasting":
            run_id = save_forecasting_run(
                dataset_id=dataset_id,
                run_name=run_name,
                target_column=cfg.get("target_column", "Target"),
                datetime_column=cfg.get("datetime_column"),
                window_size=int(cfg.get("window_size", 12)),
                horizon=int(cfg.get("horizon", 1)),
                step_size=int(cfg.get("step_size", 1)),
                split_ratio=float(cfg.get("split_ratio", 0.8)),
                models_config=cfg.get("models_config", {}),
                metrics_summary={"leaderboard": results.get("leaderboard", [])},
                predictions=results
            )
        elif run_type == "manifold":
            run_id = save_manifold_run(
                dataset_id=dataset_id,
                run_name=run_name,
                n_samples=int(cfg.get("n_samples", results.get("n_samples", 600))),
                image_size=cfg.get("image_size", results.get("image_size")),
                models_config=cfg.get("models_config", {}),
                metrics_summary={"leaderboard": results.get("leaderboard", [])},
                predictions=results
            )
        else:
            return jsonify({"status": "error", "message": f"Unknown run type: {run_type}"}), 400

        return jsonify({
            "status": "success",
            "run_id": run_id,
            "run_name": run_name,
            "message": f"Run '{run_name}' sauvegardé avec succès dans SQLite (#ID {run_id})!"
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/runs/<run_type>/<int:run_id>", methods=["GET"])
def api_load_run(run_type: str, run_id: int):
    """Loads a full saved run with predictions and chart data from SQLite."""
    try:
        if run_type == "anomaly":
            record = get_anomaly_run_by_id(run_id)
        elif run_type == "forecasting":
            record = get_forecasting_run_by_id(run_id)
        elif run_type == "manifold":
            record = get_manifold_run_by_id(run_id)
        else:
            return jsonify({"status": "error", "message": f"Unknown run type: {run_type}"}), 400

        if not record:
            return jsonify({"status": "error", "message": f"Run #{run_id} not found"}), 404

        return jsonify({
            "status": "success",
            "run": record
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/runs/<run_type>/<int:run_id>", methods=["DELETE"])
def api_delete_run(run_type: str, run_id: int):
    """Deletes a specific saved run from SQLite."""
    try:
        deleted = delete_run(run_type, run_id)
        if not deleted:
            return jsonify({"status": "error", "message": f"Run #{run_id} not found"}), 404
        return jsonify({
            "status": "success",
            "message": f"Run #{run_id} supprimé avec succès."
        })
    except ValueError as e:
        return jsonify({"status": "error", "message": str(e)}), 400
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/runs/clear", methods=["DELETE"])
def api_clear_runs():
    """Deletes all saved runs from SQLite."""
    try:
        count = clear_all_runs()
        return jsonify({
            "status": "success",
            "deleted_count": count,
            "message": f"{count} expérience(s) supprimée(s)."
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == "__main__":
    # Ensure default dataset is loaded on start if present
    wh_path = config.REPO_ROOT / "ML-Benchmark-Dashboard" / "weatherHistory.csv"
    if wh_path.exists():
        try:
            initial_df = load_dataframe_safely(wh_path).iloc[:100000]
            init_meta = infer_column_types(initial_df)
            init_eda = compute_eda_summary(initial_df, init_meta)
            f_hash = hashlib.sha256(wh_path.read_bytes()[:100000]).hexdigest()[:16]
            init_id = save_dataset("weatherHistory.csv", str(wh_path), f_hash, len(initial_df), len(initial_df.columns), init_meta)
            _ACTIVE_DATASET.update({
                "df": initial_df,
                "name": "weatherHistory.csv",
                "file_path": str(wh_path),
                "columns_meta": init_meta,
                "eda_summary": init_eda,
                "dataset_id": init_id
            })
            print("[INFO] Default dataset 'weatherHistory.csv' loaded successfully.")
        except Exception as e:
            print(f"[WARN] Could not preload weatherHistory: {e}")

    print(f"[*] Starting Dual-Engine Studio on http://{config.HOST}:{config.PORT}")
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
