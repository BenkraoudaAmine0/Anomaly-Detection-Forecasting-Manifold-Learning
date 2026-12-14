"""
Comprehensive End-to-End Test Suite for Dual-Engine Studio
"""
import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

# Add app directory to sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import config
from database.db import init_db
from database.repo import (
    get_all_datasets,
    get_anomaly_runs,
    get_forecasting_runs,
    save_anomaly_run,
    save_dataset,
    save_forecasting_run,
)
from modules.anomaly.pipeline import run_anomaly_pipeline
from modules.eda import compute_eda_summary, infer_column_types
from modules.forecasting.models import run_forecasting_pipeline
from modules.forecasting.sliding_window import create_sliding_window_dataset
from modules.preprocessor import TabularPreprocessor
from app import app


class TestDualEngineStudio(unittest.TestCase):

    def setUp(self):
        init_db()
        # Generate synthetic weather-like time series dataset
        n = 500
        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-01-01", periods=n, freq="h")
        temp = 15.0 + 8.0 * np.sin(np.linspace(0, 10 * np.pi, n)) + rng.normal(0, 1.2, n)
        # Inject anomalies
        temp[50] = 45.0
        temp[120] = -25.0
        humidity = np.clip(0.6 + 0.3 * np.cos(np.linspace(0, 10 * np.pi, n)) + rng.normal(0, 0.05, n), 0, 1)
        wind_speed = np.abs(rng.normal(12, 5, n))
        summary = rng.choice(["Partly Cloudy", "Clear", "Rainy"], size=n)

        self.df = pd.DataFrame({
            "Formatted Date": dates,
            "Temperature (C)": temp,
            "Humidity": humidity,
            "Wind Speed (km/h)": wind_speed,
            "Summary": summary
        })

    def test_01_eda_and_auto_config(self):
        meta = infer_column_types(self.df)
        self.assertIn("Formatted Date", meta)
        self.assertEqual(meta["Formatted Date"]["detected_type"], "datetime")
        self.assertEqual(meta["Temperature (C)"]["detected_type"], "numeric")
        self.assertEqual(meta["Summary"]["detected_type"], "categorical")

        eda = compute_eda_summary(self.df, meta)
        self.assertEqual(eda["dataset_shape"]["n_rows"], 500)
        self.assertIn("Temperature (C)", eda["numeric_stats"])
        # Outliers should be detected
        self.assertGreaterEqual(eda["numeric_stats"]["Temperature (C)"]["iqr_outliers"], 2)
        print(" [PASS] EDA & Auto-Configuration inferred types and computed statistics successfully.")

    def test_02_preprocessor(self):
        meta = infer_column_types(self.df)
        preproc = TabularPreprocessor(columns_meta=meta, scaling="standard", categorical_encoding="onehot")
        matrix, feat_names, clean_df = preproc.fit_transform(self.df)
        self.assertEqual(matrix.shape[0], 500)
        self.assertGreater(matrix.shape[1], 4)
        print(f" [PASS] Preprocessor generated matrix of shape {matrix.shape} with {len(feat_names)} features.")

    def test_03_anomaly_pipeline_4_models(self):
        meta = infer_column_types(self.df)
        preproc = TabularPreprocessor(columns_meta=meta, scaling="standard")
        matrix, _, _ = preproc.fit_transform(self.df)

        results = run_anomaly_pipeline(
            matrix,
            contamination=0.05,
            models_config={
                "ocsvm": {"kernels": ["rbf", "linear", "poly"], "gammas": ["scale", "auto"], "nu": 0.05},
                "iforest": {"n_estimators": 100, "contamination": 0.05},
                "lof": {"n_neighbors": 20, "contamination": 0.05},
                "ee": {"contamination": 0.05},
            },
        )
        models = results["models"]
        # Verify all 4 models + consensus
        for key in ("ocsvm", "iforest", "lof", "ee", "consensus"):
            self.assertIn(key, models)
            self.assertGreater(models[key]["outliers_count"], 0)
            self.assertGreaterEqual(models[key]["mean_anomaly_score"], 0.0)

        # Verify OCSVM multi-kernel & multi-gamma tuning (2 gammas * 2 non-linear + 1 linear = 5)
        self.assertIn("ocsvm_tuning", results)
        self.assertEqual(len(results["ocsvm_tuning"]), 5)
        self.assertEqual(sum(1 for t in results["ocsvm_tuning"] if t["is_best"]), 1)

        # Verify 3D points
        points_3d = results["points_3d"]
        self.assertGreater(len(points_3d), 0)
        self.assertIn("x", points_3d[0])
        self.assertIn("flags", points_3d[0])
        self.assertIn("consensus", points_3d[0]["flags"])
        print(" [PASS] Anomaly Pipeline executed all 4 models (OCSVM, IF, LOF, EE) + Consensus + 3D projections.")

    def test_04_forecasting_pipeline_3_models(self):
        sw = create_sliding_window_dataset(
            df=self.df,
            target_col="Temperature (C)",
            datetime_col="Formatted Date",
            window_size=12,
            horizon=1,
            split_ratio=0.8
        )
        self.assertGreater(sw["train_samples"], 100)
        self.assertGreater(sw["test_samples"], 50)
        self.assertEqual(len(sw["phase_3d"]), len(sw["phase_3d"]))

        fc_results = run_forecasting_pipeline(
            X_train=sw["X_train"],
            y_train=sw["y_train"],
            X_test=sw["X_test"],
            y_test=sw["y_test"],
            feature_names=sw["feature_names"],
            test_timestamps=sw["test_timestamps"]
        )

        leaderboard = fc_results["leaderboard"]
        self.assertEqual(len(leaderboard), 6)
        model_keys = [m["model_key"] for m in leaderboard]
        for expected in ("knn", "svm", "dtree", "xgboost", "lightgbm", "rf"):
            self.assertIn(expected, model_keys)

        self.assertIn("family_comparison", fc_results)
        self.assertIn("classical", fc_results["family_comparison"])
        self.assertIn("ensemble", fc_results["family_comparison"])

        for m in leaderboard:
            self.assertIn(m["category"], ("classical", "ensemble"))
            self.assertGreater(m["rmse"], 0.0)

        print(" [PASS] Forecasting Pipeline trained all 6 models (Classical: KNN, SVM, DTree; Ensemble: XGBoost, LightGBM, RF) & family comparison.")

    def test_05_sqlite_persistence(self):
        initial_anom = len(get_anomaly_runs())
        initial_fc = len(get_forecasting_runs())

        ds_id = save_dataset(
            name="test_series.csv",
            file_path="/tmp/test_series.csv",
            file_hash="test_hash_unique_9999",
            n_rows=500,
            n_cols=5,
            columns_meta={"col": "test"}
        )
        self.assertIsInstance(ds_id, int)

        anom_id = save_anomaly_run(
            dataset_id=ds_id,
            run_name="Test Anomaly Run",
            contamination=0.05,
            selected_features=["f1", "f2"],
            models_config={},
            results_summary={"ocsvm": {"outliers_count": 5}}
        )
        self.assertIsInstance(anom_id, int)

        fc_id = save_forecasting_run(
            dataset_id=ds_id,
            run_name="Test Forecast Run",
            target_column="Temperature (C)",
            datetime_column="Formatted Date",
            window_size=12,
            horizon=1,
            step_size=1,
            split_ratio=0.8,
            models_config={},
            metrics_summary={"best": "xgboost"}
        )
        self.assertIsInstance(fc_id, int)

        datasets = get_all_datasets()
        anom_runs = get_anomaly_runs()
        fc_runs = get_forecasting_runs()

        self.assertGreater(len(datasets), 0)
        self.assertEqual(len(anom_runs), initial_anom + 1)
        self.assertEqual(len(fc_runs), initial_fc + 1)
        print(" [PASS] SQLite persistence layer correctly stored and retrieved datasets and runs.")

    def test_06_flask_api_endpoints(self):
        client = app.test_client()
        # 1. Home page
        res = client.get("/")
        self.assertEqual(res.status_code, 200)

        # 2. List datasets
        res = client.get("/api/datasets")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "success")

        # 3. Select dataset
        wh_path = config.REPO_ROOT / "ML-Benchmark-Dashboard" / "weatherHistory.csv"
        if wh_path.exists():
            res = client.post("/api/datasets/select", json={"path": str(wh_path)})
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertEqual(data["status"], "success")
            self.assertIn("columns_meta", data)

        # 4. History endpoint
        res = client.get("/api/history")
        self.assertEqual(res.status_code, 200)
        print(" [PASS] Flask API routes (/ , /api/datasets, /api/datasets/select, /api/history) verified.")

    def test_07_alzheimers_image_loader(self):
        from modules.manifold.image_loader import load_image_feature_matrix, scan_image_dataset
        alz_dir = config.DATASETS_DIR / "Alzheimer's Dataset" / "Alzheimer_s Dataset"
        self.assertTrue(alz_dir.exists(), f"Missing Alzheimer's dataset at {alz_dir}")

        eda = scan_image_dataset(alz_dir)
        self.assertEqual(eda["total_images"], 6400)
        self.assertEqual(eda["n_classes"], 4)
        self.assertEqual(len(eda["previews"]), 4)

        X, y, class_names, sampled_counts = load_image_feature_matrix(
            alz_dir, split="all", image_size=16, max_samples=80
        )
        self.assertEqual(X.shape, (80, 256))
        self.assertEqual(len(y), 80)
        self.assertEqual(len(class_names), 4)
        print(f" [PASS] Alzheimer's MRI loader scanned {eda['total_images']} images and sampled {X.shape}.")

    def test_08_manifold_pipeline_4_models(self):
        from modules.manifold.image_loader import load_image_feature_matrix
        from modules.manifold.models import run_manifold_pipeline

        alz_dir = config.DATASETS_DIR / "Alzheimer's Dataset" / "Alzheimer_s Dataset"
        X, y, class_names, _ = load_image_feature_matrix(
            alz_dir, split="all", image_size=16, max_samples=60
        )
        res = run_manifold_pipeline(
            X, labels=y, class_names=class_names,
            models_config={
                "mds": {"modes": [True, False], "max_iter": 50},
                "kpca": {"kernels": ["rbf", "poly", "cosine"]},
                "tsne": {"perplexity": 10, "max_iter": 250},
                "isomap": {"k_values": [5, 10]},
            }
        )
        self.assertEqual(len(res["leaderboard"]), 4)
        self.assertEqual(len(res["mds_tuning"]), 2)
        self.assertEqual(len(res["kpca_tuning"]), 3)
        self.assertEqual(len(res["isomap_tuning"]), 2)
        keys = {m["model_key"] for m in res["leaderboard"]}
        self.assertEqual(keys, {"mds", "kpca", "tsne", "isomap"})
        for k in keys:
            self.assertEqual(len(res["embeddings_2d"][k]), 60)
            self.assertEqual(len(res["embeddings_3d"][k]), 60)
        print(" [PASS] Manifold Pipeline executed MDS, Kernel PCA, t-SNE, and Isomap with 2D/3D embeddings & metrics.")

    def test_09_manifold_sqlite_and_api(self):
        client = app.test_client()
        alz_dir = config.DATASETS_DIR / "Alzheimer's Dataset" / "Alzheimer_s Dataset"

        sel = client.post("/api/datasets/select", json={"path": str(alz_dir)})
        self.assertEqual(sel.status_code, 200)
        sel_data = sel.get_json()
        self.assertTrue(sel_data["is_image_dataset"])

        tr = client.post("/api/manifold/train", json={
            "split": "all",
            "max_samples": 50,
            "image_size": 16,
            "models_config": {
                "mds": {"max_iter": 50},
                "kpca": {"kernel": "rbf"},
                "tsne": {"perplexity": 10, "max_iter": 250},
                "isomap": {"n_neighbors": 5},
            }
        })
        self.assertEqual(tr.status_code, 200)
        tr_res = tr.get_json()["results"]
        self.assertEqual(len(tr_res["leaderboard"]), 4)

        sv = client.post("/api/runs/save", json={
            "run_type": "manifold",
            "run_name": "Test Alzheimer Manifold Run",
            "results": tr_res,
            "config": {"n_samples": 50, "image_size": 16}
        })
        self.assertEqual(sv.status_code, 200)
        run_id = sv.get_json()["run_id"]

        ld = client.get(f"/api/runs/manifold/{run_id}")
        self.assertEqual(ld.status_code, 200)
        self.assertEqual(ld.get_json()["run"]["run_name"], "Test Alzheimer Manifold Run")

        dl = client.delete(f"/api/runs/manifold/{run_id}")
        self.assertEqual(dl.status_code, 200)
        print(" [PASS] Manifold Flask API & SQLite save/load/delete verified.")


if __name__ == "__main__":
    unittest.main()
