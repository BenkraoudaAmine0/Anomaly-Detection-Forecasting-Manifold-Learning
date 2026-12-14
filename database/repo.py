"""
Database Repository Operations
"""
import json
from typing import Any, Dict, List, Optional
from database.db import get_db_connection, init_db


def save_dataset(
    name: str,
    file_path: str,
    file_hash: str,
    n_rows: int,
    n_cols: int,
    columns_meta: Dict[str, Any]
) -> int:
    init_db()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO datasets (name, file_path, file_hash, n_rows, n_cols, columns_meta)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_hash) DO UPDATE SET
                name=excluded.name,
                n_rows=excluded.n_rows,
                n_cols=excluded.n_cols,
                columns_meta=excluded.columns_meta
            RETURNING id;
            """,
            (name, file_path, file_hash, n_rows, n_cols, json.dumps(columns_meta))
        )
        row = cur.fetchone()
        conn.commit()
        return row[0]
    finally:
        conn.close()


def get_all_datasets() -> List[Dict[str, Any]]:
    init_db()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT id, name, file_path, file_hash, n_rows, n_cols, columns_meta, created_at FROM datasets ORDER BY id DESC")
        rows = cur.fetchall()
        result = []
        for r in rows:
            result.append({
                "id": r["id"],
                "name": r["name"],
                "file_path": r["file_path"],
                "file_hash": r["file_hash"],
                "n_rows": r["n_rows"],
                "n_cols": r["n_cols"],
                "columns_meta": json.loads(r["columns_meta"]),
                "created_at": r["created_at"]
            })
        return result
    finally:
        conn.close()


def get_dataset_by_id(dataset_id: int) -> Optional[Dict[str, Any]]:
    init_db()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
        row = cur.fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "file_path": row["file_path"],
            "file_hash": row["file_hash"],
            "n_rows": row["n_rows"],
            "n_cols": row["n_cols"],
            "columns_meta": json.loads(row["columns_meta"]),
            "created_at": row["created_at"]
        }
    finally:
        conn.close()


def save_anomaly_run(
    dataset_id: int,
    run_name: str,
    contamination: float,
    selected_features: List[str],
    models_config: Dict[str, Any],
    results_summary: Dict[str, Any],
    predictions: Optional[Dict[str, Any]] = None
) -> int:
    init_db()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO anomaly_runs (
                dataset_id, run_name, contamination, selected_features,
                models_config, results_summary, predictions_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                run_name,
                contamination,
                json.dumps(selected_features),
                json.dumps(models_config),
                json.dumps(results_summary),
                json.dumps(predictions) if predictions else None
            )
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_anomaly_runs(dataset_id: Optional[int] = None) -> List[Dict[str, Any]]:
    init_db()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        if dataset_id:
            cur.execute("SELECT * FROM anomaly_runs WHERE dataset_id = ? ORDER BY id DESC", (dataset_id,))
        else:
            cur.execute("SELECT * FROM anomaly_runs ORDER BY id DESC")
        rows = cur.fetchall()
        return [
            {
                "id": r["id"],
                "dataset_id": r["dataset_id"],
                "run_name": r["run_name"],
                "contamination": r["contamination"],
                "selected_features": json.loads(r["selected_features"]),
                "models_config": json.loads(r["models_config"]),
                "results_summary": json.loads(r["results_summary"]),
                "created_at": r["created_at"]
            }
            for r in rows
        ]
    finally:
        conn.close()


def save_forecasting_run(
    dataset_id: int,
    run_name: str,
    target_column: str,
    datetime_column: Optional[str],
    window_size: int,
    horizon: int,
    step_size: int,
    split_ratio: float,
    models_config: Dict[str, Any],
    metrics_summary: Dict[str, Any],
    predictions: Optional[Dict[str, Any]] = None
) -> int:
    init_db()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO forecasting_runs (
                dataset_id, run_name, target_column, datetime_column,
                window_size, horizon, step_size, split_ratio,
                models_config, metrics_summary, predictions_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                run_name,
                target_column,
                datetime_column,
                window_size,
                horizon,
                step_size,
                split_ratio,
                json.dumps(models_config),
                json.dumps(metrics_summary),
                json.dumps(predictions) if predictions else None
            )
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_forecasting_runs(dataset_id: Optional[int] = None) -> List[Dict[str, Any]]:
    init_db()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        if dataset_id:
            cur.execute("SELECT * FROM forecasting_runs WHERE dataset_id = ? ORDER BY id DESC", (dataset_id,))
        else:
            cur.execute("SELECT * FROM forecasting_runs ORDER BY id DESC")
        rows = cur.fetchall()
        return [
            {
                "id": r["id"],
                "dataset_id": r["dataset_id"],
                "run_name": r["run_name"],
                "target_column": r["target_column"],
                "datetime_column": r["datetime_column"],
                "window_size": r["window_size"],
                "horizon": r["horizon"],
                "step_size": r["step_size"],
                "split_ratio": r["split_ratio"],
                "models_config": json.loads(r["models_config"]),
                "metrics_summary": json.loads(r["metrics_summary"]),
                "created_at": r["created_at"]
            }
            for r in rows
        ]
    finally:
        conn.close()


def get_anomaly_run_by_id(run_id: int) -> Optional[Dict[str, Any]]:
    init_db()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT r.*, d.name as dataset_name FROM anomaly_runs r JOIN datasets d ON r.dataset_id = d.id WHERE r.id = ?", (run_id,))
        row = cur.fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "dataset_id": row["dataset_id"],
            "dataset_name": row["dataset_name"],
            "run_name": row["run_name"],
            "contamination": row["contamination"],
            "selected_features": json.loads(row["selected_features"]),
            "models_config": json.loads(row["models_config"]),
            "results_summary": json.loads(row["results_summary"]),
            "predictions_json": json.loads(row["predictions_json"]) if row["predictions_json"] else None,
            "created_at": row["created_at"],
            "run_type": "anomaly"
        }
    finally:
        conn.close()


def get_forecasting_run_by_id(run_id: int) -> Optional[Dict[str, Any]]:
    init_db()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT r.*, d.name as dataset_name FROM forecasting_runs r JOIN datasets d ON r.dataset_id = d.id WHERE r.id = ?", (run_id,))
        row = cur.fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "dataset_id": row["dataset_id"],
            "dataset_name": row["dataset_name"],
            "run_name": row["run_name"],
            "target_column": row["target_column"],
            "datetime_column": row["datetime_column"],
            "window_size": row["window_size"],
            "horizon": row["horizon"],
            "step_size": row["step_size"],
            "split_ratio": row["split_ratio"],
            "models_config": json.loads(row["models_config"]),
            "metrics_summary": json.loads(row["metrics_summary"]),
            "predictions_json": json.loads(row["predictions_json"]) if row["predictions_json"] else None,
            "created_at": row["created_at"],
            "run_type": "forecasting"
        }
    finally:
        conn.close()


def save_manifold_run(
    dataset_id: int,
    run_name: str,
    n_samples: int,
    image_size: Optional[int],
    models_config: Dict[str, Any],
    metrics_summary: Dict[str, Any],
    predictions: Optional[Dict[str, Any]] = None
) -> int:
    init_db()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO manifold_runs (
                dataset_id, run_name, n_samples, image_size,
                models_config, metrics_summary, predictions_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                run_name,
                n_samples,
                image_size,
                json.dumps(models_config),
                json.dumps(metrics_summary),
                json.dumps(predictions) if predictions else None
            )
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_manifold_run_by_id(run_id: int) -> Optional[Dict[str, Any]]:
    init_db()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT r.*, d.name as dataset_name FROM manifold_runs r JOIN datasets d ON r.dataset_id = d.id WHERE r.id = ?", (run_id,))
        row = cur.fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "dataset_id": row["dataset_id"],
            "dataset_name": row["dataset_name"],
            "run_name": row["run_name"],
            "n_samples": row["n_samples"],
            "image_size": row["image_size"],
            "models_config": json.loads(row["models_config"]),
            "metrics_summary": json.loads(row["metrics_summary"]),
            "predictions_json": json.loads(row["predictions_json"]) if row["predictions_json"] else None,
            "created_at": row["created_at"],
            "run_type": "manifold"
        }
    finally:
        conn.close()


def get_all_saved_runs() -> List[Dict[str, Any]]:
    """Returns all saved runs combined (anomaly, forecasting, manifold) sorted by creation date."""
    init_db()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT * FROM (
                SELECT 'anomaly' as run_type, r.id, r.dataset_id, d.name as dataset_name,
                       r.run_name, r.contamination as param_val, r.created_at, r.results_summary, NULL as metrics_summary
                FROM anomaly_runs r
                JOIN datasets d ON r.dataset_id = d.id
                UNION ALL
                SELECT 'forecasting' as run_type, r.id, r.dataset_id, d.name as dataset_name,
                       r.run_name, r.window_size as param_val, r.created_at, NULL as results_summary, r.metrics_summary
                FROM forecasting_runs r
                JOIN datasets d ON r.dataset_id = d.id
                UNION ALL
                SELECT 'manifold' as run_type, r.id, r.dataset_id, d.name as dataset_name,
                       r.run_name, r.n_samples as param_val, r.created_at, NULL as results_summary, r.metrics_summary
                FROM manifold_runs r
                JOIN datasets d ON r.dataset_id = d.id
            )
            ORDER BY created_at DESC;
            """
        )
        rows = cur.fetchall()
        runs = []
        for r in rows:
            runs.append({
                "run_type": r["run_type"],
                "id": r["id"],
                "dataset_id": r["dataset_id"],
                "dataset_name": r["dataset_name"],
                "run_name": r["run_name"],
                "param_val": r["param_val"],
                "created_at": r["created_at"],
                "summary": json.loads(r["results_summary"]) if r["results_summary"] else (json.loads(r["metrics_summary"]) if r["metrics_summary"] else {})
            })
        return runs
    finally:
        conn.close()


def delete_run(run_type: str, run_id: int) -> bool:
    """Deletes a saved anomaly, forecasting, or manifold run by ID."""
    if run_type not in ("anomaly", "forecasting", "manifold"):
        raise ValueError(f"Invalid run_type: {run_type}")
    init_db()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        table = (
            "anomaly_runs" if run_type == "anomaly"
            else ("forecasting_runs" if run_type == "forecasting" else "manifold_runs")
        )
        cur.execute(f"DELETE FROM {table} WHERE id = ?", (run_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def clear_all_runs() -> int:
    """Deletes all saved runs from anomaly_runs, forecasting_runs, and manifold_runs."""
    init_db()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM anomaly_runs")
        c1 = cur.rowcount
        cur.execute("DELETE FROM forecasting_runs")
        c2 = cur.rowcount
        cur.execute("DELETE FROM manifold_runs")
        c3 = cur.rowcount
        conn.commit()
        return c1 + c2 + c3
    finally:
        conn.close()
