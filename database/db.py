"""
SQLite Database Initializer and Connection Layer
"""
import sqlite3
import threading
from pathlib import Path
from config import DB_PATH

_INIT_LOCK = threading.Lock()
_INITIALIZED = False


def get_db_connection() -> sqlite3.Connection:
    """Return a configured sqlite3 connection with Row factory and WAL mode."""
    conn = sqlite3.connect(str(DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_db() -> None:
    """Initialize database tables once."""
    global _INITIALIZED
    if _INITIALIZED:
        return
    with _INIT_LOCK:
        if _INITIALIZED:
            return
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = get_db_connection()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    name          TEXT NOT NULL,
                    file_path     TEXT NOT NULL,
                    file_hash     TEXT NOT NULL UNIQUE,
                    n_rows        INTEGER,
                    n_cols        INTEGER,
                    columns_meta  TEXT NOT NULL,
                    created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS anomaly_runs (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id        INTEGER NOT NULL,
                    run_name          TEXT,
                    contamination     REAL NOT NULL,
                    selected_features TEXT NOT NULL,
                    models_config     TEXT NOT NULL,
                    results_summary   TEXT NOT NULL,
                    predictions_json  TEXT,
                    created_at        DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS forecasting_runs (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id        INTEGER NOT NULL,
                    run_name          TEXT,
                    target_column     TEXT NOT NULL,
                    datetime_column   TEXT,
                    window_size       INTEGER NOT NULL,
                    horizon           INTEGER NOT NULL,
                    step_size         INTEGER NOT NULL,
                    split_ratio       REAL NOT NULL,
                    models_config     TEXT NOT NULL,
                    metrics_summary   TEXT NOT NULL,
                    predictions_json  TEXT,
                    created_at        DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS manifold_runs (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id        INTEGER NOT NULL,
                    run_name          TEXT,
                    n_samples         INTEGER NOT NULL,
                    image_size        INTEGER,
                    models_config     TEXT NOT NULL,
                    metrics_summary   TEXT NOT NULL,
                    predictions_json  TEXT,
                    created_at        DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                );
                """
            )
            conn.commit()
            _INITIALIZED = True
        finally:
            conn.close()
