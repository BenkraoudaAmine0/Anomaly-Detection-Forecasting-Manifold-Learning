"""
Application Configuration
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
STORAGE_DIR = BASE_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
RUNS_DIR = STORAGE_DIR / "runs"
DB_PATH = STORAGE_DIR / "app_data.db"
DATASETS_DIR = REPO_ROOT / "Datasets"

# Default Server Configuration
HOST = "127.0.0.1"
PORT = 5050
DEBUG = False

# Ensure required directories exist
for p in (STORAGE_DIR, UPLOADS_DIR, RUNS_DIR):
    p.mkdir(parents=True, exist_ok=True)
