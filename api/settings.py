"""Settings read from environment variables (no values are hard-coded in the code).

* DATABASE_URL - SQLAlchemy URL. Defaults to a SQLite file for local work;
  docker-compose sets it to the PostgreSQL service.
* MODEL_DIR - folder with the trained model artifacts.
* LOG_LEVEL - logging level of the API.
* MAX_BATCH_ROWS - largest CSV accepted by the batch endpoint (default 10000).
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def database_url() -> str:
    """The database URL from DATABASE_URL, or a local SQLite file."""
    default = f"sqlite:///{(ROOT / 'data' / 'processed' / 'vantara.db').as_posix()}"
    return os.environ.get("DATABASE_URL", default)


def model_dir() -> Path:
    """Folder with the serialized models (MODEL_DIR, default models_artifacts)."""
    return Path(os.environ.get("MODEL_DIR", str(ROOT / "models_artifacts")))


def log_level() -> str:
    """Logging level (LOG_LEVEL, default INFO)."""
    return os.environ.get("LOG_LEVEL", "INFO").upper()


def max_batch_rows() -> int:
    """Largest number of rows accepted by /predict/batch."""
    return int(os.environ.get("MAX_BATCH_ROWS", "10000"))
