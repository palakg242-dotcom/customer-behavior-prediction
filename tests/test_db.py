"""Tests for the database tables: row building (no database) and a SQLite round trip."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from api.tables import FEATURE_COLUMNS, build_tables


def _write_inputs(folder: Path, n: int = 6) -> None:
    rng = np.random.default_rng(0)
    ids = np.arange(12000, 12000 + n)
    feats = pd.DataFrame({"customer_id": ids, "country": "United Kingdom"})
    for col in FEATURE_COLUMNS:
        feats[col] = rng.random(n)
    feats["churn_90d"] = rng.integers(0, 2, n)
    feats["clv_target"] = rng.random(n) * 100
    feats["next_category"] = [None, "home_decor"] * (n // 2)
    feats.to_csv(folder / "customer_features.csv", index=False)
    pd.DataFrame(
        {
            "customer_id": ids,
            "split": ["train"] * n,
            "churn_probability": rng.random(n),
            "risk_level": ["high", "low"] * (n // 2),
            "explanation": "text",
        }
    ).to_csv(folder / "customer_explanations.csv", index=False)
    pd.DataFrame(
        {
            "customer_id": ids,
            "anomaly_score": rng.random(n),
            "is_anomaly": [False] * (n - 1) + [True],
            "top_feature": "frequency",
        }
    ).to_csv(folder / "customer_anomalies.csv", index=False)
    pd.DataFrame(
        {
            "customer_id": ids,
            "segment_name": "Loyal high-value",
            "gmm_cluster": [0, 1, 2] * (n // 3),
        }
    ).to_csv(folder / "customer_segments.csv", index=False)


def test_build_tables_returns_one_row_per_customer(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    tables = build_tables(tmp_path, scored_at=datetime(2026, 1, 1))
    assert set(tables) == {"customers", "predictions", "segments"}
    assert all(len(frame) == 6 for frame in tables.values())
    assert tables["predictions"]["model_name"].eq("xgboost").all()
    assert tables["predictions"]["scored_at"].iloc[0] == datetime(2026, 1, 1)
    assert tables["predictions"]["data_split"].iloc[0] == "train"
    assert tables["customers"]["next_category"].iloc[0] is None


def test_build_tables_rejects_files_for_different_customers(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    segments = pd.read_csv(tmp_path / "customer_segments.csv").iloc[:-1]
    segments.to_csv(tmp_path / "customer_segments.csv", index=False)
    with pytest.raises(ValueError, match="customer_segments.csv"):
        build_tables(tmp_path)


def test_tables_round_trip_through_sqlite(tmp_path: Path) -> None:
    pytest.importorskip("sqlalchemy")
    from sqlalchemy import text

    from api.db import get_engine, init_db, ping
    from api.load_db import write_tables

    _write_inputs(tmp_path)
    engine = get_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    init_db(engine, recreate=True)
    assert ping(engine)
    counts = write_tables(engine, build_tables(tmp_path))
    assert counts == {"customers": 6, "predictions": 6, "segments": 6}
    with engine.connect() as connection:
        joined = connection.execute(
            text(
                "SELECT COUNT(*) FROM predictions p "
                "JOIN customers c ON c.customer_id = p.customer_id "
                "JOIN segments s ON s.customer_id = p.customer_id "
                "WHERE p.is_anomaly = 1"
            )
        ).scalar()
    assert joined == 1
    engine.dispose()
