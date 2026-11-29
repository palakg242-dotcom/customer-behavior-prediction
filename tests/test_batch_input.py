"""Tests for reading uploaded CSV files (no web framework needed)."""

from __future__ import annotations

import pandas as pd
import pytest

from api.schemas.batch import BatchInputError, csv_to_records
from api.schemas.fields import ALLOWED_COLUMNS, REQUIRED_COLUMNS


def _frame(n: int = 3) -> pd.DataFrame:
    data = {col: [1.0] * n for col in REQUIRED_COLUMNS}
    data["customer_id"] = list(range(100, 100 + n))
    data["country"] = ["United Kingdom"] * n
    return pd.DataFrame(data)


def _csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode()


def test_valid_file_gives_one_record_per_row() -> None:
    records = csv_to_records(_csv(_frame()), max_rows=10)
    assert len(records) == 3
    assert records[0]["customer_id"] == 100
    assert set(records[0]) <= set(ALLOWED_COLUMNS)


def test_unknown_columns_are_ignored() -> None:
    frame = _frame().assign(churn_90d=1, next_category="x")
    records = csv_to_records(_csv(frame), max_rows=10)
    assert "churn_90d" not in records[0] and "next_category" not in records[0]


def test_empty_optional_cells_are_dropped_so_defaults_apply() -> None:
    frame = _frame().assign(cat_share_christmas=[0.2, None, 0.1])
    records = csv_to_records(_csv(frame), max_rows=10)
    assert records[0]["cat_share_christmas"] == 0.2
    assert "cat_share_christmas" not in records[1]


def test_missing_required_columns_are_named() -> None:
    frame = _frame().drop(columns=["recency_days", "frequency"])
    with pytest.raises(BatchInputError, match="recency_days, frequency"):
        csv_to_records(_csv(frame), max_rows=10)


def test_empty_required_cells_report_the_csv_lines() -> None:
    frame = _frame()
    frame.loc[1, "monetary_total"] = None
    with pytest.raises(BatchInputError, match=r"CSV lines \[3\]"):
        csv_to_records(_csv(frame), max_rows=10)


def test_row_limit_and_empty_files_are_rejected() -> None:
    with pytest.raises(BatchInputError, match="limit is 2"):
        csv_to_records(_csv(_frame(3)), max_rows=2)
    with pytest.raises(BatchInputError):
        csv_to_records(b"", max_rows=10)
    with pytest.raises(BatchInputError, match="no rows"):
        csv_to_records(_csv(_frame(0)), max_rows=10)
