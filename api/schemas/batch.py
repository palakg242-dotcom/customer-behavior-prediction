"""Reading and checking an uploaded CSV file (pandas only, no web framework)."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd

from api.schemas.fields import ALLOWED_COLUMNS, REQUIRED_COLUMNS


class BatchInputError(ValueError):
    """The uploaded file cannot be scored; the message says why."""


def csv_to_records(raw: bytes, max_rows: int) -> list[dict[str, Any]]:
    """Parse CSV bytes into one dict per customer, with clear errors.

    Unknown columns are ignored (the feature table can be uploaded as it is).
    Empty optional cells are dropped so that the defaults apply; empty cells in
    a required column are an error.
    """
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise BatchInputError("the file could not be read as CSV") from exc
    if df.empty:
        raise BatchInputError("the file has no rows")
    if len(df) > max_rows:
        raise BatchInputError(f"too many rows ({len(df)}); the limit is {max_rows}")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise BatchInputError("missing columns: " + ", ".join(missing))
    df = df[[c for c in df.columns if c in ALLOWED_COLUMNS]]
    gaps = df[REQUIRED_COLUMNS].isna().any(axis=1)
    if gaps.any():
        lines = (df.index[gaps] + 2).tolist()[:10]  # +2: header line and 1-based
        raise BatchInputError(f"missing values in required columns, CSV lines {lines}")
    records = df.to_dict(orient="records")
    return [{k: v for k, v in rec.items() if pd.notna(v)} for rec in records]
