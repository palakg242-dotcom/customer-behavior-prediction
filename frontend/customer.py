"""Helpers for the customer explanation and batch scoring panels (pure functions)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from frontend.data import RISK_ORDER

EFFECT_COLORS = {"raises": "#d9534f", "lowers": "#2e8b57"}


def customer_payload(row: pd.Series, feature_columns: Sequence[str]) -> dict[str, Any]:
    """The JSON body for POST /predict, built from one stored customer (missing values dropped)."""
    payload: dict[str, Any] = {
        "customer_id": int(row["customer_id"]),
        "country": str(row["country"]),
    }
    for column in feature_columns:
        if pd.notna(row[column]):
            payload[column] = float(row[column])
    return payload


def drivers_frame(drivers: list[dict[str, Any]]) -> pd.DataFrame:
    """Drivers sorted for a horizontal bar chart (the strongest driver ends up on top)."""
    frame = pd.DataFrame(drivers)
    if frame.empty:
        return frame
    frame["label"] = [f"{d['feature']} = {d['value']:.3g}" for d in drivers]
    order = frame["shap"].abs().sort_values(ascending=True).index
    return frame.loc[order].reset_index(drop=True)


def predictions_frame(result: dict[str, Any]) -> pd.DataFrame:
    """Batch response as a table (the explanation column is dropped when it was not requested)."""
    frame = pd.DataFrame(result["predictions"])
    if "explanation" in frame and frame["explanation"].isna().all():
        frame = frame.drop(columns="explanation")
    return frame


def risk_counts(frame: pd.DataFrame) -> pd.Series:
    """Number of scored customers per risk level (low, moderate, high)."""
    return frame["risk_level"].value_counts().reindex(RISK_ORDER, fill_value=0)


def sample_csv(
    customers: pd.DataFrame, feature_columns: Sequence[str], rows: int = 20, seed: int = 42
) -> bytes:
    """A ready-to-upload example file with real stored customers."""
    chosen = customers.sample(min(rows, len(customers)), random_state=seed)
    columns = ["customer_id", "country", *feature_columns]
    return chosen[columns].to_csv(index=False).encode("utf-8")


def example_customers(customers: pd.DataFrame) -> dict[str, int]:
    """Customer ids for quick demos: highest risk, a typical customer and the lowest risk."""
    probability = customers["churn_probability"]
    typical = (probability - probability.median()).abs().idxmin()
    return {
        "highest": int(customers.loc[probability.idxmax(), "customer_id"]),
        "typical": int(customers.loc[typical, "customer_id"]),
        "lowest": int(customers.loc[probability.idxmin(), "customer_id"]),
    }
