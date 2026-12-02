"""Data access and calculations for the dashboard.

Everything except `load_scored_customers` is a pure pandas function, so it is easy to test.
The dashboard reads stored predictions from the database; it never runs a model itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

RISK_ORDER = ["low", "moderate", "high"]
VALUE_TIERS = ["Low", "Medium", "High"]
LEADERBOARD_COLUMNS = [
    "customer_id",
    "country",
    "segment_name",
    "value_tier",
    "churn_probability",
    "risk_level",
    "monetary_total",
    "recency_days",
    "frequency",
    "revenue_at_risk",
    "is_anomaly",
]

_QUERY = """
SELECT c.*,
       p.churn_probability, p.risk_level, p.explanation, p.data_split,
       p.anomaly_score, p.is_anomaly, p.anomaly_top_feature, p.model_name, p.scored_at,
       s.segment_name
FROM customers c
JOIN predictions p ON p.customer_id = c.customer_id
JOIN segments s ON s.customer_id = c.customer_id
"""


def load_scored_customers(engine: Any) -> pd.DataFrame:
    """Customers joined with their stored prediction and segment (one row per customer)."""
    from sqlalchemy import text  # imported here so the pure functions work without SQLAlchemy

    with engine.connect() as connection:
        frame = pd.read_sql(text(_QUERY), connection)
    frame["is_anomaly"] = pd.to_numeric(frame["is_anomaly"], errors="coerce").fillna(0).astype(bool)
    return frame


def add_value_tier(df: pd.DataFrame) -> pd.DataFrame:
    """Split customers into three equal groups (Low, Medium, High) by total spend."""
    out = df.copy()
    percentile = out["monetary_total"].rank(pct=True, method="first")
    tiers = pd.cut(percentile, bins=[0, 1 / 3, 2 / 3, 1.0], labels=VALUE_TIERS, include_lowest=True)
    out["value_tier"] = tiers.astype(str)
    return out


def add_revenue_at_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Priority score: churn probability times the customer's historical value (never negative).

    This ranks who to contact first. It is not a forecast of lost revenue.
    """
    out = df.copy()
    out["revenue_at_risk"] = out["churn_probability"] * out["clv_historical"].clip(lower=0)
    return out


def apply_filters(
    df: pd.DataFrame,
    segments: Sequence[str] | None = None,
    countries: Sequence[str] | None = None,
    tiers: Sequence[str] | None = None,
    risk_levels: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Keep rows that match every filter. None means no filter; an empty list matches nothing."""
    mask = pd.Series(True, index=df.index)
    for column, allowed in (
        ("segment_name", segments),
        ("country", countries),
        ("value_tier", tiers),
        ("risk_level", risk_levels),
    ):
        if allowed is not None:
            mask &= df[column].isin(list(allowed))
    return df[mask]


def kpis(df: pd.DataFrame) -> dict[str, float]:
    """Headline numbers for the current selection."""
    customers = len(df)
    high = int((df["risk_level"] == "high").sum())
    return {
        "customers": customers,
        "high_risk": high,
        "high_risk_share": high / customers if customers else 0.0,
        "avg_churn_probability": float(df["churn_probability"].mean()) if customers else 0.0,
        "revenue_at_risk": float(df["revenue_at_risk"].sum()),
    }


def segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per segment: size, churn risk, spend and revenue at risk."""
    summary = (
        df.groupby("segment_name")
        .agg(
            customers=("customer_id", "count"),
            avg_churn_probability=("churn_probability", "mean"),
            high_risk_customers=("risk_level", lambda s: int((s == "high").sum())),
            avg_monetary_total=("monetary_total", "mean"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            revenue_at_risk=("revenue_at_risk", "sum"),
        )
        .reset_index()
    )
    summary["share_of_customers"] = summary["customers"] / len(df) if len(df) else 0.0
    return summary.sort_values("customers", ascending=False).reset_index(drop=True)


def risk_by_segment(df: pd.DataFrame) -> pd.DataFrame:
    """Customers per segment and risk level, in long format for a stacked bar chart."""
    counts = pd.crosstab(df["segment_name"], df["risk_level"])
    counts = counts.reindex(columns=RISK_ORDER, fill_value=0)
    long = counts.reset_index().melt(
        id_vars="segment_name", var_name="risk_level", value_name="customers"
    )
    return long


def leaderboard(df: pd.DataFrame, top_n: int = 50, high_risk_only: bool = False) -> pd.DataFrame:
    """Customers to contact first: ranked by revenue at risk (high value and high risk on top)."""
    pool = df[df["risk_level"] == "high"] if high_risk_only else df
    ranked = pool.sort_values("revenue_at_risk", ascending=False).head(top_n)
    table = ranked[LEADERBOARD_COLUMNS].reset_index(drop=True)
    table.insert(0, "rank", range(1, len(table) + 1))
    return table
