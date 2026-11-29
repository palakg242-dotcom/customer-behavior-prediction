"""Turns the saved Week 1-3 outputs into the rows of the database tables.

This module only needs pandas, so it can be tested without a database.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

FEATURE_COLUMNS = [
    "recency_days",
    "frequency",
    "monetary_total",
    "monetary_avg",
    "clv_historical",
    "avg_basket_qty",
    "avg_basket_lines",
    "frequency_trend",
    "gap_variance",
    "seasonal_concentration",
    "return_rate",
    "discount_sensitivity",
    "engagement_score",
    "product_popularity",
    "cat_share_christmas",
    "cat_share_lighting_candles",
    "cat_share_bags_storage",
    "cat_share_kitchen_dining",
    "cat_share_home_decor",
    "cat_share_stationery_cards",
    "cat_share_toys_games",
    "cat_share_garden_outdoor",
    "cat_share_jewellery_accessories",
]

SOURCE_FILES = {
    "features": "customer_features.csv",
    "explanations": "customer_explanations.csv",
    "anomalies": "customer_anomalies.csv",
    "segments": "customer_segments.csv",
}


def _ids(frame: pd.DataFrame) -> set[int]:
    return set(frame["customer_id"].astype("int64"))


def build_tables(
    data_dir: Path,
    scored_at: datetime | None = None,
    model_name: str = "xgboost",
) -> dict[str, pd.DataFrame]:
    """Read the processed CSV files and return the customers, predictions and
    segments tables as DataFrames.

    Raises ValueError if the files do not describe the same customers.
    """
    feats = pd.read_csv(data_dir / SOURCE_FILES["features"])
    explanations = pd.read_csv(data_dir / SOURCE_FILES["explanations"])
    anomalies = pd.read_csv(data_dir / SOURCE_FILES["anomalies"])
    segments = pd.read_csv(data_dir / SOURCE_FILES["segments"])

    expected = _ids(feats)
    for key, frame in (
        ("explanations", explanations),
        ("anomalies", anomalies),
        ("segments", segments),
    ):
        if _ids(frame) != expected:
            raise ValueError(
                f"{SOURCE_FILES[key]} does not cover the same customers as "
                f"{SOURCE_FILES['features']} ({len(_ids(frame))} vs {len(expected)})"
            )

    columns = ["customer_id", "country", *FEATURE_COLUMNS]
    columns += ["churn_90d", "clv_target", "next_category"]
    customers = feats[columns].copy()
    customers["customer_id"] = customers["customer_id"].astype("int64")
    category = customers["next_category"].astype("object")
    customers["next_category"] = category.where(category.notna(), None)

    scored = (scored_at or datetime.now(timezone.utc)).replace(tzinfo=None)
    predictions = explanations[
        ["customer_id", "split", "churn_probability", "risk_level", "explanation"]
    ].rename(columns={"split": "data_split"})
    anomaly_part = anomalies.rename(columns={"top_feature": "anomaly_top_feature"})[
        ["customer_id", "anomaly_score", "is_anomaly", "anomaly_top_feature"]
    ]
    predictions = predictions.merge(anomaly_part, on="customer_id", validate="one_to_one")
    predictions["customer_id"] = predictions["customer_id"].astype("int64")
    predictions["model_name"] = model_name
    predictions["scored_at"] = scored

    seg = segments[["customer_id", "segment_name", "gmm_cluster"]].copy()
    seg["customer_id"] = seg["customer_id"].astype("int64")
    seg["gmm_cluster"] = seg["gmm_cluster"].astype("object").where(seg["gmm_cluster"].notna(), None)
    return {"customers": customers, "predictions": predictions, "segments": seg}
