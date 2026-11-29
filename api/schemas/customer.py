"""Request and response models of the API (Pydantic v2)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """The engineered features of one customer, measured before the cutoff date."""

    model_config = ConfigDict(extra="forbid")

    customer_id: int | None = Field(default=None, description="Optional id")
    country: str = Field(default="United Kingdom", min_length=1, max_length=100)
    recency_days: float = Field(ge=0, description="Days since the last order")
    frequency: float = Field(ge=0, description="Number of orders")
    monetary_total: float = Field(description="Total spending")
    monetary_avg: float = Field(description="Average order value")
    clv_historical: float = Field(description="Historical customer lifetime value")
    avg_basket_qty: float = Field(ge=0, description="Average items per order")
    avg_basket_lines: float = Field(ge=0, description="Average lines per order")
    frequency_trend: float = Field(description="Change in ordering frequency")
    gap_variance: float = Field(ge=0, description="Variance of days between orders")
    seasonal_concentration: float = Field(ge=0, le=1.01)
    return_rate: float = Field(ge=0)
    discount_sensitivity: float = Field(ge=0)
    engagement_score: float = Field(ge=0)
    product_popularity: float = Field(ge=0)
    cat_share_christmas: float = Field(default=0.0, ge=0, le=1.01)
    cat_share_lighting_candles: float = Field(default=0.0, ge=0, le=1.01)
    cat_share_bags_storage: float = Field(default=0.0, ge=0, le=1.01)
    cat_share_kitchen_dining: float = Field(default=0.0, ge=0, le=1.01)
    cat_share_home_decor: float = Field(default=0.0, ge=0, le=1.01)
    cat_share_stationery_cards: float = Field(default=0.0, ge=0, le=1.01)
    cat_share_toys_games: float = Field(default=0.0, ge=0, le=1.01)
    cat_share_garden_outdoor: float = Field(default=0.0, ge=0, le=1.01)
    cat_share_jewellery_accessories: float = Field(default=0.0, ge=0, le=1.01)


class Driver(BaseModel):
    """One reason behind a prediction (a SHAP value, in log-odds of churn)."""

    feature: str
    value: float
    shap: float
    effect: str = Field(description="'raises' or 'lowers' the churn risk")
    description: str


class PredictionResponse(BaseModel):
    """Churn prediction for one customer."""

    model_config = ConfigDict(protected_namespaces=())

    customer_id: int | None
    churn_probability: float
    risk_level: str
    base_probability: float = Field(description="Average predicted probability")
    drivers: list[Driver]
    explanation: str
    model_name: str


class BatchPrediction(BaseModel):
    """One scored row of a batch upload."""

    row: int = Field(description="1-based position in the uploaded file")
    customer_id: int | None
    churn_probability: float
    risk_level: str
    explanation: str | None = None


class BatchResponse(BaseModel):
    """Result of /predict/batch."""

    rows_scored: int
    predictions: list[BatchPrediction]


class HealthResponse(BaseModel):
    """Service status."""

    status: str
    model_loaded: bool
    database_connected: bool
    version: str


class MetadataResponse(BaseModel):
    """What the service is running."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_class: str
    n_features: int
    feature_names: list[str]
    trees_used: int | None
    cutoff_date: str | None
    horizon_days: int | None
    risk_thresholds: dict[str, float]
    test_metrics: dict[str, Any] | None
    libraries: dict[str, str]


class CustomerResponse(BaseModel):
    """A stored customer with the latest prediction, segment and anomaly flag."""

    customer_id: int
    country: str
    recency_days: float | None
    frequency: float | None
    monetary_total: float | None
    engagement_score: float | None
    churn_probability: float
    risk_level: str
    explanation: str | None
    data_split: str | None
    segment_name: str | None
    anomaly_score: float | None
    is_anomaly: bool | None
    anomaly_top_feature: str | None
