"""Stored customers: the latest prediction, segment and anomaly flag."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from api.schemas.customer import CustomerResponse

router = APIRouter(tags=["customers"])

QUERY = text(
    "SELECT c.customer_id, c.country, c.recency_days, c.frequency, "
    "c.monetary_total, c.engagement_score, p.churn_probability, p.risk_level, "
    "p.explanation, p.data_split, p.anomaly_score, p.is_anomaly, "
    "p.anomaly_top_feature, s.segment_name "
    "FROM customers c JOIN predictions p ON p.customer_id = c.customer_id "
    "LEFT JOIN segments s ON s.customer_id = c.customer_id "
    "WHERE c.customer_id = :customer_id"
)


@router.get("/customers/{customer_id}", response_model=CustomerResponse)
def get_customer(customer_id: int, request: Request) -> dict:
    """A customer from the database (loaded with python -m api.load_db)."""
    try:
        with request.app.state.engine.connect() as connection:
            result_set = connection.execute(QUERY, {"customer_id": customer_id})
            row = result_set.mappings().first()
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail="the database is not ready; run python -m api.load_db",
        ) from exc
    if row is None:
        raise HTTPException(status_code=404, detail=f"customer {customer_id} not found")
    result = dict(row)
    if result["is_anomaly"] is not None:
        result["is_anomaly"] = bool(result["is_anomaly"])
    return result
