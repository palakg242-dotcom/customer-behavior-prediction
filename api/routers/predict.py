"""Prediction endpoints: one customer, or a CSV file of customers."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile
from pydantic import ValidationError

from api.schemas.batch import BatchInputError, csv_to_records
from api.schemas.customer import (
    BatchResponse,
    CustomerFeatures,
    PredictionResponse,
)
from api.settings import max_batch_rows

logger = logging.getLogger(__name__)
router = APIRouter(tags=["prediction"])


@router.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures, request: Request) -> dict:
    """Churn probability, risk level and reasons for one customer."""
    result = request.app.state.service.predict_one(customer)
    logger.info(
        "predict customer=%s probability=%.3f risk=%s",
        customer.customer_id,
        result["churn_probability"],
        result["risk_level"],
    )
    return result


@router.post("/predict/batch", response_model=BatchResponse)
def predict_batch(
    request: Request,
    file: UploadFile = File(..., description="CSV with one customer per row"),
    explain: bool = False,
    as_csv: bool = False,
) -> Any:
    """Score a CSV file. Set explain=true for a sentence per customer (slower)
    and as_csv=true to download the result as a CSV file."""
    try:
        records = csv_to_records(file.file.read(), max_batch_rows())
    except BatchInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    rows: list[CustomerFeatures] = []
    problems: list[str] = []
    for line, record in enumerate(records, start=2):
        try:
            rows.append(CustomerFeatures(**record))
        except ValidationError as exc:
            first = exc.errors()[0]
            problems.append(f"CSV line {line}: {first['loc'][0]}: {first['msg']}")
            if len(problems) == 10:
                break
    if problems:
        raise HTTPException(status_code=422, detail=problems)
    predictions = request.app.state.service.predict_many(rows, explain=explain)
    logger.info("batch scored %d customers", len(predictions))
    if as_csv:
        body = pd.DataFrame(predictions).to_csv(index=False)
        return Response(
            content=body,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=predictions.csv"},
        )
    return BatchResponse(rows_scored=len(predictions), predictions=predictions)
