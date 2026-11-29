"""Health check and model metadata endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from api.db import ping
from api.schemas.customer import HealthResponse, MetadataResponse

router = APIRouter(tags=["system"])
VERSION = "1.0.0"


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Is the service up, the model loaded and the database reachable?"""
    model_loaded = getattr(request.app.state, "service", None) is not None
    connected = ping(request.app.state.engine)
    return HealthResponse(
        status="ok" if model_loaded and connected else "degraded",
        model_loaded=model_loaded,
        database_connected=connected,
        version=VERSION,
    )


@router.get("/model/metadata", response_model=MetadataResponse)
def model_metadata(request: Request) -> dict:
    """Which model is running, its features, thresholds and test results."""
    return request.app.state.service.metadata()
