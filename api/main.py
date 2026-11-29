"""FastAPI application: churn prediction service for Vantara Retail.

Run locally from the project root:  uvicorn api.main:app --reload
Interactive documentation: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.db import get_engine
from api.routers import customers, predict, system
from api.service import ModelService
from api.settings import log_level

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model and open the database connection once, at start-up."""
    logging.basicConfig(level=log_level(), format="%(levelname)s %(name)s %(message)s")
    app.state.service = ModelService()
    app.state.engine = get_engine()
    logger.info("service ready")
    yield
    app.state.engine.dispose()


app = FastAPI(
    title="Vantara Customer Behavior API",
    description="Churn probability, risk level and explanation for retail customers.",
    version=system.VERSION,
    lifespan=lifespan,
)
app.include_router(system.router)
app.include_router(predict.router)
app.include_router(customers.router)
