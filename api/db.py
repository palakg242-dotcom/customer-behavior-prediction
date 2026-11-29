"""Database schema (SQLAlchemy Core) and helpers.

Tables (see docs/er_diagram.png): customers, predictions, segments and
transactions. One current prediction and one segment are stored per customer, so
the dashboard does not have to recompute scores on every page load.
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from api.settings import database_url
from api.tables import FEATURE_COLUMNS

metadata = MetaData()

customers = Table(
    "customers",
    metadata,
    Column("customer_id", BigInteger, primary_key=True, autoincrement=False),
    Column("country", String(100), nullable=False),
    *[Column(name, Float) for name in FEATURE_COLUMNS],
    Column("churn_90d", Integer),
    Column("clv_target", Float),
    Column("next_category", String(50)),
)

predictions = Table(
    "predictions",
    metadata,
    Column(
        "customer_id",
        BigInteger,
        ForeignKey("customers.customer_id"),
        primary_key=True,
        autoincrement=False,
    ),
    Column("churn_probability", Float, nullable=False),
    Column("risk_level", String(20), nullable=False),
    Column("explanation", Text),
    Column("data_split", String(20)),
    Column("anomaly_score", Float),
    Column("is_anomaly", Boolean),
    Column("anomaly_top_feature", String(50)),
    Column("model_name", String(50), nullable=False),
    Column("scored_at", DateTime, nullable=False),
)

segments = Table(
    "segments",
    metadata,
    Column(
        "customer_id",
        BigInteger,
        ForeignKey("customers.customer_id"),
        primary_key=True,
        autoincrement=False,
    ),
    Column("segment_name", String(60), nullable=False),
    Column("gmm_cluster", Integer),
)

# customer_id is a plain column here (no foreign key): the transaction history
# includes customers who first bought after the cutoff date.
transactions = Table(
    "transactions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("invoice", String(20), nullable=False),
    Column("stock_code", String(30)),
    Column("description", String(255)),
    Column("quantity", Integer),
    Column("invoice_date", DateTime),
    Column("price", Float),
    Column("customer_id", BigInteger),
    Column("country", String(100)),
    Column("is_cancellation", Boolean),
    Column("is_return", Boolean),
    Column("line_total", Float),
)

LOAD_ORDER = ["customers", "predictions", "segments"]


def get_engine(url: str | None = None) -> Engine:
    """Create the engine; a SQLite file gets its folder created if needed."""
    url = url or database_url()
    if url.startswith("sqlite:///") and ":memory:" not in url:
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    return create_engine(url, future=True)


def init_db(engine: Engine, recreate: bool = False) -> None:
    """Create the tables; with recreate=True they are dropped and rebuilt first."""
    if recreate:
        metadata.drop_all(engine)
    metadata.create_all(engine)


def ping(engine: Engine) -> bool:
    """True if the database answers a trivial query."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError:
        return False
    return True
