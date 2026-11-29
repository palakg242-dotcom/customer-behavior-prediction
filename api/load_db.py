"""Load the scored customers into the database (batch scoring job).

Run from the project root:  python -m api.load_db

Reads the Week 1-3 outputs in data/processed/ and fills the customers,
predictions and segments tables. The database is chosen with the DATABASE_URL
environment variable (default: a local SQLite file).
"""

from __future__ import annotations

import logging

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from api.db import LOAD_ORDER, get_engine, init_db
from api.settings import ROOT
from api.tables import build_tables

logger = logging.getLogger(__name__)


def write_tables(engine: Engine, tables: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Insert the tables (parents first) and return the number of rows written."""
    counts = {}
    for name in LOAD_ORDER:
        frame = tables[name]
        frame.to_sql(name, engine, if_exists="append", index=False, chunksize=500)
        counts[name] = len(frame)
    return counts


def main() -> None:
    """Rebuild the tables from the processed files and print a short check."""
    engine = get_engine()
    init_db(engine, recreate=True)
    counts = write_tables(engine, build_tables(ROOT / "data" / "processed"))
    print(f"database: {engine.url.render_as_string(hide_password=True)}")
    for name, rows in counts.items():
        print(f"  {name}: {rows} rows")
    query = text(
        "SELECT p.risk_level, COUNT(*) AS customers "
        "FROM predictions p JOIN customers c ON c.customer_id = p.customer_id "
        "GROUP BY p.risk_level ORDER BY customers DESC"
    )
    print("\nrisk levels (joined with customers):")
    print(pd.read_sql(query, engine).to_string(index=False))
    segment_query = text(
        "SELECT segment_name, COUNT(*) AS customers FROM segments "
        "GROUP BY segment_name ORDER BY customers DESC"
    )
    print("\nsegments:")
    print(pd.read_sql(segment_query, engine).to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
