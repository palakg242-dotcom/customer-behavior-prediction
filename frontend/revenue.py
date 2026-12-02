"""Monthly revenue table and a simple seasonal forecast for the dashboard.

Build the table once from the cleaned transactions:

    python -m frontend.build_revenue_trend
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import load_config, resolve_path
from src.utils.logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

DEFAULT_REVENUE_PATH = "data/processed/monthly_revenue.csv"
_USED_COLUMNS = [
    "invoice",
    "quantity",
    "invoice_date",
    "customer_id",
    "line_total",
    "is_non_product",
    "has_customer",
]


def build_monthly_revenue(transactions: pd.DataFrame) -> pd.DataFrame:
    """Net product revenue (returns subtracted), orders and active customers per month.

    `is_complete` is False for months in which the data stops before the last day.
    """
    products = transactions[~transactions["is_non_product"]].copy()
    products["month"] = products["invoice_date"].dt.to_period("M").dt.to_timestamp()
    sales = products[products["quantity"] > 0]
    monthly = pd.DataFrame(
        {
            "revenue": products.groupby("month")["line_total"].sum(),
            "orders": sales.groupby("month")["invoice"].nunique(),
            "active_customers": sales[sales["has_customer"]]
            .groupby("month")["customer_id"]
            .nunique(),
        }
    ).fillna(0)
    last_day = products["invoice_date"].max().normalize()
    next_month_start = monthly.index + pd.offsets.MonthBegin(1)
    monthly["is_complete"] = next_month_start <= last_day + pd.Timedelta(days=1)
    monthly[["orders", "active_customers"]] = monthly[["orders", "active_customers"]].astype(int)
    monthly.index.name = "month"
    return monthly.reset_index()


def seasonal_naive_forecast(
    history: pd.Series, horizon: int = 3, growth_window: int = 6
) -> tuple[pd.Series, float]:
    """Forecast = the same month last year times the recent year-over-year growth.

    The growth is the last `growth_window` months divided by the same months one year earlier,
    limited to 0.5-1.5. It is a simple baseline and carries no confidence interval.
    """
    if not 1 <= horizon <= 12:
        raise ValueError("horizon must be between 1 and 12 months")
    if len(history) < 12 + growth_window:
        raise ValueError(f"Need at least {12 + growth_window} months of history")
    expected = pd.date_range(history.index[0], periods=len(history), freq="MS")
    if not history.index.equals(expected):
        raise ValueError("History must be consecutive months starting on the first of the month")

    recent = history.iloc[-growth_window:].sum()
    prior = history.iloc[-growth_window - 12 : -12].sum()
    growth = float(np.clip(recent / prior, 0.5, 1.5)) if prior > 0 else 1.0
    n = len(history)
    index = pd.date_range(history.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    values = [history.iloc[n - 13 + k] * growth for k in range(1, horizon + 1)]
    return pd.Series(values, index=index, name="forecast"), growth


def load_monthly_revenue(path: str | None = None) -> pd.DataFrame | None:
    """Read the saved monthly revenue table, or None if it has not been built yet."""
    target = resolve_path(path or _configured_path())
    if not target.exists():
        return None
    return pd.read_csv(target, parse_dates=["month"])


def _configured_path() -> str:
    paths = load_config()["paths"]
    return str(paths.get("monthly_revenue", DEFAULT_REVENUE_PATH))


def main() -> None:
    """Build data/processed/monthly_revenue.csv from the cleaned transactions."""
    cfg = load_config()
    configure_logging(cfg["logging"]["level"])
    source = resolve_path(cfg["paths"]["interim_transactions"])
    if not source.exists():
        raise FileNotFoundError(f"{source} not found. Run `python -m src.pipeline` first.")
    frame = pd.read_csv(
        source, usecols=_USED_COLUMNS, parse_dates=["invoice_date"], low_memory=False
    )
    monthly = build_monthly_revenue(frame)
    target = resolve_path(_configured_path())
    target.parent.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(target, index=False)
    logger.info("stage=revenue_trend months=%d path=%s", len(monthly), target)


if __name__ == "__main__":
    main()
