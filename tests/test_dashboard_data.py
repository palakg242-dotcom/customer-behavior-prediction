"""Tests for the dashboard calculations, the revenue table and the seasonal forecast."""

from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from frontend import data, revenue


def scored_frame() -> pd.DataFrame:
    """Nine scored customers in three segments with known values."""
    return pd.DataFrame(
        {
            "customer_id": range(1, 10),
            "country": ["United Kingdom"] * 6 + ["Germany"] * 3,
            "segment_name": ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
            "churn_probability": [0.9, 0.8, 0.2, 0.7, 0.6, 0.1, 0.95, 0.5, 0.3],
            "risk_level": [
                "high",
                "high",
                "low",
                "high",
                "moderate",
                "low",
                "high",
                "moderate",
                "low",
            ],
            "monetary_total": [900.0, 800.0, 700.0, 600.0, 500.0, 400.0, 300.0, 200.0, 100.0],
            "clv_historical": [900.0, 800.0, 700.0, 600.0, 500.0, 400.0, 300.0, 200.0, -50.0],
            "recency_days": [10, 20, 30, 40, 50, 60, 70, 80, 90],
            "frequency": [5, 4, 3, 2, 1, 1, 1, 1, 1],
            "is_anomaly": [False] * 9,
        }
    )


def prepared() -> pd.DataFrame:
    return data.add_value_tier(data.add_revenue_at_risk(scored_frame()))


def test_value_tiers_split_customers_into_three_equal_groups() -> None:
    tiers = prepared().set_index("customer_id")["value_tier"]
    assert tiers.value_counts().to_dict() == {"Low": 3, "Medium": 3, "High": 3}
    assert tiers[1] == "High" and tiers[9] == "Low"  # the biggest spender is High


def test_revenue_at_risk_is_probability_times_value_and_never_negative() -> None:
    frame = prepared().set_index("customer_id")
    assert frame.loc[1, "revenue_at_risk"] == pytest.approx(0.9 * 900.0)
    assert frame.loc[9, "revenue_at_risk"] == pytest.approx(0.0)  # negative value counts as zero


def test_filters_none_means_all_and_empty_list_means_none() -> None:
    frame = prepared()
    assert len(data.apply_filters(frame)) == 9
    assert len(data.apply_filters(frame, segments=["A"])) == 3
    assert len(data.apply_filters(frame, segments=["A"], countries=["Germany"])) == 0
    assert len(data.apply_filters(frame, risk_levels=["high"], tiers=["High"])) == 2
    assert len(data.apply_filters(frame, segments=[])) == 0


def test_kpis_for_a_selection_and_for_an_empty_selection() -> None:
    frame = prepared()
    numbers = data.kpis(frame)
    assert numbers["customers"] == 9 and numbers["high_risk"] == 4
    assert numbers["high_risk_share"] == pytest.approx(4 / 9)
    assert numbers["avg_churn_probability"] == pytest.approx(frame["churn_probability"].mean())
    empty = data.kpis(frame.iloc[0:0])
    assert empty["customers"] == 0 and empty["high_risk_share"] == 0.0


def test_segment_summary_counts_and_shares() -> None:
    summary = data.segment_summary(prepared()).set_index("segment_name")
    assert summary["customers"].to_dict() == {"A": 3, "B": 3, "C": 3}
    assert summary["share_of_customers"].sum() == pytest.approx(1.0)
    assert summary.loc["A", "high_risk_customers"] == 2
    assert summary.loc["B", "avg_monetary_total"] == pytest.approx(500.0)


def test_risk_by_segment_lists_every_risk_level() -> None:
    long = data.risk_by_segment(prepared())
    assert set(long["risk_level"]) == {"low", "moderate", "high"}
    assert long["customers"].sum() == 9
    a_high = long[(long["segment_name"] == "A") & (long["risk_level"] == "high")]
    assert a_high["customers"].iloc[0] == 2


def test_leaderboard_ranks_by_revenue_at_risk() -> None:
    board = data.leaderboard(prepared(), top_n=3)
    assert board["customer_id"].tolist() == [1, 2, 4]  # 810, 640, 420 (customer 7 has only 285)
    assert board["rank"].tolist() == [1, 2, 3]
    assert board["revenue_at_risk"].is_monotonic_decreasing


def test_leaderboard_can_be_limited_to_high_risk_customers() -> None:
    board = data.leaderboard(prepared(), top_n=50, high_risk_only=True)
    assert set(board["risk_level"]) == {"high"} and len(board) == 4
    assert data.leaderboard(prepared().iloc[0:0]).empty


def transactions_for_revenue() -> pd.DataFrame:
    """Nov 2010 (complete), Dec 2010 (data ends on Dec 9, so incomplete)."""
    rows = [
        ("1", 2, "2010-11-02 10:00", 1, 20.0, False, True),
        ("1", 1, "2010-11-02 10:00", 1, 30.0, False, True),
        ("2", 1, "2010-11-20 09:00", 2, 40.0, False, True),
        ("C3", -1, "2010-11-21 09:00", 2, -10.0, False, True),  # a return: subtracted
        ("4", 1, "2010-11-22 09:00", 3, 99.0, True, True),  # postage: not a product
        ("5", 1, "2010-12-09 12:00", 1, 25.0, False, True),
        (
            "6",
            1,
            "2010-12-05 12:00",
            0,
            15.0,
            False,
            False,
        ),  # no customer id: revenue, not a customer
    ]
    frame = pd.DataFrame(
        rows,
        columns=[
            "invoice",
            "quantity",
            "invoice_date",
            "customer_id",
            "line_total",
            "is_non_product",
            "has_customer",
        ],
    )
    frame["invoice_date"] = pd.to_datetime(frame["invoice_date"])
    return frame


def test_monthly_revenue_values_and_completeness() -> None:
    monthly = revenue.build_monthly_revenue(transactions_for_revenue()).set_index("month")
    november, december = monthly.loc["2010-11-01"], monthly.loc["2010-12-01"]
    assert november["revenue"] == pytest.approx(
        20 + 30 + 40 - 10
    )  # postage excluded, return subtracted
    assert november["orders"] == 2  # invoices 1 and 2 (a return is not an order)
    assert november["active_customers"] == 2
    assert december["revenue"] == pytest.approx(40.0)
    assert december["active_customers"] == 1  # the line without a customer id is not counted
    assert bool(november["is_complete"]) is True
    assert bool(december["is_complete"]) is False  # data stops on December 9


def month_series(values: list[float], start: str = "2010-01-01") -> pd.Series:
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="MS"))


def test_seasonal_forecast_repeats_last_years_pattern_with_growth() -> None:
    pattern = [100, 90, 80, 95, 110, 120, 105, 100, 115, 130, 180, 210]  # Jan..Dec
    values = pattern + [v * 1.2 for v in pattern[:11]]  # 2011 is 20% higher, data ends in November
    forecast, growth = revenue.seasonal_naive_forecast(month_series(values), horizon=2)
    assert growth == pytest.approx(1.2)
    assert forecast.index[0] == pd.Timestamp("2011-12-01")
    assert forecast.iloc[0] == pytest.approx(210 * 1.2)  # December 2010 times growth
    assert forecast.iloc[1] == pytest.approx(120 * 1.2)  # January 2011 (120) times the growth


def test_seasonal_forecast_rejects_short_gappy_or_too_long_requests() -> None:
    with pytest.raises(ValueError):
        revenue.seasonal_naive_forecast(month_series([1.0] * 12))  # less than 18 months
    gappy = month_series([1.0] * 24).drop(pd.Timestamp("2010-06-01"))
    with pytest.raises(ValueError):
        revenue.seasonal_naive_forecast(gappy)
    with pytest.raises(ValueError):
        revenue.seasonal_naive_forecast(month_series([1.0] * 24), horizon=13)


def test_forecast_growth_is_capped() -> None:
    values = [10.0] * 18 + [1000.0] * 6  # the last six months are 100 times the year before
    _, growth = revenue.seasonal_naive_forecast(month_series(values))
    assert growth == pytest.approx(1.5)


def test_missing_revenue_file_returns_none(tmp_path: Path) -> None:
    assert revenue.load_monthly_revenue(str(tmp_path / "nothing.csv")) is None


def test_revenue_table_round_trips_through_csv(tmp_path: Path) -> None:
    monthly = revenue.build_monthly_revenue(transactions_for_revenue())
    monthly.to_csv(tmp_path / "m.csv", index=False)
    loaded = revenue.load_monthly_revenue(str(tmp_path / "m.csv"))
    assert loaded is not None and len(loaded) == 2
    assert pd.api.types.is_datetime64_any_dtype(loaded["month"])
    assert loaded["is_complete"].tolist() == [True, False]


def test_scored_customers_are_read_from_the_database(tmp_path: Path) -> None:
    if importlib.util.find_spec("sqlalchemy") is None:
        return  # SQLAlchemy is not installed in this environment
    from sqlalchemy import insert

    from api.db import customers, get_engine, init_db, predictions, segments
    from api.tables import FEATURE_COLUMNS

    engine = get_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    init_db(engine)
    with engine.begin() as connection:
        connection.execute(
            insert(customers),
            [
                {
                    "customer_id": i,
                    "country": "United Kingdom",
                    **{c: 1.0 for c in FEATURE_COLUMNS},
                    "churn_90d": 1,
                    "clv_target": 0.0,
                    "next_category": None,
                }
                for i in (1, 2)
            ],
        )
        connection.execute(
            insert(predictions),
            [
                {
                    "customer_id": i,
                    "churn_probability": 0.6,
                    "risk_level": "moderate",
                    "explanation": "x",
                    "data_split": "train",
                    "anomaly_score": 0.1,
                    "is_anomaly": flag,
                    "anomaly_top_feature": None,
                    "model_name": "xgboost",
                    "scored_at": datetime(2026, 1, 1),
                }
                for i, flag in ((1, True), (2, None))
            ],
        )
        connection.execute(
            insert(segments),
            [
                {"customer_id": i, "segment_name": "Loyal high-value", "gmm_cluster": 0}
                for i in (1, 2)
            ],
        )
    frame = data.load_scored_customers(engine)
    assert len(frame) == 2
    assert {"segment_name", "risk_level", "churn_probability", "clv_historical"} <= set(
        frame.columns
    )
    assert frame["is_anomaly"].dtype == bool and frame["is_anomaly"].tolist() == [True, False]
