"""Streamlit dashboard (Day 17): segmentation view, churn risk leaderboard and revenue trends.

Run from the project root:

    streamlit run frontend/dashboard.py

The dashboard reads stored predictions from the database (DATABASE_URL, default: the local
SQLite file created by `python -m api.load_db`). It never calls the model itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `api`, `src` importable

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from api.db import get_engine
from api.tables import FEATURE_COLUMNS
from frontend import api_client, customer, data, revenue

RISK_COLORS = {"low": "#2e8b57", "moderate": "#f0ad4e", "high": "#d9534f"}
SCATTER_SAMPLE = 1500

st.set_page_config(page_title="Vantara customer insights", layout="wide")


@st.cache_data(ttl=600, show_spinner="Loading customers from the database...")
def load_customers() -> pd.DataFrame:
    """Scored customers with value tier and revenue at risk (cached for 10 minutes)."""
    frame = data.load_scored_customers(get_engine())
    return data.add_value_tier(data.add_revenue_at_risk(frame))


@st.cache_data(show_spinner=False)
def load_revenue() -> pd.DataFrame | None:
    """Monthly revenue table, or None if it was not built yet."""
    return revenue.load_monthly_revenue()


def sidebar_filters(customers: pd.DataFrame) -> pd.DataFrame:
    """Sidebar filters for segment, country, value tier and risk level."""
    st.sidebar.header("Filters")
    segments = sorted(customers["segment_name"].unique())
    countries = sorted(customers["country"].unique())
    chosen_segments = st.sidebar.multiselect("Segment", segments, default=segments)
    chosen_countries = st.sidebar.multiselect("Country", countries, default=countries)
    chosen_tiers = st.sidebar.multiselect(
        "Value tier (by total spend)", data.VALUE_TIERS, default=data.VALUE_TIERS
    )
    chosen_risks = st.sidebar.multiselect("Risk level", data.RISK_ORDER, default=data.RISK_ORDER)
    st.sidebar.caption(
        "Value tier: customers split into three equal groups by total spend before the cutoff date."
    )
    return data.apply_filters(
        customers, chosen_segments, chosen_countries, chosen_tiers, chosen_risks
    )


def render_segmentation(view: pd.DataFrame) -> None:
    """KPIs, segment sizes, risk mix and a recency-versus-spend scatter."""
    numbers = data.kpis(view)
    first, second, third, fourth = st.columns(4)
    first.metric("Customers", f"{numbers['customers']:,}")
    second.metric("High-risk customers", f"{numbers['high_risk']:,}")
    second.caption(f"{numbers['high_risk_share']:.0%} of the selected customers")
    third.metric("Average churn probability", f"{numbers['avg_churn_probability']:.0%}")
    fourth.metric("Revenue at risk (priority score)", f"£{numbers['revenue_at_risk']:,.0f}")

    summary = data.segment_summary(view)
    left, right = st.columns(2)
    with left:
        st.subheader("Customers per segment")
        bar = px.bar(
            summary,
            x="segment_name",
            y="customers",
            text="customers",
            color="avg_churn_probability",
            color_continuous_scale="RdYlGn_r",
            labels={"segment_name": "Segment", "avg_churn_probability": "Avg churn prob."},
        )
        st.plotly_chart(bar)
    with right:
        st.subheader("Risk level within each segment")
        stacked = px.bar(
            data.risk_by_segment(view),
            x="segment_name",
            y="customers",
            color="risk_level",
            category_orders={"risk_level": data.RISK_ORDER},
            color_discrete_map=RISK_COLORS,
            labels={"segment_name": "Segment"},
        )
        st.plotly_chart(stacked)

    st.subheader("Recency versus total spend")
    sample = view.sample(min(len(view), SCATTER_SAMPLE), random_state=42)
    scatter = px.scatter(
        sample,
        x="recency_days",
        y="monetary_total",
        color="segment_name",
        log_y=True,
        opacity=0.6,
        hover_data=["customer_id", "churn_probability"],
        labels={
            "recency_days": "Days since last purchase",
            "monetary_total": "Total spend (log scale)",
        },
    )
    st.plotly_chart(scatter)
    st.caption(f"Showing a random sample of {len(sample):,} of {len(view):,} customers.")

    st.subheader("Segment summary")
    table = summary.rename(
        columns={
            "segment_name": "Segment",
            "customers": "Customers",
            "share_of_customers": "Share",
            "avg_churn_probability": "Avg churn probability",
            "high_risk_customers": "High-risk customers",
            "avg_monetary_total": "Avg total spend",
            "avg_recency_days": "Avg days since last purchase",
            "avg_frequency": "Avg orders",
            "revenue_at_risk": "Revenue at risk",
        }
    )
    st.dataframe(table.round(2), hide_index=True)


def render_leaderboard(view: pd.DataFrame) -> None:
    """Customers to contact first, ranked by churn probability times historical value."""
    st.subheader("Churn risk leaderboard")
    st.caption(
        "Ranked by revenue at risk = churn probability x historical customer value. "
        "High-value customers who are likely to leave come first. It is a priority score, not a forecast. "
        "Very valuable customers with a lower risk can carry more revenue at risk than high-risk "
        "customers with small spend: untick 'Only high-risk customers' to see them."
    )
    controls_left, controls_right = st.columns(2)
    top_n = controls_left.slider("Number of customers", 10, 200, 50, step=10)
    high_only = controls_right.checkbox("Only high-risk customers", value=True)
    board = data.leaderboard(view, top_n=top_n, high_risk_only=high_only)
    if board.empty:
        st.info("No customers match the current filters.")
        return
    st.dataframe(
        board,
        hide_index=True,
        column_config={
            "rank": st.column_config.NumberColumn("Rank"),
            "customer_id": st.column_config.NumberColumn("Customer ID", format="%d"),
            "country": st.column_config.Column("Country"),
            "segment_name": st.column_config.Column("Segment"),
            "value_tier": st.column_config.Column("Value tier"),
            "churn_probability": st.column_config.ProgressColumn(
                "Churn probability", min_value=0.0, max_value=1.0, format="%.2f"
            ),
            "risk_level": st.column_config.Column("Risk level"),
            "monetary_total": st.column_config.NumberColumn("Total spend", format="£%.0f"),
            "recency_days": st.column_config.NumberColumn("Days since last purchase", format="%d"),
            "frequency": st.column_config.NumberColumn("Orders", format="%d"),
            "revenue_at_risk": st.column_config.NumberColumn("Revenue at risk", format="£%.0f"),
            "is_anomaly": st.column_config.CheckboxColumn("Anomaly"),
        },
    )
    st.download_button(
        "Download leaderboard as CSV",
        board.to_csv(index=False).encode("utf-8"),
        file_name="churn_risk_leaderboard.csv",
        mime="text/csv",
    )


def render_revenue() -> None:
    """Monthly revenue with a simple seasonal forecast."""
    st.subheader("Revenue trend")
    monthly = load_revenue()
    if monthly is None:
        st.warning(
            "The monthly revenue table is missing. Run `python -m frontend.build_revenue_trend` first."
        )
        return
    complete = monthly[monthly["is_complete"]].set_index("month")["revenue"]
    partial = monthly[~monthly["is_complete"]]
    horizon = st.slider("Forecast horizon (months)", 1, 6, 3)

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(x=complete.index, y=complete.values, mode="lines+markers", name="Revenue")
    )
    if not partial.empty:
        figure.add_trace(
            go.Scatter(
                x=partial["month"],
                y=partial["revenue"],
                mode="markers",
                name="Incomplete month",
                marker={"symbol": "x", "size": 10, "color": "#d9534f"},
            )
        )
    try:
        forecast, growth = revenue.seasonal_naive_forecast(complete, horizon=horizon)
    except ValueError as error:
        st.info(f"Forecast not available: {error}")
    else:
        bridge = pd.concat([complete.iloc[[-1]], forecast])
        figure.add_trace(
            go.Scatter(
                x=bridge.index,
                y=bridge.values,
                mode="lines+markers",
                name="Forecast",
                line={"dash": "dash"},
            )
        )
        st.metric("Recent year-over-year growth used", f"{growth - 1:+.0%}")
    figure.update_layout(xaxis_title="Month", yaxis_title="Net revenue (£)")
    st.plotly_chart(figure)
    st.caption(
        "Net sales of products (returns subtracted). Forecast = the same month last year times the "
        "growth of the last 6 months over the same months a year earlier. A simple baseline, no confidence interval. "
        "The last month is incomplete because the data ends mid-month."
    )


def _set_customer(customer_id: int) -> None:
    """Button callback: put an example customer id into the search box."""
    st.session_state["customer_id_input"] = int(customer_id)


def render_customer_panel(customers: pd.DataFrame) -> None:
    """Look up one customer: stored prediction, plus the model's reasons (SHAP) from the API."""
    st.subheader("Why is this customer flagged?")
    examples = customer.example_customers(customers)
    st.session_state.setdefault("customer_id_input", examples["highest"])
    search, high, typical, low = st.columns([2, 1, 1, 1])
    search.number_input("Customer ID", min_value=0, step=1, key="customer_id_input")
    high.button("Highest risk", on_click=_set_customer, args=(examples["highest"],))
    typical.button("Typical customer", on_click=_set_customer, args=(examples["typical"],))
    low.button("Lowest risk", on_click=_set_customer, args=(examples["lowest"],))

    customer_id = int(st.session_state["customer_id_input"])
    match = customers[customers["customer_id"] == customer_id]
    if match.empty:
        st.warning(f"Customer {customer_id} is not in the database.")
        return
    row = match.iloc[0]

    first, second, third, fourth = st.columns(4)
    first.metric("Churn probability", f"{row['churn_probability']:.0%}")
    second.metric("Risk level", str(row["risk_level"]).capitalize())
    third.metric("Segment", str(row["segment_name"]))
    fourth.metric("Unusual profile", "Yes" if row["is_anomaly"] else "No")
    st.info(row["explanation"] or "No stored explanation for this customer.")
    st.caption(
        f"{row['country']} | {int(row['frequency'])} orders | total spend £{row['monetary_total']:,.0f} | "
        f"last purchase {int(row['recency_days'])} days before the cutoff | value tier {row['value_tier']}"
    )
    if row["data_split"] in ("train", "validation", "test"):
        outcome = "churned" if row["churn_90d"] == 1 else "stayed"
        st.caption(f"Actual outcome in the 90 days after the cutoff: the customer {outcome}.")

    if st.button("Show the model's reasons (SHAP, from the API)"):
        try:
            result = api_client.predict_customer(customer.customer_payload(row, FEATURE_COLUMNS))
        except api_client.ApiError as error:
            st.error(str(error))
        else:
            st.session_state["drivers_result"] = (customer_id, result)
    saved = st.session_state.get("drivers_result")
    if saved and saved[0] == customer_id:
        render_drivers(saved[1])


def render_drivers(result: dict) -> None:
    """Bar chart and table of the features that push this customer's risk up or down."""
    drivers = customer.drivers_frame(result["drivers"])
    left, right = st.columns(2)
    left.metric("Average customer", f"{result['base_probability']:.0%}")
    right.metric("This customer", f"{result['churn_probability']:.0%}")
    chart = px.bar(
        drivers,
        x="shap",
        y="label",
        color="effect",
        orientation="h",
        color_discrete_map=customer.EFFECT_COLORS,
        labels={"shap": "Push on churn risk (SHAP, log-odds)", "label": ""},
    )
    st.plotly_chart(chart)
    st.dataframe(drivers[["feature", "value", "shap", "effect", "description"]], hide_index=True)
    st.caption(result["explanation"])
    st.caption(
        "SHAP shows how much each feature moves this customer's prediction away from the average. "
        "These are patterns the model uses, not proven causes."
    )


def render_batch_panel(customers: pd.DataFrame) -> None:
    """Upload a CSV of customers, score them through the API and download the result."""
    st.subheader("Score a file of customers")
    st.caption(
        "Upload a CSV with one customer per row, with the same columns as the customer feature table. "
        "The scoring is done by the API."
    )
    st.download_button(
        "Download an example file (20 stored customers)",
        customer.sample_csv(customers, FEATURE_COLUMNS),
        file_name="example_customers.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("CSV file", type="csv")
    explain = st.checkbox(
        "Add a plain-language explanation for each customer (slower)", value=False
    )
    if uploaded is not None and st.button("Score customers"):
        try:
            result = api_client.score_batch(uploaded.getvalue(), uploaded.name, explain)
        except api_client.ApiError as error:
            st.error(str(error))
        else:
            st.session_state["batch_result"] = customer.predictions_frame(result)
    scored = st.session_state.get("batch_result")
    if scored is None:
        return
    counts = customer.risk_counts(scored)
    first, second, third, fourth = st.columns(4)
    first.metric("Customers scored", f"{len(scored):,}")
    second.metric("High risk", f"{counts['high']:,}")
    third.metric("Moderate risk", f"{counts['moderate']:,}")
    fourth.metric("Low risk", f"{counts['low']:,}")
    st.dataframe(scored, hide_index=True)
    st.download_button(
        "Download the scored customers as CSV",
        scored.to_csv(index=False).encode("utf-8"),
        file_name="scored_customers.csv",
        mime="text/csv",
    )


def main() -> None:
    """Page layout."""
    st.title("Vantara customer insights")
    try:
        customers = load_customers()
    except SQLAlchemyError as error:
        st.error(f"Could not read the database: {error}")
        st.info("Create it first with `python -m api.load_db`.")
        st.stop()
    if customers.empty:
        st.error("The database has no scored customers. Run `python -m api.load_db`.")
        st.stop()

    view = sidebar_filters(customers)
    if view.empty:
        st.warning("No customers match the current filters.")
        st.stop()

    segmentation_tab, leaderboard_tab, revenue_tab, customer_tab, batch_tab = st.tabs(
        [
            "Segmentation",
            "Churn risk leaderboard",
            "Revenue trends",
            "Customer explanation",
            "Batch scoring",
        ]
    )
    with segmentation_tab:
        render_segmentation(view)
    with leaderboard_tab:
        render_leaderboard(view)
    with revenue_tab:
        render_revenue()
    with customer_tab:
        render_customer_panel(customers)
    with batch_tab:
        render_batch_panel(customers)


main()
