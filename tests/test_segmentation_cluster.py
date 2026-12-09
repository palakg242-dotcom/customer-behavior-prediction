"""Tests for the segmentation pipeline (src/segmentation/cluster.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.segmentation import cluster


def make_df(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Synthetic customer table: one third are one-time buyers."""
    rng = np.random.default_rng(seed)
    freq = rng.integers(1, 12, n)
    freq[: n // 3] = 1
    return pd.DataFrame(
        {
            "customer_id": np.arange(n),
            "recency_days": rng.integers(1, 600, n),
            "frequency": freq,
            "monetary_total": rng.gamma(2.0, 400.0, n),
            "monetary_avg": rng.gamma(2.0, 80.0, n),
            "return_rate": rng.uniform(0, 0.3, n),
            "seasonal_concentration": rng.uniform(0.1, 1.0, n),
            "churn_90d": rng.integers(0, 2, n),
            "clv_target": rng.gamma(1.5, 300.0, n),
        }
    )


def test_one_time_mask_and_names() -> None:
    df = pd.DataFrame({"frequency": [1, 3, 1], "recency_days": [10, 50, 400]})
    assert cluster.one_time_mask(df).tolist() == [True, False, True]
    names = cluster.one_time_names(df[df["frequency"] <= 1], recent_days=180)
    assert names.tolist() == [cluster.ONE_TIME_RECENT, cluster.ONE_TIME_LAPSED]


def test_prepare_scales_and_handles_negatives() -> None:
    df = make_df()
    df.loc[0, "monetary_total"] = -50.0
    x, scaler = cluster.prepare(df)
    assert x.shape == (len(df), len(cluster.FEATURES))
    assert np.allclose(x.mean(axis=0), 0, atol=1e-6)
    assert scaler.n_features_in_ == len(cluster.FEATURES)


def test_select_k_and_best_k() -> None:
    x, _ = cluster.prepare(make_df(200))
    table = cluster.select_k(x, range(2, 5), seed=42)
    assert list(table["k"]) == [2, 3, 4]
    assert {"inertia", "silhouette", "davies_bouldin"} <= set(table.columns)
    assert cluster.best_k(table) >= cluster.MIN_K


def test_best_k_ignores_k_below_minimum() -> None:
    table = pd.DataFrame({"k": [2, 3, 4], "silhouette": [0.9, 0.5, 0.6]})
    assert cluster.best_k(table) == 4


def test_fit_gmm_returns_lowest_bic_model() -> None:
    x, _ = cluster.prepare(make_df(200))
    gmm, table = cluster.fit_gmm(x, range(2, 4), seed=42)
    assert gmm.n_components in (2, 3)
    assert len(table) == 2


REF = {
    "recency_days_median": 100,
    "frequency_median": 3,
    "monetary_total_median": 500,
    "seasonal_concentration_p75": 0.6,
    "return_rate_p90": 0.1,
}


@pytest.mark.parametrize(
    ("stats", "expected"),
    [
        (
            {
                "recency_days": 50,
                "frequency": 5,
                "monetary_total": 900,
                "seasonal_concentration": 0.2,
                "return_rate": 0.3,
            },
            "High-return buyer",
        ),
        (
            {
                "recency_days": 50,
                "frequency": 5,
                "monetary_total": 900,
                "seasonal_concentration": 0.9,
                "return_rate": 0.0,
            },
            "Seasonal gift shopper",
        ),
        (
            {
                "recency_days": 50,
                "frequency": 5,
                "monetary_total": 900,
                "seasonal_concentration": 0.2,
                "return_rate": 0.0,
            },
            "Loyal high-value",
        ),
        (
            {
                "recency_days": 200,
                "frequency": 2,
                "monetary_total": 900,
                "seasonal_concentration": 0.2,
                "return_rate": 0.0,
            },
            "Lapsed high-value",
        ),
        (
            {
                "recency_days": 200,
                "frequency": 2,
                "monetary_total": 100,
                "seasonal_concentration": 0.2,
                "return_rate": 0.0,
            },
            "Lapsed low-value",
        ),
        (
            {
                "recency_days": 50,
                "frequency": 5,
                "monetary_total": 100,
                "seasonal_concentration": 0.2,
                "return_rate": 0.0,
            },
            "High-frequency low-value",
        ),
        (
            {
                "recency_days": 50,
                "frequency": 2,
                "monetary_total": 900,
                "seasonal_concentration": 0.2,
                "return_rate": 0.0,
            },
            "Recent high-value, low-frequency",
        ),
        (
            {
                "recency_days": 50,
                "frequency": 2,
                "monetary_total": 100,
                "seasonal_concentration": 0.2,
                "return_rate": 0.0,
            },
            "Recent low-value",
        ),
    ],
)
def test_name_segment_rules(stats: dict, expected: str) -> None:
    assert cluster.name_segment(stats, REF) == expected


def test_name_all_adds_number_to_duplicate_names() -> None:
    df = pd.DataFrame(
        {
            "recency_days": [300, 300, 400, 400, 10, 10, 10, 10],
            "frequency": 2,
            "monetary_total": 100.0,
            "monetary_avg": 50.0,
            "return_rate": 0.0,
            "seasonal_concentration": 0.2,
        }
    )
    labels = np.array([0, 0, 1, 1, 2, 2, 2, 2])
    names = cluster.name_all(df, labels)
    assert names[0] == "Lapsed low-value (0)"
    assert names[1] == "Lapsed low-value (1)"
    assert names[2] == "Recent low-value"


def test_profile_table_counts_and_shares() -> None:
    df = make_df(100)
    segs = np.array(["A"] * 60 + ["B"] * 40, dtype=object)
    cfg = {"churn_target": "churn_90d", "clv_target": "clv_target"}
    table = cluster.profile_table(df, segs, cfg)
    assert table.loc["A", "customers"] == 60
    assert table["share"].sum() == pytest.approx(1.0, abs=0.01)
    assert {"churn_rate", "mean_clv_target"} <= set(table.columns)


def test_save_plots_writes_files(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cluster, "ROOT", tmp_path)
    x, _ = cluster.prepare(make_df(120))
    labels = np.array([0, 1] * 60)
    table = cluster.select_k(x, range(2, 4), seed=42)
    cluster.save_plots(x, labels, {0: "a", 1: "b"}, table)
    assert (tmp_path / "docs" / "kmeans_k_selection.png").exists()
    assert (tmp_path / "docs" / "segments_pca.png").exists()


def test_run_end_to_end_on_synthetic_data(tmp_path, monkeypatch) -> None:
    df = make_df()
    cfg = {
        "seed": 42,
        "recent_recency_days": 180,
        "churn_target": "churn_90d",
        "clv_target": "clv_target",
    }
    monkeypatch.setattr(cluster, "ROOT", tmp_path)
    monkeypatch.setattr(cluster, "load_modeling_config", lambda: cfg)
    monkeypatch.setattr(cluster, "load_dataset", lambda _cfg: df)
    (tmp_path / "data" / "processed").mkdir(parents=True)

    profiles = cluster.run()

    out = pd.read_csv(tmp_path / "data" / "processed" / "customer_segments.csv")
    assert len(out) == len(df)
    assert out["segment_name"].notna().all()
    assert {cluster.ONE_TIME_RECENT, cluster.ONE_TIME_LAPSED} & set(profiles.index)
    assert (tmp_path / "docs" / "segment_profiles.csv").exists()
    assert (tmp_path / "models_artifacts" / "kmeans_segments.joblib").exists()
