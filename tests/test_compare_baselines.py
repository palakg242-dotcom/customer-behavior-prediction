"""Tests for baseline models and the final comparison helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.models import baselines, compare


def churn_df(n: int = 240, seed: int = 0) -> pd.DataFrame:
    """Synthetic table with two learnable features and a churn label."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = (a + 0.5 * b + rng.normal(scale=0.8, size=n) > 0).astype(int)
    return pd.DataFrame({"a": a, "b": b, "churn": y, "recency_days": rng.integers(1, 400, n)})


def test_build_models() -> None:
    pipe = baselines.build_logistic(42)
    assert isinstance(pipe, Pipeline)
    assert pipe.named_steps["clf"].class_weight == "balanced"
    assert isinstance(pipe.named_steps["clf"], LogisticRegression)
    tree = baselines.build_tree(42)
    assert isinstance(tree, DecisionTreeClassifier)
    assert tree.max_depth == 5


def test_baselines_run_logs_and_saves(tmp_path, monkeypatch) -> None:
    df = churn_df()
    cfg = {"seed": 42, "recent_recency_days": 180, "churn_target": "churn"}
    calls: list[tuple] = []
    monkeypatch.setattr(baselines, "ROOT", tmp_path)
    monkeypatch.setattr(baselines, "load_modeling_config", lambda: cfg)
    monkeypatch.setattr(baselines, "load_dataset", lambda _cfg: df)
    monkeypatch.setattr(
        baselines, "split_data", lambda d, _cfg: (d.iloc[:120], d.iloc[120:200], d.iloc[200:])
    )
    monkeypatch.setattr(baselines, "make_features", lambda d, linear=False: d[["a", "b"]])
    monkeypatch.setattr(baselines, "log_run", lambda *args: calls.append(args))

    result = baselines.run()

    assert set(result["model"]) == {"logistic_regression", "decision_tree"}
    assert len(calls) == len(result)
    assert (tmp_path / "models_artifacts" / "logistic_regression.joblib").exists()
    assert (tmp_path / "models_artifacts" / "decision_tree.joblib").exists()


def test_select_churn_model_breaks_ties_by_recent_recall() -> None:
    rows = [
        ("A", "all", 0.810, 0.70, 0.8),
        ("B", "all", 0.808, 0.72, 0.8),
        ("C", "all", 0.750, 0.90, 0.9),
        ("A", "recency<=180", 0.0, 0.0, 0.40),
        ("B", "recency<=180", 0.0, 0.0, 0.70),
        ("C", "recency<=180", 0.0, 0.0, 0.95),
    ]
    table = pd.DataFrame(rows, columns=["model", "subset", "roc_auc", "precision", "recall"])
    assert compare.select_churn_model(table) == "B"


def test_select_churn_model_without_tie_takes_best_auc() -> None:
    rows = [
        ("A", "all", 0.85, 0.7, 0.8),
        ("B", "all", 0.80, 0.9, 0.9),
        ("A", "recency<=180", 0.0, 0.0, 0.1),
        ("B", "recency<=180", 0.0, 0.0, 0.9),
    ]
    table = pd.DataFrame(rows, columns=["model", "subset", "roc_auc", "precision", "recall"])
    assert compare.select_churn_model(table) == "A"


def test_select_clv_model_uses_original_scale_only() -> None:
    table = pd.DataFrame(
        {
            "model": ["ridge", "rf", "ridge", "rf"],
            "subset": ["all", "all", "all", "all"],
            "scale": ["original", "original", "log", "log"],
            "r2": [0.33, 0.28, 0.35, 0.90],
        }
    )
    assert compare.select_clv_model(table) == "ridge"


def test_to_markdown_has_header_and_rows() -> None:
    md = compare.to_markdown(pd.DataFrame({"model": ["a", "b"], "auc": [0.8, 0.7]}))
    lines = md.splitlines()
    assert lines[0] == "| model | auc |"
    assert lines[1] == "| --- | --- |"
    assert len(lines) == 4


def test_churn_table_scores_saved_models(monkeypatch) -> None:
    df = churn_df(200)
    model = LogisticRegression().fit(df[["a", "b"]], df["churn"])
    monkeypatch.setattr(compare, "CHURN_MODELS", ["m1"])
    monkeypatch.setattr(compare, "make_features", lambda d: d[["a", "b"]])
    monkeypatch.setattr(
        compare, "load_bundle", lambda _name: {"model": model, "columns": ["a", "b"]}
    )
    cfg = {"recent_recency_days": 180, "churn_target": "churn"}
    table = compare.churn_table(df, cfg)
    assert set(table["model"]) == {"m1"}
    assert "all" in set(table["subset"])
    assert table["roc_auc"].between(0, 1).all()


def test_test_evaluation_refuses_second_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(compare, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "test_results.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        compare.test_evaluation({}, force=False)


def test_validation_report_writes_tables(tmp_path, monkeypatch, capsys) -> None:
    df = churn_df(60)
    churn = pd.DataFrame(
        {
            "model": ["A", "A"],
            "subset": ["all", "recency<=180"],
            "accuracy": [0.7, 0.6],
            "precision": [0.7, 0.6],
            "recall": [0.8, 0.5],
            "f1": [0.7, 0.5],
            "roc_auc": [0.81, 0.78],
        }
    )
    clv = pd.DataFrame({"model": ["ridge"], "subset": ["all"], "scale": ["original"], "r2": [0.33]})
    monkeypatch.setattr(compare, "ROOT", tmp_path)
    monkeypatch.setattr(compare, "load_dataset", lambda _cfg: df)
    monkeypatch.setattr(compare, "split_data", lambda d, _cfg: (d, d, d))
    monkeypatch.setattr(compare, "churn_table", lambda *_a: churn.copy())
    monkeypatch.setattr(compare, "clv_table", lambda *_a: clv.copy())
    monkeypatch.setattr(compare, "search_seconds", lambda: pd.Series({"A": 1.23}))
    monkeypatch.setattr(compare, "save_roc_chart", lambda *_a: None)

    best_churn, best_clv = compare.validation_report({})

    assert (best_churn, best_clv) == ("A", "ridge")
    assert (tmp_path / "docs" / "model_comparison.csv").exists()
    assert (tmp_path / "docs" / "model_comparison.md").exists()
    assert "Test split not used" in capsys.readouterr().out
