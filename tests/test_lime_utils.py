"""Tests for the LIME helpers (src/explainability/lime_utils.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.explainability import lime_utils

COLUMNS = ["a", "b", "c"]


def small_data(n: int = 200, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Three random features and a label that depends on the first two."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(n, 3)), columns=COLUMNS)
    y = (x["a"] + 0.5 * x["b"] > 0).astype(int)
    return x, y


def test_rule_feature_prefers_longest_column_name() -> None:
    columns = ["frequency", "frequency_trend", "recency_days"]
    assert lime_utils.rule_feature("frequency_trend > 0.5", columns) == "frequency_trend"
    assert lime_utils.rule_feature("recency_days <= 10.0", columns) == "recency_days"
    assert lime_utils.rule_feature("something else", columns) is None


def test_top_overlap_lists_shared_features() -> None:
    lime_table = pd.DataFrame({"feature": ["a", "b", None]})
    shap_table = pd.DataFrame({"feature": ["b", "c"]})
    assert lime_utils.top_overlap(lime_table, shap_table) == ["b"]


def test_explain_with_lime_returns_reasons() -> None:
    pytest.importorskip("lime")
    x, y = small_data()
    model = LogisticRegression().fit(x, y)
    table = lime_utils.explain_with_lime(model, x, x.iloc[0], num_features=3, seed=1)
    assert 1 <= len(table) <= 3
    assert {"feature", "rule", "weight", "effect"} <= set(table.columns)
    assert set(table["effect"]) <= {"raises", "lowers"}


def test_explain_with_shap_returns_top_features() -> None:
    xgboost = pytest.importorskip("xgboost")
    pytest.importorskip("shap")
    x, y = small_data()
    model = xgboost.XGBClassifier(n_estimators=5, max_depth=2).fit(x, y)
    table = lime_utils.explain_with_shap(model, x.iloc[0], COLUMNS, top=2)
    assert list(table.columns) == ["feature", "shap"]
    assert len(table) == 2


def _patch_run(monkeypatch, tmp_path) -> None:
    """Replace data loading and model files so run() works on tiny synthetic data."""
    x, y = small_data()
    df = x.copy()
    df["customer_id"] = np.arange(len(df))
    model = LogisticRegression().fit(x, y)
    shap_table = pd.DataFrame({"feature": ["a", "b"], "shap": [0.3, 0.1]})
    monkeypatch.setattr(lime_utils, "ROOT", tmp_path)
    monkeypatch.setattr(lime_utils, "load_modeling_config", lambda: {"seed": 42})
    monkeypatch.setattr(lime_utils, "load_dataset", lambda _cfg: df)
    monkeypatch.setattr(lime_utils, "split_data", lambda d, _cfg: (d.iloc[:150], d, d))
    monkeypatch.setattr(lime_utils, "make_features", lambda d: d[COLUMNS])
    monkeypatch.setattr(
        lime_utils.joblib, "load", lambda _path: {"model": model, "columns": COLUMNS}
    )
    monkeypatch.setattr(lime_utils, "explain_with_shap", lambda *_a, **_k: shap_table)


def test_run_saves_lime_and_shap_result(tmp_path, monkeypatch) -> None:
    pytest.importorskip("lime")
    _patch_run(monkeypatch, tmp_path)
    result = lime_utils.run(5, num_features=3)
    assert result["customer_id"] == 5
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert (tmp_path / "docs" / "lime_vs_shap_5.json").exists()


def test_run_unknown_customer_exits(tmp_path, monkeypatch) -> None:
    _patch_run(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        lime_utils.run(999999)
