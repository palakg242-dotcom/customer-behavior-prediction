"""Tests for the LIME helpers (src/explainability/lime_utils.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.explainability import lime_utils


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
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
    y = (x["a"] + 0.5 * x["b"] > 0).astype(int)
    model = LogisticRegression().fit(x, y)
    table = lime_utils.explain_with_lime(model, x, x.iloc[0], num_features=3, seed=1)
    assert 1 <= len(table) <= 3
    assert {"feature", "rule", "weight", "effect"} <= set(table.columns)
    assert set(table["effect"]) <= {"raises", "lowers"}
