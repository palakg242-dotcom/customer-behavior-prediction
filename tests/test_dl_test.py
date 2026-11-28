"""Tests for the Week 3 comparison and the once-only test guard."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import pandas as pd

from src.models import dl_test


def test_to_rows_flattens_models_and_subsets() -> None:
    views = {
        "ann": {"all": {"roc_auc": 0.8}, "recency<=180": {"roc_auc": 0.7}},
        "lstm": {"all": {"roc_auc": 0.79}},
    }
    table = dl_test.to_rows(views)
    assert list(table["model"]) == ["ann", "ann", "lstm"]
    assert list(table["subset"]) == ["all", "recency<=180", "all"]
    assert table.loc[0, "roc_auc"] == 0.8


def test_second_test_run_is_refused(tmp_path, monkeypatch) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "dl_test_results.json").write_text("{}")
    monkeypatch.setattr(dl_test, "ROOT", tmp_path)
    with pytest.raises(SystemExit) as stop:
        dl_test.run_test_step({}, pd.DataFrame(), force=False)
    assert "already" in str(stop.value)
