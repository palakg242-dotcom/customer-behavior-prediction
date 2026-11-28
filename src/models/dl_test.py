"""Week 3 wrap-up: ANN and LSTM next to the classical models, and a one-time test run.

Step A (validation data only, safe to repeat):
    python -m src.models.dl_test

    Puts all eight churn models in one validation table and applies the same
    selection rule as in Week 2. The test split is not touched.

Step B (uses the test split, once):
    python -m src.models.dl_test --evaluate-test

    Scores the ANN and the LSTM on the test split (with the XGBoost test result
    from Week 2 beside them) and the autoencoder's flag rate on the test split.
    The script refuses to run a second time unless --force is given.

The production model stays the one chosen in Week 2 unless the selection rule on
the validation table picks a different one, and then the report must say so.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.features.sequences import build_sequences, load_feature_settings
from src.models.common import (
    ROOT,
    evaluate_two_views,
    load_dataset,
    load_modeling_config,
    make_features,
    split_data,
)
from src.models.compare import churn_table, load_bundle, select_churn_model, to_markdown
from src.models.lstm import load_orders

logger = logging.getLogger(__name__)


def to_rows(views: dict[str, dict[str, dict[str, float]]]) -> pd.DataFrame:
    """Flatten {model: {subset: metrics}} into one table row per model and subset."""
    rows = []
    for model, subsets in views.items():
        for subset, metrics in subsets.items():
            rows.append({"model": model, "subset": subset, **metrics})
    return pd.DataFrame(rows)


def dl_views(
    df: pd.DataFrame, cfg: dict[str, Any], orders: pd.DataFrame
) -> dict[str, dict[str, dict[str, float]]]:
    """ANN and LSTM metrics on the rows of ``df``."""
    max_rec = int(cfg["recent_recency_days"])
    y, recency = df[cfg["churn_target"]], df["recency_days"]
    ann, lstm = load_bundle("ann"), load_bundle("lstm")
    sequences = build_sequences(
        orders, df["customer_id"].astype("int64").to_numpy(), lstm["max_len"]
    )
    return {
        "ann": evaluate_two_views(
            ann["model"], make_features(df)[ann["columns"]], y, recency, max_rec
        ),
        "lstm": evaluate_two_views(lstm["model"], sequences, y, recency, max_rec),
    }


def validation_report(cfg: dict[str, Any], orders: pd.DataFrame) -> str:
    """Step A: one validation table for all eight churn models."""
    df = load_dataset(cfg)
    _train, val, _test = split_data(df, cfg)
    val = val.reset_index(drop=True)
    table = pd.concat(
        [churn_table(val, cfg), to_rows(dl_views(val, cfg, orders))],
        ignore_index=True,
    ).round(3)
    best = select_churn_model(table)

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    table.to_csv(docs / "model_comparison_with_dl.csv", index=False)
    ordered = table.sort_values(["subset", "roc_auc"], ascending=False)
    (docs / "model_comparison_with_dl.md").write_text(
        "## Churn models incl. ANN and LSTM (validation split)\n\n" + to_markdown(ordered) + "\n",
        encoding="utf-8",
    )
    cols = ["model", "accuracy", "precision", "recall", "f1", "roc_auc"]
    overall = table[table["subset"] == "all"].sort_values("roc_auc", ascending=False)
    print("All churn models, ranked by validation ROC-AUC (all customers)")
    print(overall[cols].to_string(index=False))
    recent = table[table["subset"] != "all"].sort_values("recall", ascending=False)
    print("\nRecently active customers only (recency <= 180)")
    print(recent[cols].to_string(index=False))
    print(f"\nSelection rule picks: {best}")
    print("Test split not used in this step.")
    return best


def run_test_step(cfg: dict[str, Any], orders: pd.DataFrame, force: bool) -> dict:
    """Step B: ANN, LSTM and autoencoder on the test split, once."""
    path = ROOT / "docs" / "dl_test_results.json"
    if path.exists() and not force:
        raise SystemExit(
            "docs/dl_test_results.json already exists: the test split was already "
            "used for these models. Use --force only with a real reason, and say "
            "so in the report."
        )
    best = validation_report(cfg, orders)
    df = load_dataset(cfg)
    _train, _val, test = split_data(df, cfg)
    test = test.reset_index(drop=True)

    views = dl_views(test, cfg, orders)
    xgb_test = json.loads((ROOT / "docs" / "test_results.json").read_text())
    views["xgboost"] = xgb_test["churn_test"]

    detector = load_bundle("autoencoder")["model"]
    scores = detector.score(test)
    flagged = scores > detector.threshold
    anomaly = {
        "threshold": float(detector.threshold),
        "test_customers": len(test),
        "flagged": int(flagged.sum()),
        "flag_rate": float(flagged.mean()),
    }
    result = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selection_rule_picks_on_validation": best,
        "churn_test": {
            model: {s: {k: round(float(v), 4) for k, v in m.items()} for s, m in subsets.items()}
            for model, subsets in views.items()
        },
        "autoencoder_test": anomaly,
    }
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    cols = ["model", "subset", "accuracy", "precision", "recall", "f1", "roc_auc"]
    print("\n=== TEST SET (used once for ANN, LSTM, autoencoder) ===")
    print(to_rows(views)[cols].round(3).to_string(index=False))
    print(
        f"\nAutoencoder: {anomaly['flagged']} of {anomaly['test_customers']} test "
        f"customers flagged ({anomaly['flag_rate']:.2%}), "
        f"threshold {anomaly['threshold']:.3f}"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_modeling_config()
    order_table = load_orders(load_feature_settings())
    if args.evaluate_test:
        run_test_step(config, order_table, force=args.force)
    else:
        validation_report(config, order_table)
