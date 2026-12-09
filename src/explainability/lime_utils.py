"""LIME explanations for single customers (Day 15: LIME compared with SHAP).

Run from the project root:  python -m src.explainability.lime_utils --customer 12416

LIME explains one prediction by fitting a small linear model on slightly changed
copies of the customer. SHAP uses the trees of the model directly. Showing both
for the same customer checks whether the two methods point at the same reasons.
Both describe patterns the model uses, not proven causes.
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.models.common import (
    ROOT,
    load_dataset,
    load_modeling_config,
    make_features,
    split_data,
)

logger = logging.getLogger(__name__)


def rule_feature(rule: str, columns: list[str]) -> str | None:
    """Find which feature a LIME rule such as 'recency_days > 300.0' is about.

    The longest matching column name wins, so 'frequency_trend' is not mistaken
    for 'frequency'.
    """
    matches = [c for c in columns if c in rule]
    return max(matches, key=len) if matches else None


def explain_with_lime(
    model: Any,
    x_train: pd.DataFrame,
    row: pd.Series,
    num_features: int = 6,
    seed: int = 42,
    class_index: int = 1,
) -> pd.DataFrame:
    """LIME reasons for one customer: rule, weight, feature and direction."""
    from lime.lime_tabular import LimeTabularExplainer

    columns = list(x_train.columns)
    explainer = LimeTabularExplainer(
        training_data=x_train.to_numpy(dtype=float),
        feature_names=columns,
        class_names=["stays", "churns"],
        mode="classification",
        discretize_continuous=True,
        random_state=seed,
    )

    def predict(values: np.ndarray) -> np.ndarray:
        return model.predict_proba(pd.DataFrame(values, columns=columns))

    explanation = explainer.explain_instance(
        row[columns].to_numpy(dtype=float),
        predict,
        num_features=num_features,
        labels=(class_index,),
    )
    rows = [
        {
            "feature": rule_feature(rule, columns),
            "rule": rule,
            "weight": round(float(weight), 4),
            "effect": "raises" if weight > 0 else "lowers",
        }
        for rule, weight in explanation.as_list(label=class_index)
    ]
    return pd.DataFrame(rows)


def explain_with_shap(model: Any, row: pd.Series, columns: list[str], top: int = 6) -> pd.DataFrame:
    """Top SHAP contributions (log-odds) for one customer from a tree model."""
    import shap

    frame = pd.DataFrame([row[columns].to_numpy(dtype=float)], columns=columns)
    values = shap.TreeExplainer(model).shap_values(frame)
    if isinstance(values, list):
        values = values[-1]
    contrib = np.asarray(values).reshape(-1)
    out = pd.DataFrame({"feature": columns, "shap": contrib.round(4)})
    out["abs"] = out["shap"].abs()
    out = out.sort_values("abs", ascending=False).head(top).drop(columns="abs")
    return out.reset_index(drop=True)


def top_overlap(lime_table: pd.DataFrame, shap_table: pd.DataFrame) -> list[str]:
    """Features that appear in both the LIME and the SHAP top lists."""
    lime_features = {f for f in lime_table["feature"] if f}
    return sorted(lime_features & set(shap_table["feature"]))


def run(customer_id: int, model_name: str = "xgboost", num_features: int = 6) -> dict[str, Any]:
    """Explain one customer with LIME and SHAP, print both and save to docs/."""
    cfg = load_modeling_config()
    df = load_dataset(cfg)
    train, _val, _test = split_data(df, cfg)
    bundle = joblib.load(ROOT / "models_artifacts" / f"{model_name}.joblib")
    model, columns = bundle["model"], bundle["columns"]

    customer = df[df["customer_id"] == customer_id]
    if customer.empty:
        raise SystemExit(f"customer {customer_id} not found")
    row = make_features(customer)[columns].iloc[0]
    x_train = make_features(train)[columns]

    probability = float(model.predict_proba(row.to_frame().T[columns].astype(float))[0, 1])
    lime_table = explain_with_lime(model, x_train, row, num_features, int(cfg["seed"]))
    shap_table = explain_with_shap(model, row, columns, num_features)
    overlap = top_overlap(lime_table, shap_table)

    print(f"Customer {customer_id}: churn probability {probability:.3f} ({model_name})")
    print("\nLIME (local linear model)")
    print(lime_table.to_string(index=False))
    print("\nSHAP (tree model, log-odds)")
    print(shap_table.to_string(index=False))
    print(f"\nFeatures in both top lists: {', '.join(overlap) or 'none'}")

    result = {
        "customer_id": customer_id,
        "model": model_name,
        "churn_probability": round(probability, 4),
        "lime": lime_table.to_dict(orient="records"),
        "shap": shap_table.to_dict(orient="records"),
        "features_in_both": overlap,
    }
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    path = docs / f"lime_vs_shap_{customer_id}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info("saved %s", path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--customer", type=int, default=12416)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(args.customer)
