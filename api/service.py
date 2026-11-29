"""The model service: loads the churn model once and scores customers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
import yaml

from api.schemas.customer import CustomerFeatures, Driver
from api.settings import ROOT, model_dir
from src.explainability.explain_text import (
    describe_feature,
    explain_customer,
    load_explanation_config,
    risk_level,
)
from src.explainability.shap_utils import as_2d, top_drivers
from src.models.common import make_features

logger = logging.getLogger(__name__)
MODEL_NAME = "xgboost"


class ModelService:
    """XGBoost churn model plus its SHAP explainer, loaded once at start-up."""

    def __init__(self, directory: Path | None = None) -> None:
        bundle = joblib.load((directory or model_dir()) / f"{MODEL_NAME}.joblib")
        self.model = bundle["model"]
        self.columns: list[str] = list(bundle["columns"])
        self.explainer = shap.TreeExplainer(self.model)
        self.config = load_explanation_config()
        logger.info("loaded %s with %d features", MODEL_NAME, len(self.columns))

    def feature_frame(self, rows: list[CustomerFeatures]) -> pd.DataFrame:
        """Model input (one row per customer) in the column order of training."""
        data = pd.DataFrame([r.model_dump(exclude={"customer_id"}) for r in rows])
        return make_features(data)[self.columns].reset_index(drop=True)

    def probabilities(self, x: pd.DataFrame) -> np.ndarray:
        """Churn probability for each row."""
        return self.model.predict_proba(x)[:, 1]

    def _explain(self, x: pd.DataFrame, k: int) -> tuple[np.ndarray, list[list[dict]]]:
        values, base = as_2d(self.explainer(x))
        base_proba = 1.0 / (1.0 + np.exp(-base))
        drivers = [top_drivers(values[i], self.columns, x.iloc[i], k) for i in range(len(x))]
        return base_proba, drivers

    def predict_one(self, row: CustomerFeatures) -> dict[str, Any]:
        """Probability, risk level, top drivers and a plain-language explanation."""
        x = self.feature_frame([row])
        proba = float(self.probabilities(x)[0])
        base_proba, raw = self._explain(x, int(self.config["drivers"]))
        drivers = [
            Driver(
                feature=d["feature"],
                value=d["value"],
                shap=d["shap"],
                effect="raises" if d["shap"] > 0 else "lowers",
                description=describe_feature(d["feature"], d["value"]),
            )
            for d in raw[0]
        ]
        return {
            "customer_id": row.customer_id,
            "churn_probability": round(proba, 4),
            "risk_level": risk_level(proba, self.config),
            "base_probability": round(float(base_proba[0]), 4),
            "drivers": drivers,
            "explanation": explain_customer(
                row.customer_id, proba, float(base_proba[0]), raw[0], self.config
            ),
            "model_name": MODEL_NAME,
        }

    def predict_many(
        self, rows: list[CustomerFeatures], explain: bool = False
    ) -> list[dict[str, Any]]:
        """Score many customers; explanations are optional because they cost time."""
        x = self.feature_frame(rows)
        proba = self.probabilities(x)
        explanations: list[str | None] = [None] * len(rows)
        if explain:
            base_proba, raw = self._explain(x, int(self.config["drivers"]))
            explanations = [
                explain_customer(
                    rows[i].customer_id,
                    float(proba[i]),
                    float(base_proba[i]),
                    raw[i],
                    self.config,
                )
                for i in range(len(rows))
            ]
        return [
            {
                "row": i + 1,
                "customer_id": rows[i].customer_id,
                "churn_probability": round(float(proba[i]), 4),
                "risk_level": risk_level(float(proba[i]), self.config),
                "explanation": explanations[i],
            }
            for i in range(len(rows))
        ]

    def metadata(self) -> dict[str, Any]:
        """Description of the loaded model and the setting it was built for."""
        features = {}
        config_path = ROOT / "config" / "config.yaml"
        if config_path.exists():
            with config_path.open(encoding="utf-8") as fh:
                features = (yaml.safe_load(fh) or {}).get("features", {})
        test_path = ROOT / "docs" / "test_results.json"
        test_metrics = None
        if test_path.exists():
            test_metrics = (
                json.loads(test_path.read_text(encoding="utf-8")).get("churn_test", {}).get("all")
            )
        best = getattr(self.model, "best_iteration", None)
        cutoff = features.get("cutoff_date")
        return {
            "model_name": MODEL_NAME,
            "model_class": type(self.model).__name__,
            "n_features": len(self.columns),
            "feature_names": self.columns,
            "trees_used": None if best is None else int(best) + 1,
            "cutoff_date": None if cutoff is None else str(cutoff),
            "horizon_days": features.get("horizon_days"),
            "risk_thresholds": {
                "high_risk_at": float(self.config["high_risk_at"]),
                "low_risk_at": float(self.config["low_risk_at"]),
            },
            "test_metrics": test_metrics,
            "libraries": {
                "xgboost": xgboost.__version__,
                "scikit-learn": sklearn.__version__,
                "shap": shap.__version__,
            },
        }
