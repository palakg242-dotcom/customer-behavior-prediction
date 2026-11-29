"""Tests of the API: validation, predictions, batch upload and stored customers."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from api.db import get_engine, init_db
from api.load_db import write_tables
from api.main import app
from api.schemas.batch import csv_to_records
from api.schemas.customer import CustomerFeatures
from api.schemas.fields import ALLOWED_COLUMNS, REQUIRED_COLUMNS
from api.settings import ROOT
from api.tables import build_tables

DATA = ROOT / "data" / "processed"
FEATURES = pd.read_csv(DATA / "customer_features.csv")
PAYLOAD_COLUMNS = [c for c in FEATURES.columns if c in ALLOWED_COLUMNS]


def _payload(index: int = 0) -> dict:
    row = FEATURES.iloc[index][PAYLOAD_COLUMNS].to_dict()
    row["customer_id"] = int(row["customer_id"])
    return {k: v for k, v in row.items() if pd.notna(v)}


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory):
    """A client whose database holds all scored customers."""
    db_file = tmp_path_factory.mktemp("db") / "api_test.db"
    url = f"sqlite:///{db_file.as_posix()}"
    engine = get_engine(url)
    init_db(engine, recreate=True)
    write_tables(engine, build_tables(DATA))
    engine.dispose()
    patcher = pytest.MonkeyPatch()
    patcher.setenv("DATABASE_URL", url)
    with TestClient(app) as test_client:
        yield test_client
    patcher.undo()


def test_schema_fields_match_the_column_lists() -> None:
    fields = set(CustomerFeatures.model_fields)
    assert fields == set(ALLOWED_COLUMNS)
    assert set(REQUIRED_COLUMNS) <= fields


def test_every_stored_customer_passes_the_input_checks() -> None:
    buffer = io.StringIO()
    FEATURES.to_csv(buffer, index=False)
    records = csv_to_records(buffer.getvalue().encode(), max_rows=100000)
    for record in records:
        CustomerFeatures(**record)
    assert len(records) == len(FEATURES)


def test_health_reports_model_and_database(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["database_connected"] is True


def test_metadata_describes_the_model(client: TestClient) -> None:
    body = client.get("/model/metadata").json()
    assert body["model_name"] == "xgboost"
    assert body["n_features"] == len(body["feature_names"]) > 10
    limits = body["risk_thresholds"]
    assert limits["low_risk_at"] < limits["high_risk_at"]


def test_predict_returns_probability_risk_and_reasons(client: TestClient) -> None:
    payload = _payload()
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_level"] in {"low", "moderate", "high"}
    assert len(body["drivers"]) == 3
    assert body["explanation"].startswith(f"Customer {payload['customer_id']} has a")
    payload.pop("customer_id")
    anonymous = client.post("/predict", json=payload).json()
    assert anonymous["explanation"].startswith("This customer has a")


def test_predict_matches_the_stored_batch_prediction(client: TestClient) -> None:
    for index in (0, 1, 2):
        payload = _payload(index)
        live = client.post("/predict", json=payload).json()["churn_probability"]
        stored = client.get(f"/customers/{payload['customer_id']}").json()
        assert abs(live - stored["churn_probability"]) < 1e-3


@pytest.mark.parametrize(
    "change",
    [
        {"recency_days": -5},
        {"seasonal_concentration": 3},
        {"frequency": "many"},
        {"unknown_field": 1},
    ],
)
def test_predict_rejects_invalid_input(client: TestClient, change: dict) -> None:
    response = client.post("/predict", json={**_payload(), **change})
    assert response.status_code == 422


def test_predict_rejects_a_missing_required_field(client: TestClient) -> None:
    payload = _payload()
    payload.pop("recency_days")
    assert client.post("/predict", json=payload).status_code == 422


def _csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode()


def test_batch_scores_every_row(client: TestClient) -> None:
    files = {"file": ("customers.csv", _csv(FEATURES.head(20)))}
    response = client.post("/predict/batch", files=files)
    assert response.status_code == 200
    body = response.json()
    assert body["rows_scored"] == 20
    assert body["predictions"][0]["explanation"] is None
    with_text = client.post(
        "/predict/batch?explain=true", files={"file": ("c.csv", _csv(FEATURES.head(3)))}
    ).json()
    assert with_text["predictions"][0]["explanation"].startswith("Customer ")


def test_batch_can_return_a_csv_download(client: TestClient) -> None:
    files = {"file": ("customers.csv", _csv(FEATURES.head(5)))}
    response = client.post("/predict/batch?as_csv=true", files=files)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert len(pd.read_csv(io.StringIO(response.text))) == 5


def test_batch_rejects_missing_columns_and_empty_files(client: TestClient) -> None:
    broken = FEATURES.head(3).drop(columns=["recency_days"])
    response = client.post("/predict/batch", files={"file": ("c.csv", _csv(broken))})
    assert response.status_code == 422
    assert "recency_days" in response.json()["detail"]
    empty = client.post("/predict/batch", files={"file": ("c.csv", b"")})
    assert empty.status_code == 422


def test_batch_reports_invalid_values_by_line(client: TestClient) -> None:
    bad = FEATURES.head(3).copy()
    bad.loc[bad.index[1], "recency_days"] = -1
    response = client.post("/predict/batch", files={"file": ("c.csv", _csv(bad))})
    assert response.status_code == 422
    assert "CSV line 3" in response.json()["detail"][0]


def test_batch_respects_the_row_limit(client: TestClient, monkeypatch) -> None:
    monkeypatch.setenv("MAX_BATCH_ROWS", "5")
    response = client.post("/predict/batch", files={"file": ("c.csv", _csv(FEATURES.head(6)))})
    assert response.status_code == 422
    assert "limit" in response.json()["detail"]


def test_customer_lookup_returns_prediction_and_segment(client: TestClient) -> None:
    customer_id = int(FEATURES.iloc[0]["customer_id"])
    body = client.get(f"/customers/{customer_id}").json()
    assert body["customer_id"] == customer_id
    assert body["risk_level"] in {"low", "moderate", "high"}
    assert body["segment_name"]
    assert isinstance(body["is_anomaly"], bool)


def test_unknown_customer_is_a_404(client: TestClient) -> None:
    assert client.get("/customers/999999999").status_code == 404


def test_missing_database_tables_give_a_503(tmp_path: Path, monkeypatch) -> None:
    empty_db = (tmp_path / "empty.db").as_posix()
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{empty_db}")
    with TestClient(app) as empty_client:
        assert empty_client.get("/health").json()["database_connected"] is True
        assert empty_client.get("/customers/1").status_code == 503
