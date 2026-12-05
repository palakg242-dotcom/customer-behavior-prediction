"""Tests for the customer explanation and batch scoring helpers and for the API client."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd
import pytest

from frontend import api_client, customer

FEATURES = ["recency_days", "frequency", "monetary_total", "return_rate"]


def stored_customers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [10, 11, 12, 13, 14],
            "country": ["United Kingdom", "Germany", "France", "EIRE", "Spain"],
            "recency_days": [5.0, 100.0, 200.0, 300.0, 400.0],
            "frequency": [9.0, 5.0, 3.0, 2.0, 1.0],
            "monetary_total": [900.0, 500.0, 300.0, 200.0, 100.0],
            "return_rate": [0.0, 0.1, np.nan, 0.0, 0.2],
            "churn_probability": [0.10, 0.40, 0.60, 0.80, 0.95],
        }
    )


def test_customer_payload_has_plain_python_types_and_skips_missing_values() -> None:
    row = stored_customers().iloc[2]
    payload = customer.customer_payload(row, FEATURES)
    assert payload["customer_id"] == 12 and isinstance(payload["customer_id"], int)
    assert payload["country"] == "France"
    assert "return_rate" not in payload  # a missing value lets the API default apply
    assert type(payload["recency_days"]) is float and payload["frequency"] == 3.0


def test_drivers_are_sorted_so_the_strongest_is_on_top_of_a_bar_chart() -> None:
    drivers = [
        {"feature": "a", "value": 1.0, "shap": 0.1, "effect": "raises", "description": "x"},
        {"feature": "b", "value": 2.5, "shap": -0.9, "effect": "lowers", "description": "y"},
        {"feature": "c", "value": 3.0, "shap": 0.5, "effect": "raises", "description": "z"},
    ]
    frame = customer.drivers_frame(drivers)
    assert frame["feature"].tolist() == ["a", "c", "b"]  # ascending by |SHAP|: last bar is on top
    assert frame["label"].iloc[-1] == "b = 2.5"
    assert customer.drivers_frame([]).empty


def test_predictions_frame_drops_the_explanation_column_when_it_was_not_requested() -> None:
    rows = [
        {
            "row": 1,
            "customer_id": 10,
            "churn_probability": 0.2,
            "risk_level": "low",
            "explanation": None,
        },
        {
            "row": 2,
            "customer_id": 11,
            "churn_probability": 0.8,
            "risk_level": "high",
            "explanation": None,
        },
    ]
    assert "explanation" not in customer.predictions_frame({"predictions": rows}).columns
    rows[0]["explanation"] = "text"
    assert "explanation" in customer.predictions_frame({"predictions": rows}).columns


def test_risk_counts_always_list_all_three_levels() -> None:
    frame = pd.DataFrame({"risk_level": ["high", "high", "low"]})
    counts = customer.risk_counts(frame)
    assert counts.to_dict() == {"low": 1, "moderate": 0, "high": 2}


def test_sample_csv_is_a_valid_upload_with_the_right_columns() -> None:
    data = customer.sample_csv(stored_customers(), FEATURES, rows=3)
    frame = pd.read_csv(io.BytesIO(data))
    assert list(frame.columns) == ["customer_id", "country", *FEATURES]
    assert len(frame) == 3
    assert (
        len(pd.read_csv(io.BytesIO(customer.sample_csv(stored_customers(), FEATURES, rows=50))))
        == 5
    )


def test_example_customers_are_the_extremes_and_a_typical_one() -> None:
    examples = customer.example_customers(stored_customers())
    assert examples == {"highest": 14, "typical": 12, "lowest": 10}


class FakeResponse:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    """Stands in for httpx.Client: records the calls and returns a prepared response."""

    def __init__(self, response: FakeResponse | Exception) -> None:
        self.response = response
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def _answer(self, method: str, url: str, kwargs: dict[str, Any]) -> FakeResponse:
        self.calls.append((method, url, kwargs))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        return self._answer("get", url, kwargs)

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        return self._answer("post", url, kwargs)


def test_predict_customer_posts_the_payload_to_the_api() -> None:
    session = FakeSession(FakeResponse(200, {"churn_probability": 0.7}))
    result = api_client.predict_customer({"customer_id": 1}, "http://api:8000/", session)
    assert result == {"churn_probability": 0.7}
    method, url, kwargs = session.calls[0]
    assert (method, url) == ("post", "http://api:8000/predict") and kwargs["json"] == {
        "customer_id": 1
    }


def test_batch_scoring_sends_the_file_and_the_explain_flag() -> None:
    session = FakeSession(FakeResponse(200, {"rows_scored": 1, "predictions": []}))
    api_client.score_batch(b"a,b\n1,2\n", "in.csv", True, "http://api:8000", session)
    _, url, kwargs = session.calls[0]
    assert url == "http://api:8000/predict/batch"
    assert kwargs["params"] == {"explain": "true"}
    assert kwargs["files"]["file"] == ("in.csv", b"a,b\n1,2\n", "text/csv")


def test_api_errors_become_readable_messages() -> None:
    with pytest.raises(api_client.ApiError) as text_error:
        api_client.check_health(
            "http://api", FakeSession(FakeResponse(422, {"detail": "missing columns: x"}))
        )
    assert "missing columns: x" in str(text_error.value)
    detail = ["CSV line 3: frequency: bad", "CSV line 5: country: bad"]
    with pytest.raises(api_client.ApiError) as list_error:
        api_client.check_health("http://api", FakeSession(FakeResponse(422, {"detail": detail})))
    assert "CSV line 3" in str(list_error.value) and "CSV line 5" in str(list_error.value)
    with pytest.raises(api_client.ApiError) as bare_error:
        api_client.check_health("http://api", FakeSession(FakeResponse(500, ValueError("no json"))))
    assert "HTTP 500" in str(bare_error.value)


def test_unreachable_api_gives_instructions_to_start_it() -> None:
    session = FakeSession(ConnectionError("refused"))
    with pytest.raises(api_client.ApiError) as error:
        api_client.predict_customer({}, "http://127.0.0.1:9", session)
    assert "uvicorn api.main:app" in str(error.value)
    assert "ConnectionError: refused" in str(error.value)  # the real reason is shown


def test_a_system_proxy_is_not_used_for_an_api_on_this_computer() -> None:
    assert api_client.is_local("http://127.0.0.1:8000/predict")
    assert api_client.is_local("http://localhost:8000")
    assert not api_client.is_local("https://api.example.com")


def test_api_url_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_URL", "http://example:9000/")
    assert api_client.api_url() == "http://example:9000"
    monkeypatch.delenv("API_URL")
    assert api_client.api_url() == "http://127.0.0.1:8000"
