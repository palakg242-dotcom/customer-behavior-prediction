"""Measure the response time of the API (PRD target: 95th percentile under 400 ms).

Run from the project root:  python -m api.benchmark
"""

from __future__ import annotations

import io
import statistics
import time

import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from api.schemas.fields import ALLOWED_COLUMNS
from api.settings import ROOT

TARGET_MS = 400.0


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def main(n_requests: int = 200, batch_rows: int = 1000) -> None:
    """Time single predictions, a batch upload and the health check."""
    features = pd.read_csv(ROOT / "data" / "processed" / "customer_features.csv")
    features = features[[c for c in features.columns if c in ALLOWED_COLUMNS]]
    payloads = features.head(n_requests).to_dict(orient="records")
    with TestClient(app) as client:
        client.post("/predict", json=payloads[0])  # warm-up
        single = []
        for payload in payloads:
            start = time.perf_counter()
            response = client.post("/predict", json=payload)
            single.append((time.perf_counter() - start) * 1000)
            assert response.status_code == 200, response.text
        buffer = io.StringIO()
        features.head(batch_rows).to_csv(buffer, index=False)
        start = time.perf_counter()
        batch = client.post("/predict/batch", files={"file": ("customers.csv", buffer.getvalue())})
        batch_ms = (time.perf_counter() - start) * 1000
        assert batch.status_code == 200, batch.text
        start = time.perf_counter()
        client.get("/health")
        health_ms = (time.perf_counter() - start) * 1000

    p95 = _percentile(single, 0.95)
    print(f"POST /predict ({len(single)} requests, with explanation)")
    print(f"  median {statistics.median(single):.1f} ms | 95th percentile {p95:.1f} ms")
    verdict = "MET" if p95 < TARGET_MS else "NOT MET"
    print(f"  slowest {max(single):.1f} ms | target {TARGET_MS:.0f} ms: {verdict}")
    rows = batch.json()["rows_scored"]
    print(f"POST /predict/batch ({rows} rows): {batch_ms:.0f} ms")
    print(f"GET /health: {health_ms:.1f} ms")


if __name__ == "__main__":
    main()
