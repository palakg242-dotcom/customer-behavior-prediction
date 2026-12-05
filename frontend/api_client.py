"""Small client for the prediction API (the dashboard never runs the model itself).

The HTTP session is injectable, so the tests use a fake session and need no running server.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlparse

DEFAULT_API_URL = "http://127.0.0.1:8000"
_TIMEOUT_SECONDS = 120.0


class ApiError(Exception):
    """The API cannot be reached or answered with an error. The message is meant for the user."""


def api_url() -> str:
    """Address of the API (environment variable API_URL, default: the local server)."""
    return os.environ.get("API_URL", DEFAULT_API_URL).rstrip("/")


def is_local(url: str) -> bool:
    """True if the URL points to this computer (localhost, 127.0.0.1 or ::1)."""
    host = urlparse(url).hostname or ""
    return host in {"localhost", "127.0.0.1", "::1"}


def _new_session(url: str) -> Any:
    try:
        import httpx  # imported here so the helpers can be tested without it
    except ImportError as exc:
        raise ApiError(
            "The `httpx` package is missing. Install it with `uv pip install httpx`."
        ) from exc
    # A proxy configured in Windows must not be used for an API on this computer.
    return httpx.Client(timeout=_TIMEOUT_SECONDS, trust_env=not is_local(url))


def error_message(response: Any) -> str:
    """Turn an error response of the API into one readable sentence."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, list):
        parts = [d if isinstance(d, str) else str(d.get("msg", d)) for d in detail]
        return "; ".join(parts)
    if detail:
        return str(detail)
    return f"HTTP {response.status_code}"


def _request(method: str, path: str, base_url: str | None, session: Any, **kwargs: Any) -> Any:
    url = f"{(base_url or api_url()).rstrip('/')}{path}"
    own_session = session is None
    client = session if session is not None else _new_session(url)
    try:
        response = getattr(client, method)(url, **kwargs)
    except Exception as exc:
        raise ApiError(
            f"Cannot reach the API at {url} ({type(exc).__name__}: {exc}). Start it in another "
            "terminal with `uvicorn api.main:app` and try again."
        ) from exc
    finally:
        if own_session and hasattr(client, "close"):
            client.close()
    if response.status_code != 200:
        raise ApiError(f"The API answered with an error: {error_message(response)}")
    return response.json()


def check_health(base_url: str | None = None, session: Any = None) -> dict[str, Any]:
    """GET /health."""
    result: dict[str, Any] = _request("get", "/health", base_url, session)
    return result


def predict_customer(
    payload: dict[str, Any], base_url: str | None = None, session: Any = None
) -> dict[str, Any]:
    """POST /predict for one customer: probability, risk level, drivers and explanation."""
    result: dict[str, Any] = _request("post", "/predict", base_url, session, json=payload)
    return result


def score_batch(
    csv_bytes: bytes,
    filename: str = "customers.csv",
    explain: bool = False,
    base_url: str | None = None,
    session: Any = None,
) -> dict[str, Any]:
    """POST /predict/batch with a CSV file."""
    result: dict[str, Any] = _request(
        "post",
        "/predict/batch",
        base_url,
        session,
        files={"file": (filename, csv_bytes, "text/csv")},
        params={"explain": str(explain).lower()},
    )
    return result
