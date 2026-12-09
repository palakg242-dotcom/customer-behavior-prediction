"""Checks of the Docker files that run without Docker (structure, paths, secrets)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
SERVICES = COMPOSE["services"]


def _script():
    path = ROOT / "scripts" / "make_docker_requirements.py"
    spec = importlib.util.spec_from_file_location("make_docker_requirements", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_requirements_selection_pins_only_the_wanted_packages() -> None:
    script = _script()
    lines = [
        "# a comment",
        "numpy==2.5.4",
        "Scikit_Learn==1.9.1",
        "torch==2.15.0",
        "pandas==3.1.1 ; python_version >= '3.9'",
    ]
    pins, missing = script.select_requirements(
        lines, ["numpy", "scikit-learn", "pandas", "fastapi"]
    )
    assert pins == ["numpy==2.5.4", "pandas==3.1.1", "Scikit_Learn==1.9.1"]
    assert missing == ["fastapi"]


def test_heavy_deep_learning_packages_are_not_installed_in_the_image() -> None:
    script = _script()
    assert "torch" not in script.WANTED and "lime" not in script.WANTED
    assert any(name.startswith("psycopg2") for name in script.EXTRA)
    for needed in ("xgboost", "scikit-learn", "shap", "fastapi", "streamlit"):
        assert needed in script.WANTED


def test_generated_requirements_pin_the_libraries_the_model_needs() -> None:
    text = (ROOT / "requirements-docker.txt").read_text(encoding="utf-8")
    for package in ("xgboost", "scikit-learn", "shap", "fastapi", "sqlalchemy", "streamlit"):
        assert re.search(rf"^{package}==", text, flags=re.IGNORECASE | re.MULTILINE), package
    assert "psycopg2-binary" in text
    assert "torch" not in text.lower()


def test_compose_has_database_loader_api_and_dashboard() -> None:
    assert set(SERVICES) == {"db", "loader", "api", "dashboard"}
    assert "pgdata" in COMPOSE["volumes"]


def test_the_three_app_services_share_one_image_built_from_the_dockerfile() -> None:
    for name in ("loader", "api", "dashboard"):
        assert SERVICES[name]["build"] == "."
        assert SERVICES[name]["image"] == "vantara-app:latest"


def test_services_start_in_the_right_order() -> None:
    assert SERVICES["loader"]["depends_on"]["db"]["condition"] == "service_healthy"
    api_wait = SERVICES["api"]["depends_on"]["loader"]["condition"]
    assert api_wait == "service_completed_successfully"
    assert SERVICES["dashboard"]["depends_on"]["api"]["condition"] == "service_healthy"
    assert "healthcheck" in SERVICES["db"] and "healthcheck" in SERVICES["api"]


def test_dashboard_talks_to_the_api_and_database_by_service_name() -> None:
    environment = SERVICES["dashboard"]["environment"]
    assert environment["API_URL"] == "http://api:8000"
    for name in ("loader", "api", "dashboard"):
        url = SERVICES[name]["environment"]["DATABASE_URL"]
        assert url.startswith("postgresql+psycopg2://") and "@db:5432/" in url


def test_ports_are_published_for_the_api_and_the_dashboard_only() -> None:
    assert SERVICES["api"]["ports"] == ["8000:8000"]
    assert SERVICES["dashboard"]["ports"] == ["8501:8501"]
    assert "ports" not in SERVICES["db"]  # the database stays inside the network


def test_the_database_password_comes_from_the_environment() -> None:
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "${POSTGRES_PASSWORD" in text
    assert "POSTGRES_PASSWORD=" not in text


def test_dockerfile_copies_only_paths_that_exist() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    copies = [line.split()[1:] for line in dockerfile.splitlines() if line.startswith("COPY ")]
    assert copies
    for tokens in copies:
        for source in tokens[:-1]:
            assert (ROOT / source.rstrip("/")).exists(), f"COPY source missing: {source}"


def test_dockerfile_runs_as_a_normal_user_and_starts_the_api() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert dockerfile.startswith("# One image") or "FROM python:3.12" in dockerfile
    assert "FROM python:3.12-slim" in dockerfile
    assert re.search(r"^USER appuser$", dockerfile, flags=re.MULTILINE)
    assert "uvicorn" in dockerfile and "api.main:app" in dockerfile
    assert ".env" not in dockerfile


def test_dockerignore_keeps_secrets_and_bulky_files_out_of_the_image() -> None:
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for pattern in (".env", ".venv", ".git", "data/raw", "data/interim", "notebooks"):
        assert pattern in lines, pattern
    assert "!models_artifacts/xgboost.joblib" in lines
    assert "!docs/test_results.json" in lines


def test_env_file_is_ignored_by_git_and_an_example_is_provided() -> None:
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in [line.strip() for line in ignored]
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "POSTGRES_PASSWORD=" in example
