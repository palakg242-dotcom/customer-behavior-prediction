# One image for the API, the dashboard and the data-loading job (see docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-docker.txt ./
RUN pip install --upgrade pip && pip install -r requirements-docker.txt

COPY api ./api
COPY frontend ./frontend
COPY src ./src
COPY config ./config
COPY models_artifacts ./models_artifacts
COPY data/processed ./data/processed
COPY docs ./docs

RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
