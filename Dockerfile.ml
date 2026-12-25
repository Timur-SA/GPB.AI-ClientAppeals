FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AGENT_DB_PATH=/app/data/agent.sqlite3 \
    HF_HOME=/app/hf-cache \
    AGENT_CORPUS_DIR=/app/corpus

WORKDIR /app

COPY requirements-api.txt requirements-ml.txt ./
RUN pip install --no-cache-dir --only-binary=:all: \
      --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' \
    && pip install --no-cache-dir -r requirements-api.txt -r requirements-ml.txt \
    && useradd --system --uid 10001 --create-home appuser \
    && install -d -o appuser -g appuser /app/data /app/hf-cache /app/budget

COPY --chown=appuser:appuser pipeline ./pipeline

USER appuser
EXPOSE 8000

CMD ["uvicorn", "pipeline.agent_intake.main:app", "--host", "0.0.0.0", "--port", "8000"]
