FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AGENT_DB_PATH=/app/data/agent.sqlite3

WORKDIR /app

COPY requirements-api.txt ./requirements-api.txt
RUN pip install --no-cache-dir -r requirements-api.txt \
    && useradd --system --uid 10001 --create-home appuser \
    && mkdir -p /app/data /app/budget \
    && chown -R appuser:appuser /app

COPY --chown=appuser:appuser pipeline ./pipeline

USER appuser
EXPOSE 8000

CMD ["uvicorn", "pipeline.agent_intake.main:app", "--host", "0.0.0.0", "--port", "8000"]
