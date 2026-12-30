# syntax=docker/dockerfile:1
# Multi-stage build for the ResolveAI API.
# Model artifacts and data are NOT baked in; mount them at runtime (see docker-compose.yml).

FROM python:3.11-slim AS builder
ARG PIP_INDEX_URL=https://pypi.org/simple
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install --index-url "$PIP_INDEX_URL" \
        --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    RESOLVEAI_LOG_JSON=true
RUN useradd --create-home --uid 10001 resolveai
WORKDIR /app
COPY --from=builder /install /usr/local
COPY --chown=resolveai:resolveai app ./app
COPY --chown=resolveai:resolveai alembic ./alembic
COPY --chown=resolveai:resolveai alembic.ini ./
RUN mkdir -p /app/.cache /app/app/models/saved && chown -R resolveai:resolveai /app
USER resolveai
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.getenv('PORT', '8000')}/health\")" || exit 1
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WEB_CONCURRENCY:-1}"]
