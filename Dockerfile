FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SCOPED_MEMORY_DATABASE=/data/scoped_memory.sqlite3

WORKDIR /app

ARG ROUTER_MODEL_URL=""
ARG ROUTER_ARCHIVE_SHA256=""

COPY requirements.lock ./requirements.lock
RUN pip install --no-cache-dir -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts/install_router_model.py ./scripts/install_router_model.py
RUN pip install --no-cache-dir --no-build-isolation ".[router]"
RUN if [ -n "$ROUTER_MODEL_URL" ]; then \
      test -n "$ROUTER_ARCHIVE_SHA256"; \
      python scripts/install_router_model.py \
        --url "$ROUTER_MODEL_URL" \
        --sha256 "$ROUTER_ARCHIVE_SHA256" \
        --output /opt/scoped-memory/router; \
    fi

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data \
    && chown -R appuser:appuser /data

USER appuser
VOLUME ["/data"]
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health/ready', timeout=3)"

CMD ["scoped-memory-api", "serve", "--host", "0.0.0.0", "--port", "8080"]
