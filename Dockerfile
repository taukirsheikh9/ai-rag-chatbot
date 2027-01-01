# syntax=docker/dockerfile:1

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first so this layer is cached until requirements change.
# Behind a TLS-inspecting proxy, pass its CA bundle as a build secret (it is not
# stored in the image):  docker build --secret id=pip_ca,src=ca-bundle.pem .
COPY requirements.txt .
RUN --mount=type=secret,id=pip_ca,required=false \
    if [ -s /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi; \
    pip install -r requirements.txt

# Run as an unprivileged user that owns only the data directory.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data/chroma \
    && chown -R appuser:appuser /app/data
COPY app ./app

USER appuser

ENV ENVIRONMENT=production \
    CHROMA_PERSIST_DIR=/app/data/chroma

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000${API_PREFIX:-/api/v1}/health', timeout=4)" || exit 1

# A single worker: conversation history is held in process memory and the
# embedded ChromaDB store must not be written by several processes at once.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
