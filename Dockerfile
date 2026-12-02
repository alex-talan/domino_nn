# NN Player API image (docs/specs/domino-nn-player-api.md). Checkpoints are mounted at
# runtime (checkpoints/ is not part of the image); see compose.yaml.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_HOST=0.0.0.0 \
    APP_PORT=8100

WORKDIR /app
# CPU-only torch keeps the image small; versions match requirements-lock.txt.
RUN python -m pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
 && python -m pip install --no-cache-dir numpy==2.5.4 PyYAML==6.0.3 fastapi==0.165.0 uvicorn==0.55.0

COPY pyproject.toml ./
COPY domino/ ./domino/
COPY agents/ ./agents/
COPY infra/ ./infra/
COPY serving/ ./serving/
RUN useradd --create-home --uid 10001 domino
USER domino

EXPOSE 8100
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"APP_PORT\"]}/health', timeout=3).close()"
CMD ["python", "-m", "serving"]
