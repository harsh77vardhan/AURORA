# CPU-friendly container image for the AURORA research backend API.
# Build context must be the repository root:
#   docker build -f backend/Dockerfile -t aurora-backend:local .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH="/app/src:/app/backend" \
    AURORA_API_HOST=0.0.0.0 \
    AURORA_API_PORT=8000

WORKDIR /app

# System runtime dependencies for Pillow / headless image processing
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Install backend dependencies first for layer caching
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r /app/backend/requirements.txt

# Install the local aurora package (src/) without re-resolving heavy ML deps
COPY pyproject.toml README.md /app/
COPY src /app/src
RUN pip install --no-deps .

# Copy backend application code only (never bake secrets, .env, or model checkpoints)
COPY backend /app/backend

# Create non-root user and empty mount points for read-only models/ and configs/
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin aurora \
    && mkdir -p /app/models /app/configs \
    && chown -R aurora:aurora /app

USER aurora

EXPOSE 8000

WORKDIR /app/backend

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
