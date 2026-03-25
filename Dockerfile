# Stage 1: Base image with Python
FROM python:3.11-slim as base

# environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Stage 2: Dependencies
FROM base as dependencies

COPY requirements.txt .

# CPU-only Torch first from the official PyTorch repository
RUN pip install --no-cache-dir torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu

# RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --default-timeout=1000 --no-cache-dir -r requirements.txt

FROM dependencies as application
COPY . .

RUN mkdir -p data/uploads data/vector_db outputs/exports logs
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:7860/ || exit 1

CMD ["python", "run_app.py"]