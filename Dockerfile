FROM python:3.11-slim AS runtime-cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/root/.cache/huggingface \
    PROD_PIPELINE_ENCODER_LOCAL_FILES_ONLY=1 \
    PROD_PIPELINE_ARTIFACTS_DIR=/app/model_bundle \
    PROD_PIPELINE_ENCODER_MODEL=intfloat/multilingual-e5-large-instruct \
    PROD_PIPELINE_EVENT_ENCODER_BACKEND=transformers \
    PROD_PIPELINE_EVENT_ENCODER_MODEL=ai-forever/ruBert-base \
    PROD_PIPELINE_HOST=0.0.0.0 \
    PROD_PIPELINE_PORT=8000

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --upgrade pip \
    && python -c "import subprocess, sys, tomllib; deps = tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']; subprocess.check_call([sys.executable, '-m', 'pip', 'install', *deps])"
COPY README.md ./
COPY src ./src
RUN pip install --no-deps .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD curl --fail http://127.0.0.1:${PROD_PIPELINE_PORT}/health || exit 1

CMD ["sh", "-lc", "uvicorn prod_pipeline.api:app --host ${PROD_PIPELINE_HOST} --port ${PROD_PIPELINE_PORT}"]


FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime AS runtime-cuda

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/root/.cache/huggingface \
    PROD_PIPELINE_ENCODER_LOCAL_FILES_ONLY=1 \
    PROD_PIPELINE_ARTIFACTS_DIR=/app/model_bundle \
    PROD_PIPELINE_ENCODER_MODEL=intfloat/multilingual-e5-large-instruct \
    PROD_PIPELINE_EVENT_ENCODER_BACKEND=transformers \
    PROD_PIPELINE_EVENT_ENCODER_MODEL=ai-forever/ruBert-base \
    PROD_PIPELINE_HOST=0.0.0.0 \
    PROD_PIPELINE_PORT=8000

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --upgrade pip

COPY pyproject.toml ./
RUN python -c "import subprocess, sys, tomllib; deps = tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']; subprocess.check_call([sys.executable, '-m', 'pip', 'install', *deps])"
COPY README.md ./
COPY src ./src
RUN pip install --no-deps .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD curl --fail http://127.0.0.1:${PROD_PIPELINE_PORT}/health || exit 1

CMD ["sh", "-lc", "uvicorn prod_pipeline.api:app --host ${PROD_PIPELINE_HOST} --port ${PROD_PIPELINE_PORT}"]
