# PROD ML Service

This repo now has two compatible layers:

- offline data-science and training workflow
- online FastAPI inference service

The public API, Docker entrypoints, and artifact bundle contract stay unchanged on `team18/dev`.

## Quick Links

- [EDA report](docs/eda.md)
- [Training pipeline](docs/data_workflow.md)
- [ML service code](src/prod_pipeline/)
- [ML service Swagger](http://127.0.0.1:8000/docs)

Service entrypoint:

- [FastAPI app](src/prod_pipeline/api.py)

## What The Service Does

Online inference:

- assumes the backend already sends brand-prefiltered messages
- scores tone for each included message
- does not suppress duplicates in the current online path
- groups messages into semantic events
- returns JSON with `events` and per-message `mentions`

Offline workflow:

- prepares raw Excel exports into a canonical prepared dataset
- trains a bundle compatible with the unchanged service runtime
- evaluates and audits that bundle deterministically

Current production defaults:

- scoring encoder: `intfloat/multilingual-e5-large-instruct`
- event grouping encoder: shared `intfloat/multilingual-e5-large-instruct` embeddings by default
- tone head: CatBoost from `models.joblib`

## Artifact Bundle

The runtime bundle stays:

- `models.joblib`
- `training_manifest.json`

Required manifest fields:

- `service_schema_version`
- `encoder_name`
- `expected_embedding_dimension`
- `training_completed_at`
- `metadata`

Inspect a bundle:

```bash
./.venv/bin/python -m prod_pipeline.cli artifacts-info \
  --artifacts-dir /absolute/path/to/model_bundle
```

## Repo Setup

Runtime-only:

```bash
python3 -m venv .venv
./.venv/bin/pip install -e .
```

Runtime + tests + offline workflow:

```bash
python3 -m venv .venv
./.venv/bin/pip install -e '.[dev]'
```

Pinned references:

- [requirements-runtime.lock](requirements-runtime.lock)
- [requirements-train.lock](requirements-train.lock)

## Offline Workflow

Detailed offline workflow:

- [EDA report](docs/eda.md)
- [Data workflow](docs/data_workflow.md)
- [Retrain and release runbook](docs/ml_release_runbook.md)
- [Promoted bundle summary](docs/ml_promoted_bundle.md)

Main commands:

```bash
./.venv/bin/python -m prod_pipeline.cli prepare-dataset \
  --input /absolute/path/to/Data.xlsx \
  --brand-config brand_config.example.json \
  --output-dir data/prepared/tbank \
  --include-jsonl
```

```bash
./.venv/bin/python -m prod_pipeline.cli train \
  --input data/prepared/tbank \
  --brand-config brand_config.example.json \
  --artifacts-dir artifacts/prod \
  --feature-block E+A+B \
  --relevance-model-family logistic \
  --sentiment-model-family catboost
```

```bash
./.venv/bin/python -m prod_pipeline.cli evaluate \
  --input data/prepared/tbank \
  --brand-config brand_config.example.json \
  --artifacts-dir artifacts/prod \
  --output metrics/prod_eval.json
```

```bash
./.venv/bin/python -m prod_pipeline.cli audit \
  --input data/prepared/tbank \
  --brand-config brand_config.example.json \
  --output metrics/prod_audit.json
```

Prepared dataset outputs:

- `mentions.parquet`
- `dataset_manifest.json`
- `dataset_audit.json`
- optional `mentions.jsonl`

Training and evaluation are reproducible through:

- fixed split boundaries
- dataset content hash
- git SHA
- dependency lock hash
- explicit model-family and feature-block metadata
- `tone_conflicts.jsonl` review output for conflicting duplicate texts

## Inference API

Public endpoints:

- `GET /health`
- `GET /ready`
- `GET /v1/info`
- `POST /v1/events:infer`

Detailed contract:

- [Backend contract](docs/backend_contract.md)

Run the service locally and open Swagger:

```bash
python3 -m venv .venv
./.venv/bin/pip install -e '.[dev]'
PROD_PIPELINE_ARTIFACTS_DIR=/absolute/path/to/model_bundle ./.venv/bin/python -m uvicorn prod_pipeline.api:app --host 127.0.0.1 --port 8000
```

Then open:

- [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- [http://127.0.0.1:8000/openapi.json](http://127.0.0.1:8000/openapi.json)

Example request:

```json
{
  "request_id": "req-001",
  "brand": {
    "brand_id": "tbank",
    "canonical_name": "T-Bank",
    "aliases": ["т-банк", "тбанк", "тинькофф", "t-bank", "tbank"],
    "exclusions": ["t-mobile"]
  },
  "messages": [
    {
      "message_id": "m1",
      "title": "T-Bank app issue",
      "text": "Cannot log in to T-Bank app for 20 minutes.",
      "timestamp": "2026-03-14T10:00:00Z",
      "source_type": "social",
      "message_type": "post",
      "url": "https://example.com/post/1"
    }
  ]
}
```

Example response shape:

```json
{
  "status": "ok",
  "result": {
    "request_id": "req-001",
    "brand_id": "tbank",
    "processed_count": 1,
    "dropped_count": 0,
    "duplicate_count": 0,
    "relevant_count": 1,
    "events": [
      {
        "event_id": "req-001-event-1",
        "event_polarity": "negative",
        "event_strength": 0.91,
        "risk_score": 0.91,
        "cohesion_score": 0.94,
        "low_confidence": false,
        "explanation": {
          "grouping_mode": "shared-scoring-encoder",
          "grouping_encoder": "intfloat/multilingual-e5-large-instruct",
          "risk_components": {
            "negative_signal": 0.91,
            "confidence": 0.91,
            "negativity_margin": 0.84
          }
        }
      }
    ],
    "mentions": [
      {
        "message_id": "m1",
        "risk_score": 0.91,
        "sentiment_label": "negative",
        "confidence": 0.91,
        "low_confidence": false,
        "explanation": {
          "matched_aliases": [],
          "risk_components": {
            "negative_signal": 0.91,
            "confidence": 0.91,
            "negativity_margin": 0.84
          }
        }
      }
    ]
  }
}
```

Notes:

- `mentions` are returned by default
- each mention now exposes one calculated `risk_score` instead of raw `p_negative / p_neutral / p_positive` fields
- event `risk_score` now uses the same probability-only formula as mention `risk_score`
- `relevant_count` means incoming non-empty messages included in grouping
- semantic brand filtering is not used in the current product path
- tone training uses all relevant rows with valid tone labels
- tone labels are chosen by validation-derived thresholds first, then an adverse-news guard blocks borderline `positive` labels on clearly bad news
- shared `risk_score` formula:
  - `0.75 * negative_signal + 0.15 * confidence + 0.10 * negativity_margin`
  - where `negative_signal = p_negative`, `confidence = max(p_negative, p_neutral, p_positive)`, and `negativity_margin = max(0, p_negative - max(p_neutral, p_positive))`

## Runtime Tuning

Copy the template if you want env-based local or Compose startup:

```bash
cp .env.example .env
```

Important runtime envs:

- `PROD_PIPELINE_MAX_CONCURRENT_INFERENCES`
- `PROD_PIPELINE_ENCODER_DTYPE`
- `PROD_PIPELINE_SCORE_EMBED_BATCH_SIZE`
- `PROD_PIPELINE_EVENT_EMBED_BATCH_SIZE`
- `PROD_PIPELINE_EVENT_CLUSTER_DISTANCE_THRESHOLD` default `0.1`
- `PROD_PIPELINE_EMPTY_CACHE_AFTER_REQUEST` default `0`
- `PROD_PIPELINE_MEMORY_WARNING_DELTA_MB`
- by default the event grouping pass reuses the scoring embeddings, so `event_embed_ms` is expected to be `0.00`

These are wired into:

- [compose.yaml](compose.yaml)
- [compose.cuda.yaml](compose.cuda.yaml)
- [online.py](src/prod_pipeline/online.py)

## Reviewer Verification

Minimal non-mutating command sequence for a clean clone:

```bash
python3 -m venv .venv
./.venv/bin/pip install -e '.[dev]'
./.venv/bin/pytest -q
./.venv/bin/python -m prod_pipeline.cli artifacts-info --artifacts-dir /absolute/path/to/model_bundle
./.venv/bin/python -m prod_pipeline.cli evaluate \
  --input /absolute/path/to/prepared_dataset \
  --brand-config brand_config.example.json \
  --artifacts-dir /absolute/path/to/model_bundle \
  --output metrics/reviewer_eval.json
docker compose --env-file .env.example config
```

## Local API Run

```bash
export PROD_PIPELINE_ARTIFACTS_DIR=/absolute/path/to/model_bundle
export PROD_PIPELINE_ENCODER_MODEL=intfloat/multilingual-e5-large-instruct
export PROD_PIPELINE_EVENT_ENCODER_BACKEND=sentence-transformer
export PROD_PIPELINE_EVENT_ENCODER_MODEL=intfloat/multilingual-e5-large-instruct
./.venv/bin/uvicorn prod_pipeline.api:app --host 0.0.0.0 --port 8000
```

Quick checks:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
curl http://127.0.0.1:8000/v1/info
```

## Docker

CPU image:

```bash
docker build --target runtime-cpu -t prod-pipeline-api:cpu .
docker run --rm -p 8765:8000 \
  -e PROD_PIPELINE_ARTIFACTS_DIR=/app/model_bundle \
  -e PROD_PIPELINE_ENCODER_MODEL=intfloat/multilingual-e5-large-instruct \
  -e PROD_PIPELINE_EVENT_ENCODER_BACKEND=sentence-transformer \
  -e PROD_PIPELINE_EVENT_ENCODER_MODEL=intfloat/multilingual-e5-large-instruct \
  -e PROD_PIPELINE_ENCODER_LOCAL_FILES_ONLY=1 \
  -v /absolute/path/to/model_bundle:/app/model_bundle:ro \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  prod-pipeline-api:cpu
```

CUDA image:

```bash
docker build --target runtime-cuda -t prod-pipeline-api:cuda .
docker run --rm --gpus all -p 8765:8000 \
  -e PROD_PIPELINE_ARTIFACTS_DIR=/app/model_bundle \
  -e PROD_PIPELINE_ENCODER_MODEL=intfloat/multilingual-e5-large-instruct \
  -e PROD_PIPELINE_EVENT_ENCODER_BACKEND=sentence-transformer \
  -e PROD_PIPELINE_EVENT_ENCODER_MODEL=intfloat/multilingual-e5-large-instruct \
  -e PROD_PIPELINE_DEVICE=cuda \
  -e PROD_PIPELINE_ENCODER_LOCAL_FILES_ONLY=1 \
  -v /absolute/path/to/model_bundle:/app/model_bundle:ro \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  prod-pipeline-api:cuda
```

Dependency installs are cached at Docker build time before `src/` is copied, so normal code-only updates do not force a full dependency reinstall.

## Criteria Coverage

Supporting docs:

- [ML architecture](docs/ml_architecture.md)
- [ML criteria mapping](docs/ml_criteria_mapping.md)
- [ML safe mode matrix](docs/ml_safe_mode_matrix.md)
- [ML examples](docs/ml_examples.md)
- [ML monitoring runbook](docs/ml_monitoring.md)
- [ML limits and applicability](docs/ml_limits.md)
- [ML approach rationale](docs/ml_approach_rationale.md)
- [Inference validation report](docs/inference_validation_2026-03-16.md)

These docs cover:

- integration and fallback behavior
- training/update/versioning
- uncertainty and explainability
- validation and metrics
- monitoring signals
- limits of applicability and degraded modes
