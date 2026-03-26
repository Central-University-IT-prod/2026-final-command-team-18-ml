# ML Architecture

This document shows how the current ML component is embedded into the product scenario.

## Online Request Flow

```mermaid
flowchart LR
    A["POST /v1/events:infer"] --> B["Canonicalization
title/text cleanup
alias hit / exclusions"]
    B --> C["Shared E5 embeddings
intfloat/multilingual-e5-large-instruct"]
    C --> D["CatBoost tone head
message probabilities"]
    C --> E["Semantic event grouping
shared embedding matrix"]
    D --> F["Message outputs
sentiment label
risk score
confidence"]
    E --> G["Event aggregation
event polarity
event risk
explanation"]
    F --> H["Stable API envelope"]
    G --> H
```

## Runtime Contracts

- Public routes are fixed:
  - `GET /health`
  - `GET /ready`
  - `GET /v1/info`
  - `POST /v1/events:infer`
- Runtime artifacts are external to git and loaded from:
  - `models.joblib`
  - `training_manifest.json`
- Readiness depends on a loadable bundle and embedder dimension match.

## Safe Runtime Behavior

- If the bundle is missing or incompatible, `/ready` returns `503`; the process stays alive.
- If the GPU is already busy, inference is rejected with `503 service_busy` instead of overloading the runtime.
- If embedding OOM happens, the runtime retries with a smaller batch size and can fall back to CPU for scoring.
- Event grouping uses the same E5 embeddings by default, so there is no second embedding pass in the normal path.
- If an operator overrides the event encoder and it fails, grouping falls back to the scoring embeddings instead of breaking readiness.

## Offline Training Flow

```mermaid
flowchart LR
    A["Raw Excel"] --> B["prepare-dataset"]
    B --> C["Prepared dataset
mentions.parquet
dataset_manifest.json
dataset_audit.json"]
    C --> D["train"]
    D --> E["Bundle
models.joblib
training_manifest.json
tone_conflicts.jsonl"]
    E --> F["evaluate / audit"]
    E --> G["Deployed runtime bundle path"]
```

## Why This Satisfies Integration

- The model affects the main scenario directly through event and mention outputs.
- The API contract, bundle contract, and failure behavior are explicit.
- Failures degrade or reject safely; they do not silently corrupt request state.
