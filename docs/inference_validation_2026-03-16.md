# Inference Validation Report

Date: `2026-03-16`

## Current Runtime Under Review

Validated repo state:

- runtime default: shared E5 embeddings for scoring and grouping
- scoring encoder: `intfloat/multilingual-e5-large-instruct`
- event grouping: same shared E5 embedding matrix by default
- tone head: CatBoost loaded from the artifact bundle
- deduplication: disabled in the online path
- concurrency guard: single-flight with fast `service_busy` rejection

## Promoted Bundle Used For Validation

- local bundle path: `/Users/admin/Desktop/model_bundle_tone_global_20260316_185500`
- training completed at: `2026-03-16T17:04:37.720558Z`
- git SHA: `19abfe4f2edf370d37accfaf4e2c8ce2d0cef6f3`
- dataset hash: `c36116a413f3bd59a6b095cc9598604a70465053346fbce2ab437ad7d70fc086`

## What Was Verified

- bundle is online-compatible
- local smoke inference loads the promoted bundle successfully
- shared-embedding path is active by default
- `event_embed_ms` is `0.00` in the default path
- API still returns valid `events[]` and `mentions[]`
- evaluation metrics were regenerated for the promoted bundle

## Current Smoke Result

Local smoke request on the promoted bundle returned:

- `same_embedder_object = true`
- `grouping_mode = shared-scoring-encoder`
- `grouping_encoder = intfloat/multilingual-e5-large-instruct`
- `event_embed_ms = 0.00`
- `event_count = 2`

Interpretation:

- the runtime now uses one embedding pass for both tasks
- the second event-embedding stage is skipped in the default serving path

## Current Evaluation Summary

Tone metrics:

- accuracy: `0.7181`
- macro-F1: `0.6692`
- weighted-F1: `0.7055`
- negative precision: `0.6739`
- negative recall: `0.5223`
- negative F1: `0.5885`

Adverse-news slice:

- support: `865`
- negative precision: `0.6968`
- negative recall: `0.4828`
- negative F1: `0.5704`
- positive leakage rate: `0.0705`

Compatibility relevance:

- accuracy: `0.9569`
- precision: `0.9195`
- recall: `0.7930`
- F1: `0.8515`
- PR-AUC: `0.8890`
- ROC-AUC: `0.9625`

## Safe Runtime Guarantees Verified

- missing or incompatible bundle fails `/ready` rather than crashing the app
- busy runtime rejects with `503 service_busy`
- scoring OOM path keeps the request valid through retry / CPU fallback
- overridden dedicated event-encoder failure falls back to scoring-encoder grouping

## Bottom Line

For the current reviewer-proof branch:

- ML is integrated into the main service, not a side script
- the promoted bundle is reproducible and loadable
- the serving path is simpler than before because one embedding matrix now powers both tone scoring and grouping
- fallback and uncertainty behaviors are explicit, documented, and test-covered
