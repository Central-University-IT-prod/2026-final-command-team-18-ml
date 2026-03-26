# Promoted Bundle Summary

This is the current reviewer-proof summary for the promoted tone bundle used during validation.

## Reference Bundle

- local validation bundle path: `/Users/admin/Desktop/model_bundle_tone_global_20260316_185500`
- runtime deployment path used in validation: `/home/ubuntu/model_bundle`
- training completed at: `2026-03-16T17:04:37.720558Z`
- training git SHA: `19abfe4f2edf370d37accfaf4e2c8ce2d0cef6f3`
- dataset content hash: `c36116a413f3bd59a6b095cc9598604a70465053346fbce2ab437ad7d70fc086`
- feature block: `E+A+B`
- encoder: `intfloat/multilingual-e5-large-instruct`

## Stored Thresholds

- negative threshold: `0.5233856986980908`
- positive threshold: `0.6334495704067432`
- threshold version: `tone-threshold-v1`

## Current Evaluation Summary

Tone metrics on the held-out split:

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

Compatibility relevance metrics:

- accuracy: `0.9569`
- precision: `0.9195`
- recall: `0.7930`
- F1: `0.8515`
- PR-AUC: `0.8890`
- ROC-AUC: `0.9625`

Weak-label caveat:

- these metrics are measured against weak labels from the dataset
- they are appropriate for regression tracking and release gating, not absolute product-quality claims

## Cleanup Metadata

- conflict groups exported to `tone_conflicts.jsonl`: `139`
- train candidates: `149711`
- train kept for tone: `65454`
- validation kept for tone: `929`

## Source Reports

- latest evaluation JSON: `/Users/admin/Desktop/eval_tone_global_20260316_225900.json`
- bundle manifest: `/Users/admin/Desktop/model_bundle_tone_global_20260316_185500/training_manifest.json`
