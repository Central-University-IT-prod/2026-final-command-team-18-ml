# Data Workflow

## Goal

Regenerate the same cleaned dataset, artifact bundle, and evaluation outputs from the same external raw Excel file and pinned environment.

This is the authoritative training-pipeline document linked from the repository README.

## Required Inputs

- raw Excel export outside git
- `brand_config.example.json` or a brand config with:
  - `brand_id`
  - `canonical_name`
  - `aliases`
  - `exclusions`

## Canonical Offline Flow

1. Prepare the dataset
2. Train the artifact bundle
3. Evaluate the bundle
4. Point the unchanged inference service at the generated artifact directory

Release and rollback procedure:

- see [Retrain and release runbook](ml_release_runbook.md)

## Prepare Dataset

```bash
./.venv/bin/python -m prod_pipeline.cli prepare-dataset \
  --input /absolute/path/to/Data.xlsx \
  --brand-config brand_config.example.json \
  --output-dir data/prepared/tbank \
  --include-jsonl
```

Cleaning behavior:

- reads Excel with a fixed raw column mapping
- parses `Дата + Время` into `published_at`
- builds `final_text = title + "\n\n" + text`
- normalizes text and URL
- preserves original and normalized text fields
- normalizes weak labels
- marks exact duplicates
- writes all canonical rows before ML scoring

Prepared dataset files:

- `mentions.parquet`
- `dataset_manifest.json`
- `dataset_audit.json`
- optional `mentions.jsonl`

## Train

```bash
./.venv/bin/python -m prod_pipeline.cli train \
  --input data/prepared/tbank \
  --brand-config brand_config.example.json \
  --artifacts-dir artifacts/prod \
  --feature-block E+A+B \
  --relevance-model-family logistic \
  --sentiment-model-family catboost
```

Default training semantics:

- the live service assumes the backend already sends a brand-prefiltered message stream
- tone is the primary learned task
- CatBoost is the default tone classifier
- tone training uses all `relevant` rows with valid weak sentiment labels
- duplicate texts with conflicting tone labels are dropped from tone training and written to `tone_conflicts.jsonl`
- `E+A+B` is the default tone feature block:
  - `E`: encoder embeddings
  - `A`: source/message metadata and alias/exclusion counts
  - `B`: heuristic tags and adverse-news lexical severity signals
- the relevance head remains in the bundle only for compatibility and diagnostics
- the output bundle remains:
  - `models.joblib`
  - `training_manifest.json`
  - `tone_conflicts.jsonl`

Training manifest provenance includes:

- encoder name
- embedding dimension
- split boundaries
- git commit SHA
- random seed
- dataset content hash
- dependency lock hash

Version linkage chain for every release:

- raw Excel file path
- prepared dataset manifest and content hash
- training git SHA
- bundle metadata in `training_manifest.json`
- deployed artifact directory
- evaluation report path

## Evaluate

```bash
./.venv/bin/python -m prod_pipeline.cli evaluate \
  --input data/prepared/tbank \
  --brand-config brand_config.example.json \
  --artifacts-dir artifacts/prod \
  --output metrics/prod_eval.json
```

The evaluation report includes:

- tone metrics
- adverse-slice tone metrics
- compatibility relevance metrics
- duplicate statistics
- split guard
- artifact compatibility metadata

Tone evaluation is thresholded the same way as online inference:

- `negative` when `p_negative >= t_negative`
- else `positive` when `p_positive >= t_positive`
- else `neutral`
- with a final adverse-news guard that blocks borderline `positive` labels on clearly bad news

If the cleaned E5 bundle still misses the tone acceptance gates, rerun the same train/evaluate flow with:

- `--encoder-model ai-forever/ruBert-base`

and compare:

- overall tone accuracy
- macro-F1
- negative recall
- adverse-slice `positive_leakage_rate`

Do not promote the alternative encoder unless it improves both negative recall and adverse-slice leakage.

## Audit

```bash
./.venv/bin/python -m prod_pipeline.cli audit \
  --input data/prepared/tbank \
  --brand-config brand_config.example.json \
  --output metrics/prod_audit.json
```

Audit output includes:

- split sizes
- label balance by split
- duplicate statistics
- source/message-type distributions
- missing/invalid field counts
- warnings for degenerate label slices
