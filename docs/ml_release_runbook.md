# Retrain And Release Runbook

This runbook describes the supported update path for the ML component without changing the public API.

## 1. Prepare Data

```bash
./.venv/bin/python -m prod_pipeline.cli prepare-dataset \
  --input /absolute/path/to/Data.xlsx \
  --brand-config brand_config.example.json \
  --output-dir data/prepared/current \
  --include-jsonl
```

Record:

- raw input path
- prepared dataset directory
- prepared dataset hash from `dataset_manifest.json`

## 2. Train A Bundle

```bash
./.venv/bin/python -m prod_pipeline.cli train \
  --input data/prepared/current \
  --brand-config brand_config.example.json \
  --artifacts-dir artifacts/release_candidate \
  --feature-block E+A+B \
  --relevance-model-family catboost \
  --sentiment-model-family catboost
```

Expected output:

- `models.joblib`
- `training_manifest.json`
- `tone_conflicts.jsonl`

The manifest must contain:

- `service_schema_version`
- `encoder_name`
- `expected_embedding_dimension`
- `training_completed_at`
- `offline_provenance.git_commit_sha`
- `offline_provenance.dataset_content_hash`
- `metadata.sentiment_thresholds`

## 3. Evaluate The Candidate

```bash
./.venv/bin/python -m prod_pipeline.cli evaluate \
  --input data/prepared/current \
  --brand-config brand_config.example.json \
  --artifacts-dir artifacts/release_candidate \
  --output metrics/release_candidate_eval.json
```

Check at minimum:

- tone accuracy
- macro-F1
- weighted-F1
- negative precision / recall / F1
- adverse-slice `positive_leakage_rate`
- `artifact_metadata.compatibility.loadable == true`

## 4. Inspect The Bundle

```bash
./.venv/bin/python -m prod_pipeline.cli artifacts-info \
  --artifacts-dir artifacts/release_candidate
```

Release only if:

- bundle is online-compatible
- manifest metadata is complete
- metrics are acceptable for the current business slice

## 5. Deploy The Bundle

Recommended runtime pattern:

1. keep the current live bundle directory as a backup
2. copy the new bundle into the runtime bundle path
3. restart the service
4. verify `/ready`
5. run one smoke inference request

Example runtime paths used during validation:

- local promoted bundle: `/Users/admin/Desktop/model_bundle_tone_global_20260316_185500`
- deployed runtime bundle path: `/home/ubuntu/model_bundle`

## 6. Roll Back Safely

If the new bundle is wrong:

1. stop the service
2. restore the previous bundle directory
3. restart the service
4. verify `/ready`

Rollback is bundle-only:

- no API rollback required
- no code rollback required unless the runtime contract changed

## Version Linkage Chain

For every promoted release, keep this chain visible:

- raw data source path
- prepared dataset hash
- training git SHA
- bundle timestamp
- runtime bundle directory
- evaluation report path
