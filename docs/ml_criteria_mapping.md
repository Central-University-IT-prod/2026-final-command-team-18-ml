# ML Criteria Evidence Map

This file maps the current repo to the ML rubric.

## Реализация ML-компонента

Why this is satisfied:

- ML is served by the main FastAPI app in `src/prod_pipeline/api.py`.
- The stable runtime path is implemented in `src/prod_pipeline/online.py`.
- The API contract is documented in `docs/backend_contract.md`.
- Safe startup and readiness behavior are explicit in `/ready`, not hidden in a demo script.

How to verify:

```bash
./.venv/bin/pytest -q
curl http://127.0.0.1:8000/ready
```

Primary evidence:

- `src/prod_pipeline/api.py`
- `src/prod_pipeline/online.py`
- `docs/ml_architecture.md`

## Контур обучения, обновления и версионирования

Why this is satisfied:

- Data preparation, training, evaluation, and audit are first-class CLI commands.
- Prepared dataset hash, git SHA, split boundaries, and model metadata are recorded in manifests.
- Release and rollback are documented as a stable runbook, not an ad hoc experiment.

How to verify:

```bash
./.venv/bin/python -m prod_pipeline.cli prepare-dataset --help
./.venv/bin/python -m prod_pipeline.cli train --help
./.venv/bin/python -m prod_pipeline.cli evaluate --help
./.venv/bin/python -m prod_pipeline.cli audit --help
./.venv/bin/python -m prod_pipeline.cli artifacts-info --artifacts-dir /absolute/path/to/model_bundle
```

Primary evidence:

- `src/prod_pipeline/cli.py`
- `src/prod_pipeline/training.py`
- `docs/data_workflow.md`
- `docs/ml_release_runbook.md`
- `docs/ml_promoted_bundle.md`

## Влияние на сценарий и обработка неопределённости

Why this is satisfied:

- ML output directly changes event grouping, tone labels, confidence, and risk scores.
- Low-confidence results are returned explicitly instead of hidden.
- Busy, degraded, and fallback paths are explicit and keep the main scenario stable.

How to verify:

```bash
./.venv/bin/pytest -q -k 'service_busy or runtime or tone'
```

Primary evidence:

- `src/prod_pipeline/api.py`
- `src/prod_pipeline/online.py`
- `docs/ml_safe_mode_matrix.md`
- `tests/test_api.py`
- `tests/test_runtime.py`

## Объяснимость результата модели

Why this is satisfied:

- The response exposes confidence, low-confidence flags, and explanation payloads.
- Event explanations include grouping mode, grouping encoder, fallback reason, and risk components.
- Mention explanations include matched aliases, adverse categories, risk components, and tone-guard details.

How to verify:

```bash
./.venv/bin/pytest -q -k 'api'
```

Primary evidence:

- `docs/backend_contract.md`
- `docs/ml_examples.md`
- `src/prod_pipeline/online.py`
- `src/prod_pipeline/api_models.py`

## Оценка качества и валидация

Why this is satisfied:

- `evaluate` produces deterministic tone and compatibility metrics.
- The promoted bundle has a committed metric summary and a saved evaluation report path.
- Tests cover the end-to-end offline workflow and online compatibility.

How to verify:

```bash
./.venv/bin/python -m prod_pipeline.cli evaluate \
  --input /absolute/path/to/prepared_dataset \
  --brand-config brand_config.example.json \
  --artifacts-dir /absolute/path/to/model_bundle \
  --output metrics/reviewer_eval.json
```

Primary evidence:

- `src/prod_pipeline/evaluate.py`
- `tests/test_offline_workflow.py`
- `docs/ml_promoted_bundle.md`

## Ошибки модели и границы применимости

Why this is satisfied:

- The repo documents where tone and grouping are weak.
- The service degrades or flags uncertainty instead of silently returning broken state.
- Known failure modes are separated from normal behavior in dedicated docs.

How to verify:

```bash
./.venv/bin/pytest -q -k 'runtime or tone'
```

Primary evidence:

- `docs/ml_limits.md`
- `docs/ml_safe_mode_matrix.md`
- `docs/ml_examples.md`

## Мониторинг качества и деградации

Why this is satisfied:

- The runtime emits named operational log events for latency, fallback, busy-state rejection, and memory anomalies.
- There is an operator runbook that explains what to watch and what it means.

How to verify:

```bash
rg 'infer_complete|infer_rejected_busy|infer_single_event_warning|infer_degraded_mode|infer_memory_growth_warning' src/prod_pipeline docs
```

Primary evidence:

- `src/prod_pipeline/online.py`
- `src/prod_pipeline/api.py`
- `docs/ml_monitoring.md`

## Резервный режим и ограничения модели

Why this is satisfied:

- Bundle-load failures do not crash the process; readiness fails cleanly.
- GPU saturation causes a fast `503 service_busy`, not a stuck request queue.
- Encoder failures and OOM cases have explicit fallback paths.

How to verify:

```bash
./.venv/bin/pytest -q -k 'service_busy or falls_back'
```

Primary evidence:

- `src/prod_pipeline/api.py`
- `src/prod_pipeline/online.py`
- `docs/ml_safe_mode_matrix.md`

## Встраивание ML-компонента в сценарий

Why this is satisfied:

- The online request path, artifact loading, and error isolation are part of the same service lifecycle.
- Shared-E5 grouping keeps the data flow simple and deterministic.
- State remains consistent because failures either degrade safely or reject safely.

How to verify:

```bash
./.venv/bin/python -m prod_pipeline.cli artifacts-info --artifacts-dir /absolute/path/to/model_bundle
docker compose --env-file .env.example config
```

Primary evidence:

- `docs/ml_architecture.md`
- `compose.yaml`
- `compose.cuda.yaml`
- `src/prod_pipeline/api.py`

## Осознанность выбора подхода

Why this is satisfied:

- The repo explains why upstream backend prefiltering, CatBoost, shared-E5 grouping, thresholds, and the adverse guard were chosen.
- Alternatives are documented together with the tradeoff that caused them to be rejected.

How to verify:

```bash
sed -n '1,220p' docs/ml_approach_rationale.md
```

Primary evidence:

- `docs/ml_approach_rationale.md`
- `docs/ml_limits.md`
- `docs/ml_promoted_bundle.md`
