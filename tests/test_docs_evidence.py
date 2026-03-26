from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_docs_do_not_reference_stale_repo_snapshot_paths():
    stale_marker = "PROD-master-20260315"
    texts = [
        _read("README.md"),
        *[(path.read_text(encoding="utf-8")) for path in sorted((ROOT / "docs").glob("*.md"))],
    ]
    assert all(stale_marker not in text for text in texts)


def test_readme_reflects_shared_e5_default_runtime():
    readme = _read("README.md")
    assert "shared `intfloat/multilingual-e5-large-instruct` embeddings by default" in readme
    assert "PROD_PIPELINE_EVENT_ENCODER_MODEL=intfloat/multilingual-e5-large-instruct" in readme
    assert "PROD_PIPELINE_EVENT_ENCODER_BACKEND=sentence-transformer" in readme


def test_readme_contains_judge_quick_links():
    readme = _read("README.md")
    assert "[EDA report](docs/eda.md)" in readme
    assert "[Training pipeline](docs/data_workflow.md)" in readme
    assert "[ML service code](src/prod_pipeline/)" in readme
    assert "[ML service Swagger](http://127.0.0.1:8000/docs)" in readme


def test_eda_report_exists_and_is_safe_summary():
    eda = _read("docs/eda.md")
    assert "aggregate-only summary" in eda
    assert "This repository does not commit raw private texts" in eda
    assert "## Dataset Scope and Provenance" in eda
    assert "## Why This EDA Matters for the Final Design" in eda


def test_reviewer_verification_sequence_is_documented():
    readme = _read("README.md")
    assert "./.venv/bin/pytest -q" in readme
    assert "python -m prod_pipeline.cli artifacts-info" in readme
    assert "python -m prod_pipeline.cli evaluate" in readme
    assert "docker compose --env-file .env.example config" in readme


def test_criteria_mapping_covers_all_rubric_sections():
    mapping = _read("docs/ml_criteria_mapping.md")
    required_sections = [
        "Реализация ML-компонента",
        "Контур обучения, обновления и версионирования",
        "Влияние на сценарий и обработка неопределённости",
        "Объяснимость результата модели",
        "Оценка качества и валидация",
        "Ошибки модели и границы применимости",
        "Мониторинг качества и деградации",
        "Резервный режим и ограничения модели",
        "Встраивание ML-компонента в сценарий",
        "Осознанность выбора подхода",
    ]
    for section in required_sections:
        assert section in mapping
