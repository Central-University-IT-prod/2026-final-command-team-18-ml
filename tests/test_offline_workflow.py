import json
from pathlib import Path

from openpyxl import Workbook

from prod_pipeline.config import BrandConfig
from prod_pipeline.dataset import (
    PREPARED_DATASET_AUDIT_FILENAME,
    PREPARED_DATASET_FILENAME,
    PREPARED_DATASET_MANIFEST_FILENAME,
    load_prepared_dataset,
    prepare_dataset,
)
from prod_pipeline.embeddings import BaseEmbedder, HashEmbedder
from prod_pipeline.evaluate import evaluate_pipeline
from prod_pipeline.online import load_online_inference_service
from prod_pipeline.training import train_pipeline


class FakeProdEmbedder(BaseEmbedder):
    def __init__(self, n_features: int = 64, model_name: str = "test-e5") -> None:
        self._hash = HashEmbedder(n_features=n_features)
        self._model_name = model_name

    def encode(self, texts, batch_size: int = 128):
        return self._hash.encode(texts, batch_size=batch_size)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def backend(self) -> str:
        return "hash"


def _fixture_rows() -> list[dict]:
    fixture_path = Path(__file__).parent / "fixtures" / "raw_mentions.json"
    return json.loads(fixture_path.read_text(encoding="utf-8"))


def _write_excel(path: Path) -> None:
    rows = _fixture_rows()
    workbook = Workbook()
    worksheet = workbook.active
    headers = list(rows[0].keys())
    worksheet.append(headers)
    for row in rows:
        worksheet.append([row.get(header, "") for header in headers])
    workbook.save(path)


def _brand_config() -> BrandConfig:
    return BrandConfig(
        brand_id="tbank",
        canonical_name="T-Bank",
        aliases=["t-bank", "tbank", "т-банк", "тинькофф"],
        exclusions=["t-mobile"],
    )


def test_prepare_dataset_writes_manifest_and_audit(tmp_path: Path):
    input_path = tmp_path / "fixture.xlsx"
    output_dir = tmp_path / "prepared"
    _write_excel(input_path)

    payload = prepare_dataset(input_path, _brand_config(), output_dir, include_jsonl=True)

    assert (output_dir / PREPARED_DATASET_FILENAME).exists()
    assert (output_dir / PREPARED_DATASET_MANIFEST_FILENAME).exists()
    assert (output_dir / PREPARED_DATASET_AUDIT_FILENAME).exists()
    assert payload["counts"]["processed_rows"] == 14
    assert payload["counts"]["dropped_empty_rows"] == 1
    assert payload["counts"]["invalid_published_at_rows"] == 1
    assert payload["counts"]["exact_duplicates_removed"] == 1
    assert payload["counts"]["visible_mentions"] == 11


def test_prepared_dataset_roundtrip(tmp_path: Path):
    input_path = tmp_path / "fixture.xlsx"
    output_dir = tmp_path / "prepared"
    _write_excel(input_path)
    prepare_dataset(input_path, _brand_config(), output_dir)

    loaded = load_prepared_dataset(output_dir)

    assert len(loaded.mentions) == 12
    assert loaded.stats["exact_duplicates_removed"] == 1
    assert any(mention.exact_duplicate_of for mention in loaded.mentions)


def test_train_pipeline_produces_online_compatible_bundle(tmp_path: Path, monkeypatch, capsys):
    input_path = tmp_path / "fixture.xlsx"
    prepared_dir = tmp_path / "prepared"
    artifacts_dir = tmp_path / "artifacts"
    _write_excel(input_path)
    prepare_dataset(input_path, _brand_config(), prepared_dir)

    fake_embedder = FakeProdEmbedder()
    monkeypatch.setattr("prod_pipeline.online.build_embedder", lambda backend, model_name: FakeProdEmbedder(64, "test-e5"))

    manifest = train_pipeline(
        input_path=str(prepared_dir),
        brand_config=_brand_config(),
        artifacts_dir=artifacts_dir,
        embedder=fake_embedder,
        feature_block="E+A+B",
        relevance_model_family="logistic",
        sentiment_model_family="catboost",
        embed_batch_size=4,
        progress_chunk_size=4,
    )

    assert (artifacts_dir / "models.joblib").exists()
    assert (artifacts_dir / "training_manifest.json").exists()
    assert (artifacts_dir / "tone_conflicts.jsonl").exists()
    assert manifest["online_compatibility"]["loadable"] is True
    assert "sentiment_thresholds" in manifest["metadata"]

    loaded_service = load_online_inference_service(artifacts_dir)
    assert loaded_service.model_info.encoder_name == "test-e5"

    captured = capsys.readouterr().out
    assert "[embed] train:" in captured
    assert "[fit] tone head:" in captured


def test_evaluate_pipeline_outputs_tone_metrics(tmp_path: Path, monkeypatch):
    input_path = tmp_path / "fixture.xlsx"
    prepared_dir = tmp_path / "prepared"
    artifacts_dir = tmp_path / "artifacts"
    output_path = tmp_path / "metrics.json"
    _write_excel(input_path)
    prepare_dataset(input_path, _brand_config(), prepared_dir)

    fake_embedder = FakeProdEmbedder()
    monkeypatch.setattr("prod_pipeline.online.build_embedder", lambda backend, model_name: FakeProdEmbedder(64, "test-e5"))
    train_pipeline(
        input_path=str(prepared_dir),
        brand_config=_brand_config(),
        artifacts_dir=artifacts_dir,
        embedder=fake_embedder,
        feature_block="E+A+B",
        relevance_model_family="logistic",
        sentiment_model_family="catboost",
        embed_batch_size=4,
        progress_chunk_size=4,
    )

    payload = evaluate_pipeline(
        input_path=str(prepared_dir),
        brand_config=_brand_config(),
        artifacts_dir=artifacts_dir,
        output_path=output_path,
        embedder=fake_embedder,
        embed_batch_size=4,
        progress_chunk_size=4,
    )

    assert output_path.exists()
    tone_metrics = payload["metrics"]["tone"]
    assert "macro_f1" in tone_metrics
    assert "negative_f1" in tone_metrics
    assert payload["artifact_metadata"]["compatibility"]["loadable"] is True
