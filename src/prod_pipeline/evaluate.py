from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from .audit import summarize_label_balance, validate_split_labels
from .config import BrandConfig
from .constants import DEFAULT_EMBED_BATCH_SIZE, DEFAULT_PROGRESS_CHUNK_SIZE
from .dataset import load_mentions_input
from .embeddings import BaseEmbedder
from .io import ensure_dir, read_json, write_json
from .modeling import TrainedModels, compute_relevance_metrics, compute_sentiment_metrics, score_mentions
from .online import describe_artifact_bundle, load_online_inference_service
from .splits import TEST_END, TRAIN_END, VAL_END, split_mentions
from .training import encode_mentions


def evaluate_pipeline(
    input_path: str,
    brand_config: BrandConfig,
    artifacts_dir: str | Path,
    output_path: str | Path,
    embedder: BaseEmbedder,
    *,
    max_rows: Optional[int] = None,
    train_end: Optional[datetime] = None,
    val_end: Optional[datetime] = None,
    test_end: Optional[datetime] = None,
    embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    progress_chunk_size: int = DEFAULT_PROGRESS_CHUNK_SIZE,
) -> Dict[str, object]:
    artifacts_root = Path(artifacts_dir)
    models = TrainedModels.load(artifacts_root / "models.joblib")
    manifest = read_json(artifacts_root / "training_manifest.json")
    loaded = load_mentions_input(input_path, brand_config, max_rows=max_rows)
    mentions = loaded.mentions
    stats = loaded.stats
    train_end = train_end or TRAIN_END
    val_end = val_end or VAL_END
    test_end = test_end or TEST_END
    split = split_mentions(mentions, train_end=train_end, val_end=val_end, test_end=test_end)

    print(f"[evaluate] encoding test split with {len(split.test)} mentions", flush=True)
    test_embeddings = encode_mentions(
        embedder,
        split.test,
        split_name="test",
        batch_size=embed_batch_size,
        progress_chunk_size=progress_chunk_size,
    )
    score_mentions(models, split.test, test_embeddings)

    relevance_metrics = compute_relevance_metrics(models, split.test, test_embeddings)
    tone_metrics = compute_sentiment_metrics(models, split.test, test_embeddings)
    compatibility = {
        "artifact_bundle": describe_artifact_bundle(artifacts_root),
        "loadable": False,
    }
    try:
        load_online_inference_service(artifacts_root, encoder_model=embedder.model_name)
        compatibility["loadable"] = True
    except Exception as exc:
        compatibility["reason"] = str(exc)

    payload = {
        "brand_id": brand_config.brand_id,
        "encoder_name": embedder.model_name,
        "split": {
            "train_end": train_end.date().isoformat(),
            "val_end": val_end.date().isoformat(),
            "test_end": test_end.date().isoformat(),
            "sizes": {
                "train": len(split.train),
                "val": len(split.val),
                "test": len(split.test),
            },
            "guard": validate_split_labels(split),
            "label_balance": {
                "train": summarize_label_balance(split.train),
                "val": summarize_label_balance(split.val),
                "test": summarize_label_balance(split.test),
            },
        },
        "duplicate_statistics": {
            "processed_rows": int(stats.get("processed_rows", len(mentions))),
            "dropped_empty_rows": int(stats.get("dropped_empty_rows", 0)),
            "invalid_published_at_rows": int(stats.get("invalid_published_at_rows", 0)),
            "exact_duplicates_removed": int(stats.get("exact_duplicates_removed", 0)),
        },
        "metrics": {
            "tone": tone_metrics,
            "relevance_compatibility": relevance_metrics,
        },
        "artifact_metadata": {
            "manifest": manifest,
            "compatibility": compatibility,
        },
        "label_caveat": (
            "Metrics are measured against weak labels already present in the dataset. "
            "They are useful for regression tracking, not final business-quality claims."
        ),
    }
    output = Path(output_path)
    ensure_dir(output.parent)
    write_json(output, payload)
    return payload
