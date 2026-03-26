from __future__ import annotations

import hashlib
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from .audit import require_valid_relevance_split, summarize_label_balance, validate_split_labels
from .config import BrandConfig
from .constants import (
    DEFAULT_EMBED_BATCH_SIZE,
    DEFAULT_PROGRESS_CHUNK_SIZE,
    DEFAULT_RANDOM_SEED,
    ONLINE_SERVICE_SCHEMA_VERSION,
)
from .dataset import LoadedDataset, load_mentions_input
from .embeddings import BaseEmbedder
from .io import ensure_dir, write_json, write_jsonl
from .modeling import fit_models
from .online import describe_artifact_bundle, load_online_inference_service
from .schemas import CanonicalMention
from .splits import TEST_END, TRAIN_END, VAL_END, split_mentions


def _iter_chunks(items: List[CanonicalMention], chunk_size: int) -> Iterable[tuple[int, int, List[CanonicalMention]]]:
    for start in range(0, len(items), chunk_size):
        end = min(len(items), start + chunk_size)
        yield start, end, items[start:end]


def encode_mentions(
    embedder: BaseEmbedder,
    mentions: List[CanonicalMention],
    *,
    split_name: str,
    batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    progress_chunk_size: int = DEFAULT_PROGRESS_CHUNK_SIZE,
) -> np.ndarray:
    if not mentions:
        print(f"[embed] {split_name}: no mentions to encode", flush=True)
        return np.empty((0, 0), dtype=np.float32)

    chunk_size = max(batch_size, progress_chunk_size)
    print(
        f"[embed] {split_name}: encoding {len(mentions)} mentions "
        f"(batch_size={batch_size}, chunk_size={chunk_size})",
        flush=True,
    )
    chunks = []
    for _, end, chunk in _iter_chunks(mentions, chunk_size):
        chunk_embeddings = embedder.encode([mention.final_text for mention in chunk], batch_size=batch_size)
        chunks.append(chunk_embeddings)
        print(f"[embed] {split_name}: encoded {end}/{len(mentions)}", flush=True)
    return np.vstack(chunks).astype(np.float32, copy=False)


def _git_commit_sha() -> Optional[str]:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL)
            .strip()
        )
    except Exception:
        return None


def _dependency_lock_hash() -> Optional[str]:
    digest = hashlib.sha256()
    found = False
    for relative_path in ("requirements-runtime.lock", "requirements-train.lock"):
        path = Path(relative_path)
        if not path.exists():
            continue
        digest.update(path.read_bytes())
        found = True
    return digest.hexdigest() if found else None


def _dataset_content_hash(loaded: LoadedDataset, mentions: List[CanonicalMention]) -> str:
    if loaded.manifest and loaded.manifest.get("content_hash"):
        return str(loaded.manifest["content_hash"])
    digest = hashlib.sha256()
    for mention in mentions:
        digest.update(str(mention.to_json_dict()).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _compatibility_check(artifacts_dir: Path, embedder: BaseEmbedder) -> Dict[str, object]:
    if embedder.model_name.startswith("hash-"):
        return {
            "checked": False,
            "loadable": False,
            "reason": "hash embedder artifacts are intentionally unsupported by the online inference service",
        }
    try:
        load_online_inference_service(artifacts_dir, encoder_model=embedder.model_name)
        summary = describe_artifact_bundle(artifacts_dir)
        return {
            "checked": True,
            "loadable": True,
            "artifact_summary": summary,
        }
    except Exception as exc:
        return {
            "checked": True,
            "loadable": False,
            "reason": str(exc),
            "artifact_summary": describe_artifact_bundle(artifacts_dir),
        }


def train_pipeline(
    input_path: str,
    brand_config: BrandConfig,
    artifacts_dir: str | Path,
    embedder: BaseEmbedder,
    *,
    max_rows: Optional[int] = None,
    train_end: datetime = TRAIN_END,
    val_end: datetime = VAL_END,
    test_end: datetime = TEST_END,
    feature_block: str = "E+A+B",
    relevance_model_family: str = "logistic",
    sentiment_model_family: str = "catboost",
    relevance_catboost_preset: str = "medium",
    sentiment_catboost_preset: str = "medium",
    random_seed: int = DEFAULT_RANDOM_SEED,
    embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    progress_chunk_size: int = DEFAULT_PROGRESS_CHUNK_SIZE,
    canonical_output: str | Path | None = None,
) -> Dict[str, object]:
    print(f"[train] loading input from {input_path}", flush=True)
    loaded = load_mentions_input(input_path, brand_config, max_rows=max_rows)
    mentions = loaded.mentions
    stats = dict(loaded.stats)
    if canonical_output:
        write_jsonl(canonical_output, [mention.to_json_dict() for mention in mentions])

    split = split_mentions(mentions, train_end=train_end, val_end=val_end, test_end=test_end)
    require_valid_relevance_split(split)
    print(
        f"[train] split sizes train={len(split.train)} val={len(split.val)} test={len(split.test)}",
        flush=True,
    )

    train_embeddings = encode_mentions(
        embedder,
        split.train,
        split_name="train",
        batch_size=embed_batch_size,
        progress_chunk_size=progress_chunk_size,
    )
    val_embeddings = encode_mentions(
        embedder,
        split.val,
        split_name="val",
        batch_size=embed_batch_size,
        progress_chunk_size=progress_chunk_size,
    )

    print(
        f"[train] fitting models (feature_block={feature_block}, "
        f"relevance={relevance_model_family}, tone={sentiment_model_family})",
        flush=True,
    )
    models, tone_conflicts = fit_models(
        train_mentions=split.train,
        val_mentions=split.val,
        train_embeddings=train_embeddings,
        val_embeddings=val_embeddings,
        encoder_name=embedder.model_name,
        feature_block=feature_block,
        relevance_model_family=relevance_model_family,
        sentiment_model_family=sentiment_model_family,
        relevance_catboost_preset=relevance_catboost_preset,
        sentiment_catboost_preset=sentiment_catboost_preset,
        random_seed=random_seed,
        catboost_verbose=50,
    )

    target_dir = ensure_dir(artifacts_dir)
    models_path = target_dir / "models.joblib"
    models.save(models_path)
    tone_conflicts_path = target_dir / "tone_conflicts.jsonl"
    write_jsonl(tone_conflicts_path, tone_conflicts)
    manifest = {
        "brand_id": brand_config.brand_id,
        "encoder_name": embedder.model_name,
        "expected_embedding_dimension": int(train_embeddings.shape[1]),
        "service_schema_version": ONLINE_SERVICE_SCHEMA_VERSION,
        "training_completed_at": datetime.utcnow().isoformat() + "Z",
        "models_path": str(models_path),
        "dataset_source": {
            "input_path": str(Path(input_path).resolve()),
            "source_kind": loaded.source_kind,
            "prepared_dataset_manifest": str(Path(input_path) / "dataset_manifest.json")
            if loaded.source_kind.startswith("prepared") and Path(input_path).is_dir()
            else None,
        },
        "stats": dict(stats),
        "metadata": models.metadata,
        "split_sizes": {
            "train": len(split.train),
            "val": len(split.val),
            "test": len(split.test),
        },
        "label_balance": {
            "overall": summarize_label_balance(mentions),
            "train": summarize_label_balance(split.train),
            "val": summarize_label_balance(split.val),
            "test": summarize_label_balance(split.test),
        },
        "split_guard": validate_split_labels(split),
        "split_boundaries": {
            "train_end": train_end.isoformat(),
            "val_end": val_end.isoformat(),
            "test_end": test_end.isoformat(),
        },
        "offline_provenance": {
            "git_commit_sha": _git_commit_sha(),
            "random_seed": int(random_seed),
            "dataset_content_hash": _dataset_content_hash(loaded, mentions),
            "dependency_lock_hash": _dependency_lock_hash(),
            "feature_block": feature_block,
            "relevance_model_family": relevance_model_family,
            "sentiment_model_family": sentiment_model_family,
            "relevance_catboost_preset": relevance_catboost_preset,
            "sentiment_catboost_preset": sentiment_catboost_preset,
            "tone_conflicts_path": str(tone_conflicts_path),
        },
    }
    write_json(target_dir / "training_manifest.json", manifest)
    compatibility = _compatibility_check(target_dir, embedder)
    manifest["online_compatibility"] = compatibility
    write_json(target_dir / "training_manifest.json", manifest)
    print(
        f"[train] done: tone macro_f1 calibration metadata ready, "
        f"relevance_threshold={models.metadata.get('relevance_threshold')} "
        f"tone_conflicts={len(tone_conflicts)}",
        flush=True,
    )
    return manifest
