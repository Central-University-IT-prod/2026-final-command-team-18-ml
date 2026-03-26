from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import orjson
import pandas as pd

from .audit import build_audit_report, summarize_label_balance
from .config import BrandConfig
from .constants import PREPARED_DATASET_SCHEMA_VERSION, TEST_END, TRAIN_END, VAL_END
from .excel import iter_excel_rows
from .io import ensure_dir, read_json, read_jsonl, write_json, write_jsonl
from .preprocess import canonicalize_rows, exact_deduplicate
from .schemas import CanonicalMention

PREPARED_DATASET_FILENAME = "mentions.parquet"
PREPARED_DATASET_JSONL_FILENAME = "mentions.jsonl"
PREPARED_DATASET_MANIFEST_FILENAME = "dataset_manifest.json"
PREPARED_DATASET_AUDIT_FILENAME = "dataset_audit.json"

RAW_COLUMN_MAPPING = {
    "message_hash": "Hash сообщения",
    "message_id": "ID сообщения",
    "published_at": ["Дата", "Время"],
    "title": "Заголовок",
    "text": "Текст",
    "source_url": "Url",
    "source_type": "Тип источника",
    "message_type": "Тип сообщения",
    "weak_sentiment_label": "Тональность",
    "weak_relevance_label": "Редевантность",
}


@dataclass(frozen=True)
class LoadedDataset:
    mentions: List[CanonicalMention]
    stats: Dict[str, int]
    manifest: Optional[Dict[str, object]]
    source_kind: str


def _serialize_list(value: List[str]) -> str:
    return json.dumps(value or [], ensure_ascii=False)


def _serialize_dict(value: Dict[str, int]) -> str:
    return json.dumps(value or {}, ensure_ascii=False, sort_keys=True)


def _deserialize_list(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    text = str(value).strip()
    if not text:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return [text]
    if isinstance(payload, list):
        return [str(item) for item in payload]
    if payload is None:
        return []
    return [str(payload)]


def _deserialize_dict(value) -> Dict[str, int]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return {str(key): int(item) for key, item in value.items()}
    text = str(value).strip()
    if not text:
        return {}
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}
    result: Dict[str, int] = {}
    for key, item in payload.items():
        try:
            result[str(key)] = int(item)
        except (TypeError, ValueError):
            continue
    return result


def _clean_optional(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    text = str(value)
    return text if text else None


def _clean_float(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mention_to_prepared_row(mention: CanonicalMention) -> Dict[str, object]:
    return {
        "mention_id": mention.mention_id,
        "brand_id": mention.brand_id,
        "published_at": mention.published_at.isoformat(),
        "raw_row_id": mention.raw_row_id,
        "title": mention.title,
        "text": mention.text,
        "final_text": mention.final_text,
        "normalized_text": mention.normalized_text,
        "normalized_title": mention.normalized_title,
        "source_type": mention.source_type,
        "message_type": mention.message_type,
        "source_url": mention.source_url,
        "normalized_url": mention.normalized_url,
        "message_hash": mention.message_hash,
        "weak_relevance_label": mention.weak_relevance_label,
        "weak_sentiment_label": mention.weak_sentiment_label,
        "alias_hits": _serialize_list(mention.alias_hits),
        "exclusion_hits": _serialize_list(mention.exclusion_hits),
        "heuristic_tags": _serialize_list(mention.heuristic_tags),
        "adverse_categories": _serialize_list(mention.adverse_categories),
        "headline_adverse_categories": _serialize_list(mention.headline_adverse_categories),
        "adverse_category_counts": _serialize_dict(mention.adverse_category_counts),
        "headline_adverse_category_counts": _serialize_dict(mention.headline_adverse_category_counts),
        "exact_duplicate_of": mention.exact_duplicate_of,
        "near_duplicate_of": mention.near_duplicate_of,
        "relevance_score": mention.relevance_score,
        "relevance_label": mention.relevance_label,
        "sentiment_label": mention.sentiment_label,
        "p_negative": mention.p_negative,
        "p_neutral": mention.p_neutral,
        "p_positive": mention.p_positive,
        "brand_similarity": mention.brand_similarity,
        "event_id": mention.event_id,
        "is_duplicate": mention.is_duplicate,
    }


def _mention_from_record(record: Dict[str, object]) -> CanonicalMention:
    return CanonicalMention(
        mention_id=str(record["mention_id"]),
        brand_id=str(record["brand_id"]),
        published_at=datetime.fromisoformat(str(record["published_at"])),
        raw_row_id=int(record["raw_row_id"]),
        title=str(record.get("title", "") or ""),
        text=str(record.get("text", "") or ""),
        final_text=str(record.get("final_text", "") or ""),
        normalized_text=str(record.get("normalized_text", "") or ""),
        normalized_title=str(record.get("normalized_title", "") or ""),
        source_type=str(record.get("source_type", "") or ""),
        message_type=str(record.get("message_type", "") or ""),
        source_url=str(record.get("source_url", "") or ""),
        normalized_url=str(record.get("normalized_url", "") or ""),
        message_hash=str(record.get("message_hash", "") or ""),
        weak_relevance_label=_clean_optional(record.get("weak_relevance_label")),
        weak_sentiment_label=_clean_optional(record.get("weak_sentiment_label")),
        alias_hits=_deserialize_list(record.get("alias_hits")),
        exclusion_hits=_deserialize_list(record.get("exclusion_hits")),
        heuristic_tags=_deserialize_list(record.get("heuristic_tags")),
        adverse_categories=_deserialize_list(record.get("adverse_categories")),
        headline_adverse_categories=_deserialize_list(record.get("headline_adverse_categories")),
        adverse_category_counts=_deserialize_dict(record.get("adverse_category_counts")),
        headline_adverse_category_counts=_deserialize_dict(record.get("headline_adverse_category_counts")),
        exact_duplicate_of=_clean_optional(record.get("exact_duplicate_of")),
        near_duplicate_of=_clean_optional(record.get("near_duplicate_of")),
        relevance_score=_clean_float(record.get("relevance_score")),
        relevance_label=_clean_optional(record.get("relevance_label")),
        sentiment_label=_clean_optional(record.get("sentiment_label")),
        p_negative=_clean_float(record.get("p_negative")),
        p_neutral=_clean_float(record.get("p_neutral")),
        p_positive=_clean_float(record.get("p_positive")),
        brand_similarity=_clean_float(record.get("brand_similarity")),
        event_id=_clean_optional(record.get("event_id")),
    )


def _prepared_rows_hash(rows: List[Dict[str, object]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(orjson.dumps(row, option=orjson.OPT_SORT_KEYS))
        digest.update(b"\n")
    return digest.hexdigest()


def _write_prepared_parquet(path: Path, rows: List[Dict[str, object]]) -> None:
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def _load_prepared_from_jsonl(path: Path, max_rows: Optional[int] = None) -> List[CanonicalMention]:
    mentions: List[CanonicalMention] = []
    for index, row in enumerate(read_jsonl(path)):
        if max_rows is not None and index >= max_rows:
            break
        mentions.append(_mention_from_record(row))
    return mentions


def _load_prepared_from_parquet(path: Path, max_rows: Optional[int] = None) -> List[CanonicalMention]:
    frame = pd.read_parquet(path)
    if max_rows is not None:
        frame = frame.head(max_rows)
    return [_mention_from_record(row) for row in frame.to_dict(orient="records")]


def _resolve_prepared_paths(input_path: str | Path) -> tuple[Path, Optional[Path], str]:
    base = Path(input_path)
    if base.is_dir():
        manifest_path = base / PREPARED_DATASET_MANIFEST_FILENAME
        parquet_path = base / PREPARED_DATASET_FILENAME
        jsonl_path = base / PREPARED_DATASET_JSONL_FILENAME
        if parquet_path.exists():
            return parquet_path, manifest_path if manifest_path.exists() else None, "prepared-parquet"
        if jsonl_path.exists():
            return jsonl_path, manifest_path if manifest_path.exists() else None, "prepared-jsonl"
    if base.suffix.lower() == ".parquet":
        manifest_path = base.with_name(PREPARED_DATASET_MANIFEST_FILENAME)
        return base, manifest_path if manifest_path.exists() else None, "prepared-parquet"
    if base.suffix.lower() == ".jsonl":
        manifest_path = base.with_name(PREPARED_DATASET_MANIFEST_FILENAME)
        return base, manifest_path if manifest_path.exists() else None, "prepared-jsonl"
    raise ValueError(f"Unsupported prepared dataset path: {input_path}")


def is_prepared_dataset_path(input_path: str | Path) -> bool:
    base = Path(input_path)
    return (
        base.is_dir()
        and ((base / PREPARED_DATASET_FILENAME).exists() or (base / PREPARED_DATASET_JSONL_FILENAME).exists())
    ) or base.suffix.lower() in {".parquet", ".jsonl"}


def _build_stats_from_manifest_or_mentions(manifest: Optional[Dict[str, object]], mentions: List[CanonicalMention]) -> Dict[str, int]:
    counts = ((manifest or {}).get("counts") or {}) if manifest else {}
    return {
        "processed_rows": int(counts.get("processed_rows", len(mentions))),
        "dropped_empty_rows": int(counts.get("dropped_empty_rows", 0)),
        "invalid_published_at_rows": int(counts.get("invalid_published_at_rows", 0)),
        "exact_duplicates_removed": int(
            counts.get("exact_duplicates_removed", sum(1 for mention in mentions if mention.exact_duplicate_of is not None))
        ),
    }


def load_prepared_dataset(input_path: str | Path, max_rows: Optional[int] = None) -> LoadedDataset:
    data_path, manifest_path, source_kind = _resolve_prepared_paths(input_path)
    manifest = read_json(manifest_path) if manifest_path is not None else None
    if data_path.suffix.lower() == ".parquet":
        mentions = _load_prepared_from_parquet(data_path, max_rows=max_rows)
    else:
        mentions = _load_prepared_from_jsonl(data_path, max_rows=max_rows)
    stats = _build_stats_from_manifest_or_mentions(manifest, mentions)
    return LoadedDataset(mentions=mentions, stats=stats, manifest=manifest, source_kind=source_kind)


def load_mentions_input(input_path: str | Path, brand_config: BrandConfig, max_rows: Optional[int] = None) -> LoadedDataset:
    if is_prepared_dataset_path(input_path):
        loaded = load_prepared_dataset(input_path, max_rows=max_rows)
        manifest_brand = ((loaded.manifest or {}).get("brand_id") or "").strip()
        if manifest_brand and manifest_brand != brand_config.brand_id:
            raise ValueError(
                f"Prepared dataset brand_id={manifest_brand} does not match requested brand_id={brand_config.brand_id}."
            )
        return loaded

    rows = list(iter_excel_rows(str(input_path)))
    if max_rows is not None:
        rows = rows[:max_rows]
    mentions, stats = canonicalize_rows(rows, brand_config)
    mentions, exact_removed = exact_deduplicate(mentions)
    stats["exact_duplicates_removed"] = exact_removed
    return LoadedDataset(mentions=mentions, stats=dict(stats), manifest=None, source_kind="raw-excel")


def prepare_dataset(
    input_path: str | Path,
    brand_config: BrandConfig,
    output_dir: str | Path,
    max_rows: Optional[int] = None,
    include_jsonl: bool = False,
) -> Dict[str, object]:
    loaded = load_mentions_input(input_path, brand_config, max_rows=max_rows)
    mentions = loaded.mentions
    stats = dict(loaded.stats)
    output_root = ensure_dir(output_dir)
    prepared_rows = [_mention_to_prepared_row(mention) for mention in mentions]
    content_hash = _prepared_rows_hash(prepared_rows)

    parquet_path = output_root / PREPARED_DATASET_FILENAME
    _write_prepared_parquet(parquet_path, prepared_rows)
    if include_jsonl:
        write_jsonl(output_root / PREPARED_DATASET_JSONL_FILENAME, prepared_rows)

    visible_mentions = [mention for mention in mentions if not mention.is_duplicate]
    date_range = {
        "min": visible_mentions[0].published_at.isoformat() if visible_mentions else None,
        "max": visible_mentions[-1].published_at.isoformat() if visible_mentions else None,
    }
    audit = build_audit_report(
        mentions,
        stats=stats,
        train_end=TRAIN_END,
        val_end=VAL_END,
        test_end=TEST_END,
    )
    manifest = {
        "schema_version": PREPARED_DATASET_SCHEMA_VERSION,
        "brand_id": brand_config.brand_id,
        "source_file_path": str(Path(input_path).resolve()),
        "raw_column_mapping": RAW_COLUMN_MAPPING,
        "counts": {
            "processed_rows": int(stats.get("processed_rows", len(mentions))),
            "dropped_empty_rows": int(stats.get("dropped_empty_rows", 0)),
            "invalid_published_at_rows": int(stats.get("invalid_published_at_rows", 0)),
            "exact_duplicates_removed": int(stats.get("exact_duplicates_removed", 0)),
            "prepared_rows": int(len(mentions)),
            "visible_mentions": int(len(visible_mentions)),
        },
        "date_range": date_range,
        "label_balance": summarize_label_balance(mentions),
        "content_hash": content_hash,
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }
    write_json(output_root / PREPARED_DATASET_MANIFEST_FILENAME, manifest)
    write_json(output_root / PREPARED_DATASET_AUDIT_FILENAME, audit)
    return {
        "output_dir": str(output_root),
        "parquet_path": str(parquet_path),
        "manifest_path": str(output_root / PREPARED_DATASET_MANIFEST_FILENAME),
        "audit_path": str(output_root / PREPARED_DATASET_AUDIT_FILENAME),
        "content_hash": content_hash,
        "counts": manifest["counts"],
    }
