from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Dict, Iterable, List, Tuple

from .config import BrandConfig
from .excel import RawMentionRow
from .heuristics import detect_heuristic_tags, extract_adverse_signal_features
from .schemas import CanonicalMention
from .utils import (
    build_final_text,
    clean_text,
    extract_phrase_hits,
    normalize_for_matching,
    normalize_url,
    parse_published_at,
    sanitize_label,
    sha256_text,
)

RELEVANCE_LABEL_MAP = {
    "релевант": "relevant",
    "нерелевант": "irrelevant",
}

SENTIMENT_LABEL_MAP = {
    "негатив": "negative",
    "нейтрально": "neutral",
    "позитив": "positive",
}


def _safe_parse_published_at(date_raw: str, time_raw: str) -> datetime | None:
    try:
        return parse_published_at(date_raw, time_raw)
    except ValueError:
        return None


def canonicalize_rows(rows: Iterable[RawMentionRow], config: BrandConfig) -> Tuple[List[CanonicalMention], Dict[str, int]]:
    mentions: List[CanonicalMention] = []
    stats = defaultdict(int)
    normalized_aliases = [alias.lower() for alias in config.aliases]
    normalized_exclusions = [value.lower() for value in config.exclusions]

    for row in rows:
        stats["processed_rows"] += 1
        title = clean_text(row.data.get("Заголовок", ""))
        text = clean_text(row.data.get("Текст", ""))
        final_text = build_final_text(title, text)
        if not final_text:
            stats["dropped_empty_rows"] += 1
            continue

        published_at = _safe_parse_published_at(row.data.get("Дата", ""), row.data.get("Время", ""))
        if published_at is None:
            stats["invalid_published_at_rows"] += 1
            continue

        normalized_title = normalize_for_matching(title)
        normalized_text = normalize_for_matching(final_text)
        alias_hits = extract_phrase_hits(normalized_text, normalized_aliases)
        exclusion_hits = extract_phrase_hits(normalized_text, normalized_exclusions)
        if alias_hits:
            stats["alias_hit_rows"] += 1
        if exclusion_hits:
            stats["exclusion_hit_rows"] += 1

        weak_relevance = RELEVANCE_LABEL_MAP.get(sanitize_label(row.data.get("Редевантность", "")))
        weak_sentiment = SENTIMENT_LABEL_MAP.get(sanitize_label(row.data.get("Тональность", "")))
        if weak_relevance:
            stats[f"weak_relevance_{weak_relevance}"] += 1
        else:
            stats["weak_relevance_missing"] += 1
        if weak_sentiment:
            stats[f"weak_sentiment_{weak_sentiment}"] += 1
        else:
            stats["weak_sentiment_missing"] += 1
        adverse = extract_adverse_signal_features(normalized_title, normalized_text)

        raw_message_id = clean_text(row.data.get("ID сообщения", ""))
        normalized_url = normalize_url(row.data.get("Url", ""))
        message_hash = clean_text(row.data.get("Hash сообщения", "")) or sha256_text(normalized_text)
        mention_id = raw_message_id or f"{config.brand_id}-{row.row_id}"

        mentions.append(
            CanonicalMention(
                mention_id=mention_id,
                brand_id=config.brand_id,
                published_at=published_at,
                raw_row_id=row.row_id,
                title=title,
                text=text,
                final_text=final_text,
                normalized_text=normalized_text,
                source_type=clean_text(row.data.get("Тип источника", "")),
                message_type=clean_text(row.data.get("Тип сообщения", "")),
                source_url=clean_text(row.data.get("Url", "")),
                normalized_url=normalized_url,
                message_hash=message_hash,
                weak_relevance_label=weak_relevance,
                weak_sentiment_label=weak_sentiment,
                alias_hits=alias_hits,
                exclusion_hits=exclusion_hits,
                heuristic_tags=detect_heuristic_tags(normalized_text),
                normalized_title=normalized_title,
                adverse_categories=list(adverse["adverse_categories"]),
                headline_adverse_categories=list(adverse["headline_adverse_categories"]),
                adverse_category_counts=dict(adverse["adverse_category_counts"]),
                headline_adverse_category_counts=dict(adverse["headline_adverse_category_counts"]),
            )
        )

    mentions.sort(key=lambda item: (item.published_at, item.mention_id))
    return mentions, stats


def exact_deduplicate(mentions: List[CanonicalMention]) -> Tuple[List[CanonicalMention], int]:
    seen: Dict[str, str] = {}
    removed = 0
    for mention in mentions:
        dedup_key = mention.normalized_url or mention.message_hash or sha256_text(mention.normalized_text)
        if dedup_key in seen:
            mention.exact_duplicate_of = seen[dedup_key]
            removed += 1
            continue
        seen[dedup_key] = mention.mention_id
    return mentions, removed
