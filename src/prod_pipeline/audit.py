from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from typing import Dict, List

from .schemas import CanonicalMention
from .splits import SplitMentions, split_mentions


def _counter_dict(counter: Counter) -> Dict[str, int]:
    return {str(key): int(value) for key, value in counter.items()}


def summarize_label_balance(mentions: List[CanonicalMention]) -> Dict[str, object]:
    visible_mentions = [mention for mention in mentions if not mention.is_duplicate]
    relevance = Counter(mention.weak_relevance_label or "missing" for mention in visible_mentions)
    sentiment = Counter(mention.weak_sentiment_label or "missing" for mention in visible_mentions)
    source_type = Counter(mention.source_type or "missing" for mention in visible_mentions)
    message_type = Counter(mention.message_type or "missing" for mention in visible_mentions)
    alias_hits = Counter(alias for mention in visible_mentions for alias in mention.alias_hits)
    heuristic_tags = Counter(tag for mention in visible_mentions for tag in mention.heuristic_tags)
    return {
        "mentions": int(len(visible_mentions)),
        "relevance": _counter_dict(relevance),
        "sentiment": _counter_dict(sentiment),
        "source_type": _counter_dict(source_type),
        "message_type": _counter_dict(message_type),
        "alias_hits": _counter_dict(alias_hits),
        "heuristic_tags": _counter_dict(heuristic_tags),
    }


def validate_split_labels(split: SplitMentions) -> Dict[str, object]:
    train_relevance = {mention.weak_relevance_label for mention in split.train if mention.weak_relevance_label}
    val_relevance = {mention.weak_relevance_label for mention in split.val if mention.weak_relevance_label}
    train_sentiment = {mention.weak_sentiment_label for mention in split.train if mention.weak_sentiment_label}
    val_sentiment = {mention.weak_sentiment_label for mention in split.val if mention.weak_sentiment_label}
    warnings = []
    if len(train_relevance) < 2:
        warnings.append("train relevance labels are degenerate")
    if len(val_relevance) < 2:
        warnings.append("validation relevance labels are degenerate")
    if not train_sentiment:
        warnings.append("train sentiment labels are missing")
    if not val_sentiment:
        warnings.append("validation sentiment labels are missing")
    return {
        "train_relevance_classes": sorted(train_relevance),
        "val_relevance_classes": sorted(val_relevance),
        "train_sentiment_classes": sorted(train_sentiment),
        "val_sentiment_classes": sorted(val_sentiment),
        "train_relevance_valid": len(train_relevance) >= 2,
        "val_relevance_valid": len(val_relevance) >= 2,
        "warnings": warnings,
    }


def require_valid_relevance_split(split: SplitMentions) -> None:
    summary = validate_split_labels(split)
    if not summary["train_relevance_valid"]:
        raise ValueError(
            f"Relevance training split is degenerate: classes={summary['train_relevance_classes']}."
        )
    if not summary["val_relevance_valid"]:
        raise ValueError(
            f"Relevance validation split is degenerate: classes={summary['val_relevance_classes']}."
        )


def _distribution_by_key(mentions: List[CanonicalMention], key_fn) -> Dict[str, Dict[str, int]]:
    buckets = defaultdict(Counter)
    for mention in mentions:
        if mention.is_duplicate:
            continue
        buckets[key_fn(mention)][mention.weak_sentiment_label or "missing"] += 1
    return {key: _counter_dict(value) for key, value in sorted(buckets.items())}


def build_audit_report(
    mentions: List[CanonicalMention],
    stats: Dict[str, int],
    train_end: datetime,
    val_end: datetime,
    test_end: datetime,
) -> Dict[str, object]:
    split = split_mentions(mentions, train_end=train_end, val_end=val_end, test_end=test_end)
    split_guard = validate_split_labels(split)
    visible_mentions = [mention for mention in mentions if not mention.is_duplicate]
    missing_fields = {
        "missing_title": int(sum(1 for mention in visible_mentions if not mention.title)),
        "missing_text": int(sum(1 for mention in visible_mentions if not mention.text)),
        "missing_url": int(sum(1 for mention in visible_mentions if not mention.source_url)),
        "missing_source_type": int(sum(1 for mention in visible_mentions if not mention.source_type)),
        "missing_message_type": int(sum(1 for mention in visible_mentions if not mention.message_type)),
        "invalid_published_at_rows": int(stats.get("invalid_published_at_rows", 0)),
    }
    duplicate_stats = {
        "processed_rows": int(stats.get("processed_rows", len(mentions))),
        "dropped_empty_rows": int(stats.get("dropped_empty_rows", 0)),
        "exact_duplicates_removed": int(stats.get("exact_duplicates_removed", 0)),
        "visible_mentions": int(len(visible_mentions)),
    }
    warnings = list(split_guard["warnings"])
    if missing_fields["invalid_published_at_rows"] > 0:
        warnings.append("some rows were skipped because date/time parsing failed")
    if duplicate_stats["dropped_empty_rows"] > 0:
        warnings.append("some rows were skipped because title and text were both empty")
    return {
        "overall": summarize_label_balance(mentions),
        "duplicate_stats": duplicate_stats,
        "missing_and_invalid_fields": missing_fields,
        "split": {
            "boundaries": {
                "train_end": train_end.isoformat(),
                "val_end": val_end.isoformat(),
                "test_end": test_end.isoformat(),
            },
            "sizes": {
                "train": int(len(split.train)),
                "val": int(len(split.val)),
                "test": int(len(split.test)),
            },
            "label_guard": split_guard,
            "train_balance": summarize_label_balance(split.train),
            "val_balance": summarize_label_balance(split.val),
            "test_balance": summarize_label_balance(split.test),
        },
        "source_type_sentiment": _distribution_by_key(mentions, lambda mention: mention.source_type or "missing"),
        "message_type_sentiment": _distribution_by_key(mentions, lambda mention: mention.message_type or "missing"),
        "monthly_sentiment": _distribution_by_key(mentions, lambda mention: mention.published_at.strftime("%Y-%m")),
        "warnings": warnings,
    }
