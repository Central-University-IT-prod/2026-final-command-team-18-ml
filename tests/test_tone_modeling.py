import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from prod_pipeline.modeling import _classify_sentiment, _resolve_tone_training_mentions, build_feature_dicts
from prod_pipeline.schemas import CanonicalMention


def _mention(
    mention_id: str,
    text: str,
    *,
    weak_relevance_label: str = "relevant",
    weak_sentiment_label: str = "negative",
    alias_hits=None,
    adverse_categories=None,
    headline_adverse_categories=None,
    adverse_category_counts=None,
    headline_adverse_category_counts=None,
) -> CanonicalMention:
    return CanonicalMention(
        mention_id=mention_id,
        brand_id="tbank",
        published_at=datetime(2026, 3, 1, 12, 0, 0) + timedelta(minutes=int(mention_id.split("-")[-1])),
        raw_row_id=1,
        title=text,
        text=text,
        final_text=text,
        normalized_text=text.lower(),
        normalized_title=text.lower(),
        source_type="news",
        message_type="post",
        source_url="",
        normalized_url="",
        message_hash=mention_id,
        weak_relevance_label=weak_relevance_label,
        weak_sentiment_label=weak_sentiment_label,
        alias_hits=list(alias_hits if alias_hits is not None else ["t-bank"]),
        heuristic_tags=["short_or_colloquial"],
        adverse_categories=list(adverse_categories or []),
        headline_adverse_categories=list(headline_adverse_categories or adverse_categories or []),
        adverse_category_counts=dict(adverse_category_counts or {category: 1 for category in adverse_categories or []}),
        headline_adverse_category_counts=dict(
            headline_adverse_category_counts or {category: 1 for category in headline_adverse_categories or adverse_categories or []}
        ),
    )


def test_resolve_tone_training_mentions_excludes_irrelevant_and_conflicts():
    kept, conflicts, stats = _resolve_tone_training_mentions(
        [
            _mention("m-1", "ФАС оштрафовала Альфа-Банк", weak_relevance_label="relevant", weak_sentiment_label="negative"),
            _mention("m-2", "ФАС оштрафовала Альфа-Банк", weak_relevance_label="irrelevant", weak_sentiment_label="negative"),
            _mention("m-3", "Сбой в мобильном приложении", weak_relevance_label="relevant", weak_sentiment_label="negative"),
            _mention("m-4", "Сбой в мобильном приложении", weak_relevance_label="relevant", weak_sentiment_label="positive"),
        ],
        split_name="train",
    )

    assert [mention.mention_id for mention in kept] == ["m-1"]
    assert stats["dropped_irrelevant_only_groups"] == 0
    assert stats["relevance_conflict_groups"] == 1
    assert stats["dropped_conflict_groups"] == 1
    assert len(conflicts) == 1
    assert conflicts[0]["reason"] == "mixed_tone_labels"


def test_resolve_tone_training_mentions_keeps_relevant_rows_without_alias_hits():
    kept, conflicts, stats = _resolve_tone_training_mentions(
        [
            _mention("m-1", "Neutral market update", weak_relevance_label="relevant", weak_sentiment_label="neutral", alias_hits=[]),
            _mention("m-2", "Service outage", weak_relevance_label="relevant", weak_sentiment_label="negative", alias_hits=[]),
        ],
        split_name="train",
    )
    assert [mention.mention_id for mention in kept] == ["m-1", "m-2"]
    assert conflicts == []
    assert stats["kept_rows"] == 2


def test_adverse_signal_features_are_deterministic():
    mention = _mention(
        "m-1",
        "Сбой в приложении и расследование ФАС",
        adverse_categories=["outage", "regulatory_legal"],
        headline_adverse_categories=["outage", "regulatory_legal"],
        adverse_category_counts={"outage": 2, "regulatory_legal": 1},
        headline_adverse_category_counts={"outage": 1, "regulatory_legal": 1},
    )
    rows = build_feature_dicts([mention], feature_block="E+A+B")
    payload = rows[0]

    assert payload["heuristic_tag=short_or_colloquial"] == 1
    assert payload["adverse_full_count=outage"] == 2
    assert payload["adverse_title_count=regulatory_legal"] == 1
    assert payload["headline_adverse_hit_flag"] == 1
    assert payload["severe_adverse_hit_flag"] == 1


def test_thresholded_guarded_classification_matches_curated_adverse_cases():
    fixture_path = Path(__file__).parent / "fixtures" / "adverse_tone_cases.json"
    cases = json.loads(fixture_path.read_text(encoding="utf-8"))
    metadata = {
        "sentiment_thresholds": {
            "negative": 0.30,
            "positive": 0.45,
            "selection_version": "tone-threshold-v1",
        }
    }

    for index, case in enumerate(cases, start=1):
        mention = _mention(
            f"m-{index}",
            case["text"],
            weak_sentiment_label="negative",
            adverse_categories=case["adverse_categories"],
            headline_adverse_categories=case["headline_adverse_categories"],
        )
        probs = case["probabilities"]
        label, guard_applied, guard_reason = _classify_sentiment(
            metadata,
            probs["negative"],
            probs["neutral"],
            probs["positive"],
            mention=mention,
        )
        assert label == case["expected_label"]
        if case["expected_label"] != "positive":
            assert guard_applied or probs["negative"] >= metadata["sentiment_thresholds"]["negative"]
        if guard_applied:
            assert guard_reason
