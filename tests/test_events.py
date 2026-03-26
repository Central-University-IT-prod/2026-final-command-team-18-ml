from datetime import datetime, timedelta

import numpy as np

from prod_pipeline.config import BrandConfig
from prod_pipeline.events import RuntimeState, assign_events
from prod_pipeline.schemas import CanonicalMention


def make_mention(mention_id: str, minute: int, text: str) -> CanonicalMention:
    published_at = datetime(2026, 1, 1, 12, 0) + timedelta(minutes=minute)
    return CanonicalMention(
        mention_id=mention_id,
        brand_id="test",
        published_at=published_at,
        raw_row_id=minute,
        title="",
        text=text,
        final_text=text,
        normalized_text=text.lower(),
        source_type="social",
        message_type="post",
        source_url="",
        normalized_url="",
        message_hash=mention_id,
        alias_hits=["test"],
        exclusion_hits=[],
        relevance_score=1.0,
        relevance_label="relevant",
        sentiment_label="negative",
        p_negative=0.9,
        p_neutral=0.05,
        p_positive=0.05,
        brand_similarity=1.0,
    )


def test_assign_events_groups_close_mentions():
    config = BrandConfig(
        brand_id="test",
        canonical_name="Test",
        aliases=["test"],
        exclusions=[],
    )
    mentions = [
        make_mention("m1", 0, "bank outage in app"),
        make_mention("m2", 3, "bank outage in app today"),
    ]
    embeddings = np.array([[1.0, 0.0], [0.99, 0.01]], dtype=np.float32)
    state = RuntimeState(dim=2)

    assign_events(mentions, embeddings, config, state)

    assert mentions[0].event_id == mentions[1].event_id
    assert len(state.event_mentions) == 1


def test_assign_events_separates_strongly_opposite_tone_when_semantics_are_close():
    config = BrandConfig(
        brand_id="test",
        canonical_name="Test",
        aliases=["test"],
        exclusions=[],
    )
    negative = make_mention("m1", 0, "bank outage in app")
    positive = make_mention("m2", 4, "support fixed the outage")
    positive.sentiment_label = "positive"
    positive.p_negative = 0.05
    positive.p_neutral = 0.10
    positive.p_positive = 0.85
    mentions = [negative, positive]
    embeddings = np.array([[1.0, 0.0], [0.95, 0.05]], dtype=np.float32)
    state = RuntimeState(dim=2)

    assign_events(mentions, embeddings, config, state)

    assert len(state.event_mentions) == 2
    assert mentions[0].event_id != mentions[1].event_id


def test_assign_events_respects_distance_threshold_env(monkeypatch):
    config = BrandConfig(
        brand_id="test",
        canonical_name="Test",
        aliases=["test"],
        exclusions=[],
    )
    mentions_loose = [
        make_mention("m1", 0, "bank outage in app"),
        make_mention("m2", 5, "bank outage on website"),
    ]
    mentions_tight = [
        make_mention("m1", 0, "bank outage in app"),
        make_mention("m2", 5, "bank outage on website"),
    ]
    embeddings = np.array([[1.0, 0.0], [0.88, 0.475]], dtype=np.float32)

    monkeypatch.setenv("PROD_PIPELINE_EVENT_CLUSTER_DISTANCE_THRESHOLD", "0.20")
    state_loose = RuntimeState(dim=2)
    assign_events(mentions_loose, embeddings, config, state_loose)

    monkeypatch.setenv("PROD_PIPELINE_EVENT_CLUSTER_DISTANCE_THRESHOLD", "0.08")
    state_tight = RuntimeState(dim=2)
    assign_events(mentions_tight, embeddings, config, state_tight)

    assert len(state_loose.event_mentions) == 1
    assert len(state_tight.event_mentions) == 2
