from datetime import datetime, timedelta
import threading

import numpy as np

from prod_pipeline.api_models import InferEventsRequest
from prod_pipeline.constants import ONLINE_SERVICE_SCHEMA_VERSION
from prod_pipeline.embeddings import BaseEmbedder, HashEmbedder
from prod_pipeline.modeling import fit_models
from prod_pipeline.online import OnlineInferenceService
from prod_pipeline.runtime import near_deduplicate
from prod_pipeline.schemas import CanonicalMention


def test_near_deduplicate_marks_similar_recent_mentions():
    base = datetime(2026, 1, 1, 0, 0)
    mentions = [
        CanonicalMention(
            mention_id="m1",
            brand_id="x",
            published_at=base,
            raw_row_id=1,
            title="",
            text="a",
            final_text="a",
            normalized_text="a",
            source_type="s",
            message_type="m",
            source_url="",
            normalized_url="",
            message_hash="1",
        ),
        CanonicalMention(
            mention_id="m2",
            brand_id="x",
            published_at=base + timedelta(minutes=5),
            raw_row_id=2,
            title="",
            text="a",
            final_text="a",
            normalized_text="a",
            source_type="s",
            message_type="m",
            source_url="",
            normalized_url="",
            message_hash="2",
        ),
    ]
    embeddings = np.array([[1.0, 0.0], [0.999, 0.001]], dtype=np.float32)

    removed = near_deduplicate(mentions, embeddings, similarity_threshold=0.985)

    assert removed == 0
    assert mentions[1].near_duplicate_of is None


def test_near_deduplicate_marks_syndicated_rewrites_without_lowering_similarity_threshold():
    base = datetime(2026, 1, 1, 0, 0)
    mentions = [
        CanonicalMention(
            mention_id="m1",
            brand_id="x",
            published_at=base,
            raw_row_id=1,
            title="Red Wings plans flights to Israel from Moscow and Sochi",
            text=(
                "Red Wings plans to resume regular flights to Tel Aviv from Moscow, Sochi and Saint Petersburg. "
                "The carrier said ticket sales had started and flights would operate on the approved schedule. "
                "The company added that it was coordinating with aviation authorities on the relaunch."
            ),
            final_text=(
                "Red Wings plans flights to Israel from Moscow and Sochi\n\n"
                "Red Wings plans to resume regular flights to Tel Aviv from Moscow, Sochi and Saint Petersburg. "
                "The carrier said ticket sales had started and flights would operate on the approved schedule. "
                "The company added that it was coordinating with aviation authorities on the relaunch."
            ),
            normalized_text=(
                "red wings plans flights to israel from moscow and sochi "
                "red wings plans to resume regular flights to tel aviv from moscow sochi and saint petersburg "
                "the carrier said ticket sales had started and flights would operate on the approved schedule "
                "the company added that it was coordinating with aviation authorities on the relaunch"
            ),
            source_type="news",
            message_type="article",
            source_url="https://example.com/1",
            normalized_url="https://example.com/1",
            message_hash="1",
        ),
        CanonicalMention(
            mention_id="m2",
            brand_id="x",
            published_at=base + timedelta(hours=18),
            raw_row_id=2,
            title="Red Wings to relaunch Tel Aviv flights from Russian cities",
            text=(
                "Red Wings intends to relaunch flights to Tel Aviv from Moscow, Sochi and Saint Petersburg. "
                "According to the carrier, ticket sales are already open and the flights will run under the approved timetable. "
                "The airline said it continues to coordinate the restart with aviation authorities."
            ),
            final_text=(
                "Red Wings to relaunch Tel Aviv flights from Russian cities\n\n"
                "Red Wings intends to relaunch flights to Tel Aviv from Moscow, Sochi and Saint Petersburg. "
                "According to the carrier, ticket sales are already open and the flights will run under the approved timetable. "
                "The airline said it continues to coordinate the restart with aviation authorities."
            ),
            normalized_text=(
                "red wings to relaunch tel aviv flights from russian cities "
                "red wings intends to relaunch flights to tel aviv from moscow sochi and saint petersburg "
                "according to the carrier ticket sales are already open and the flights will run under the approved timetable "
                "the airline said it continues to coordinate the restart with aviation authorities"
            ),
            source_type="news",
            message_type="article",
            source_url="https://example.com/2",
            normalized_url="https://example.com/2",
            message_hash="2",
        ),
    ]
    embeddings = np.array([[1.0, 0.0], [0.80, 0.20]], dtype=np.float32)

    removed = near_deduplicate(mentions, embeddings, similarity_threshold=0.985)

    assert removed == 0
    assert mentions[1].near_duplicate_of is None


class FakeHashGpuEmbedder(BaseEmbedder):
    def __init__(self, *, device: str = "cuda", model_name: str = "test-e5") -> None:
        self._hash = HashEmbedder(n_features=64)
        self._device = device
        self._model_name = model_name

    def encode(self, texts, batch_size: int = 128):
        return self._hash.encode(texts, batch_size=batch_size)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        return self._device

    @property
    def backend(self) -> str:
        return "hash"


class OOMEventEmbedder(FakeHashGpuEmbedder):
    @property
    def backend(self) -> str:
        return "transformers"

    @property
    def model_name(self) -> str:
        return "failing-event-encoder"

    def encode(self, texts, batch_size: int = 128):
        raise RuntimeError("CUDA out of memory while encoding")


def _build_service(embedder: BaseEmbedder | None = None, event_embedder: BaseEmbedder | None = None) -> OnlineInferenceService:
    base = datetime(2026, 2, 20, 10, 0)
    train_mentions = [
        CanonicalMention(
            mention_id="train-1",
            brand_id="tbank",
            published_at=base,
            raw_row_id=1,
            title="",
            text="t-bank outage",
            final_text="t-bank outage",
            normalized_text="t-bank outage",
            source_type="social",
            message_type="post",
            source_url="",
            normalized_url="",
            message_hash="train-1",
            weak_relevance_label="relevant",
            weak_sentiment_label="negative",
            alias_hits=["t-bank"],
            brand_similarity=1.0,
        ),
        CanonicalMention(
            mention_id="train-2",
            brand_id="tbank",
            published_at=base + timedelta(minutes=1),
            raw_row_id=2,
            title="",
            text="t-bank fixed issue",
            final_text="t-bank fixed issue",
            normalized_text="t-bank fixed issue",
            source_type="social",
            message_type="post",
            source_url="",
            normalized_url="",
            message_hash="train-2",
            weak_relevance_label="relevant",
            weak_sentiment_label="positive",
            alias_hits=["t-bank"],
            brand_similarity=1.0,
        ),
        CanonicalMention(
            mention_id="train-3",
            brand_id="tbank",
            published_at=base + timedelta(minutes=2),
            raw_row_id=3,
            title="",
            text="t-bank update",
            final_text="t-bank update",
            normalized_text="t-bank update",
            source_type="news",
            message_type="post",
            source_url="",
            normalized_url="",
            message_hash="train-3",
            weak_relevance_label="relevant",
            weak_sentiment_label="neutral",
            alias_hits=["t-bank"],
            brand_similarity=1.0,
        ),
        CanonicalMention(
            mention_id="train-4",
            brand_id="tbank",
            published_at=base + timedelta(minutes=3),
            raw_row_id=4,
            title="",
            text="weather",
            final_text="weather",
            normalized_text="weather",
            source_type="social",
            message_type="post",
            source_url="",
            normalized_url="",
            message_hash="train-4",
            weak_relevance_label="irrelevant",
            weak_sentiment_label="neutral",
        ),
    ]
    val_mentions = [
        CanonicalMention(
            mention_id="val-1",
            brand_id="tbank",
            published_at=base + timedelta(days=1),
            raw_row_id=5,
            title="",
            text="t-bank app is down",
            final_text="t-bank app is down",
            normalized_text="t-bank app is down",
            source_type="social",
            message_type="post",
            source_url="",
            normalized_url="",
            message_hash="val-1",
            weak_relevance_label="relevant",
            weak_sentiment_label="negative",
            alias_hits=["t-bank"],
            brand_similarity=1.0,
        ),
        CanonicalMention(
            mention_id="val-2",
            brand_id="tbank",
            published_at=base + timedelta(days=1, minutes=1),
            raw_row_id=6,
            title="",
            text="t-bank promo",
            final_text="t-bank promo",
            normalized_text="t-bank promo",
            source_type="bot",
            message_type="post",
            source_url="",
            normalized_url="",
            message_hash="val-2",
            weak_relevance_label="relevant",
            weak_sentiment_label="neutral",
            alias_hits=["t-bank"],
            brand_similarity=1.0,
        ),
        CanonicalMention(
            mention_id="val-3",
            brand_id="tbank",
            published_at=base + timedelta(days=1, minutes=2),
            raw_row_id=7,
            title="",
            text="concert tonight",
            final_text="concert tonight",
            normalized_text="concert tonight",
            source_type="social",
            message_type="post",
            source_url="",
            normalized_url="",
            message_hash="val-3",
            weak_relevance_label="irrelevant",
            weak_sentiment_label="neutral",
        ),
    ]
    training_embedder = HashEmbedder(n_features=64)
    train_embeddings = training_embedder.encode([mention.final_text for mention in train_mentions])
    val_embeddings = training_embedder.encode([mention.final_text for mention in val_mentions])
    models, _ = fit_models(
        train_mentions,
        val_mentions,
        train_embeddings,
        val_embeddings,
        encoder_name="test-e5",
        sentiment_model_family="catboost",
    )
    manifest = {
        "service_schema_version": ONLINE_SERVICE_SCHEMA_VERSION,
        "training_completed_at": "2026-03-15T00:00:00Z",
        "encoder_name": "test-e5",
        "expected_embedding_dimension": 64,
        "metadata": models.metadata,
    }
    score_embedder = embedder or FakeHashGpuEmbedder()
    runtime_event_embedder = event_embedder or score_embedder
    return OnlineInferenceService(models=models, embedder=score_embedder, event_embedder=runtime_event_embedder, manifest=manifest)


def _request_payload() -> InferEventsRequest:
    return InferEventsRequest.model_validate(
        {
            "request_id": "runtime-1",
            "brand": {
                "brand_id": "tbank",
                "canonical_name": "T-Bank",
                "aliases": ["t-bank", "tbank"],
                "exclusions": [],
            },
            "messages": [
                {
                    "message_id": "m1",
                    "title": "Outage",
                    "text": "T-Bank app is down again",
                    "timestamp": "2026-03-01T10:00:00Z",
                    "source_type": "social",
                    "message_type": "post",
                    "url": "https://example.com/runtime-1",
                },
                {
                    "message_id": "m2",
                    "title": "Promo",
                    "text": "T-Bank cashback promo is live",
                    "timestamp": "2026-03-01T13:00:00Z",
                    "source_type": "bot",
                    "message_type": "post",
                    "url": "https://example.com/runtime-2",
                },
            ],
        }
    )


def test_infer_events_cleans_up_device_memory(monkeypatch):
    service = _build_service()
    cleanup_calls = []

    monkeypatch.setenv("PROD_PIPELINE_EMPTY_CACHE_AFTER_REQUEST", "1")
    monkeypatch.setattr("prod_pipeline.online.cleanup_device_memory", lambda device: cleanup_calls.append(device))
    monkeypatch.setattr(
        "prod_pipeline.online.device_memory_stats",
        lambda device: {"allocated_mb": 10.0, "reserved_mb": 12.0, "peak_allocated_mb": 15.0},
    )

    result = service.infer_events(_request_payload())

    assert result.relevant_count == 2
    assert cleanup_calls
    assert any(call == "cuda" for call in cleanup_calls)


def test_infer_events_skips_cleanup_device_memory_on_success_when_disabled(monkeypatch):
    service = _build_service()
    cleanup_calls = []

    monkeypatch.setenv("PROD_PIPELINE_EMPTY_CACHE_AFTER_REQUEST", "0")
    monkeypatch.setattr("prod_pipeline.online.cleanup_device_memory", lambda device: cleanup_calls.append(device))
    monkeypatch.setattr("prod_pipeline.online.device_memory_stats", lambda device: {})

    result = service.infer_events(_request_payload())

    assert result.relevant_count == 2
    assert cleanup_calls == []


def test_infer_events_falls_back_to_scoring_encoder_when_event_encoder_fails(monkeypatch):
    service = _build_service(event_embedder=OOMEventEmbedder())
    monkeypatch.setattr("prod_pipeline.online.device_memory_stats", lambda device: {})
    cleanup_calls = []
    monkeypatch.setattr("prod_pipeline.online.cleanup_device_memory", lambda device: cleanup_calls.append(device))

    result = service.infer_events(_request_payload())

    assert result.events
    explanation = result.events[0].explanation
    assert explanation is not None
    assert explanation["grouping_mode"] == "scoring-encoder-fallback"
    assert explanation["fallback_reason"] is not None
    assert any(call == "cuda" for call in cleanup_calls)
