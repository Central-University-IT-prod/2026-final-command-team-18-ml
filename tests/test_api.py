import json
from datetime import datetime, timedelta
from pathlib import Path
import threading

from fastapi.testclient import TestClient
import pytest

from prod_pipeline.api import app
from prod_pipeline.constants import ONLINE_SERVICE_SCHEMA_VERSION
from prod_pipeline.embeddings import BaseEmbedder, HashEmbedder
from prod_pipeline.modeling import fit_models
from prod_pipeline.online import OnlineInferenceService, describe_artifact_bundle, load_online_inference_service
from prod_pipeline.schemas import CanonicalMention

FIXTURE_DIR = Path(__file__).parent / "fixtures"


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


def _make_training_mention(
    mention_id: str,
    text: str,
    published_at: datetime,
    weak_relevance_label: str,
    weak_sentiment_label: str,
    *,
    alias_hits=None,
    source_type: str = "social",
    message_type: str = "post",
) -> CanonicalMention:
    alias_hits = alias_hits or []
    return CanonicalMention(
        mention_id=mention_id,
        brand_id="tbank",
        published_at=published_at,
        raw_row_id=int(mention_id.split("-")[-1]),
        title="",
        text=text,
        final_text=text,
        normalized_text=text.lower(),
        source_type=source_type,
        message_type=message_type,
        source_url="",
        normalized_url="",
        message_hash=mention_id,
        weak_relevance_label=weak_relevance_label,
        weak_sentiment_label=weak_sentiment_label,
        alias_hits=alias_hits,
        exclusion_hits=[],
        brand_similarity=1.0 if alias_hits else 0.0,
    )


def _build_online_service() -> OnlineInferenceService:
    base = datetime(2026, 2, 20, 10, 0)
    train_mentions = [
        _make_training_mention("train-1", "t-bank app is down", base, "relevant", "negative", alias_hits=["t-bank"]),
        _make_training_mention("train-2", "cannot login t-bank", base + timedelta(minutes=1), "relevant", "negative", alias_hits=["t-bank"]),
        _make_training_mention("train-3", "t-bank transfer failed", base + timedelta(minutes=2), "relevant", "negative", alias_hits=["t-bank"]),
        _make_training_mention("train-4", "thanks t-bank support", base + timedelta(minutes=3), "relevant", "positive", alias_hits=["t-bank"]),
        _make_training_mention("train-5", "love t-bank cashback", base + timedelta(minutes=4), "relevant", "positive", alias_hits=["t-bank"]),
        _make_training_mention("train-6", "t-bank fixed the issue", base + timedelta(minutes=5), "relevant", "positive", alias_hits=["t-bank"]),
        _make_training_mention("train-7", "t-bank launched update", base + timedelta(minutes=6), "relevant", "neutral", alias_hits=["t-bank"]),
        _make_training_mention("train-8", "news about t-bank office", base + timedelta(minutes=7), "relevant", "neutral", alias_hits=["t-bank"]),
        _make_training_mention("train-9", "reading t-bank tariff", base + timedelta(minutes=8), "relevant", "neutral", alias_hits=["t-bank"]),
        _make_training_mention("train-10", "weather is sunny", base + timedelta(minutes=9), "irrelevant", "neutral"),
        _make_training_mention("train-11", "football match tonight", base + timedelta(minutes=10), "irrelevant", "neutral"),
        _make_training_mention("train-12", "movie review and popcorn", base + timedelta(minutes=11), "irrelevant", "neutral"),
    ]
    val_mentions = [
        _make_training_mention("val-1", "t-bank app not working", base + timedelta(days=1), "relevant", "negative", alias_hits=["t-bank"]),
        _make_training_mention("val-2", "t-bank support helped", base + timedelta(days=1, minutes=1), "relevant", "positive", alias_hits=["t-bank"]),
        _make_training_mention("val-3", "t-bank product announcement", base + timedelta(days=1, minutes=2), "relevant", "neutral", alias_hits=["t-bank"]),
        _make_training_mention("val-4", "city concert tonight", base + timedelta(days=1, minutes=3), "irrelevant", "neutral"),
        _make_training_mention("val-5", "gardening tips", base + timedelta(days=1, minutes=4), "irrelevant", "neutral"),
        _make_training_mention("val-6", "new cafe opened", base + timedelta(days=1, minutes=5), "irrelevant", "neutral"),
    ]
    embedder = HashEmbedder(n_features=64)
    train_embeddings = embedder.encode([mention.final_text for mention in train_mentions])
    val_embeddings = embedder.encode([mention.final_text for mention in val_mentions])
    models, _ = fit_models(train_mentions, val_mentions, train_embeddings, val_embeddings, encoder_name=embedder.model_name)
    manifest = {
        "service_schema_version": ONLINE_SERVICE_SCHEMA_VERSION,
        "training_completed_at": "2026-03-13T00:00:00Z",
        "encoder_name": embedder.model_name,
        "expected_embedding_dimension": 64,
        "metadata": models.metadata,
    }
    return OnlineInferenceService(models=models, embedder=embedder, manifest=manifest)


def _write_artifact_bundle(path: Path) -> None:
    service = _build_online_service()
    service.models.metadata["encoder_name"] = "test-e5"
    service.models.save(path / "models.joblib")
    (path / "training_manifest.json").write_text(
        json.dumps(
            {
                "service_schema_version": ONLINE_SERVICE_SCHEMA_VERSION,
                "training_completed_at": "2026-03-14T10:52:09Z",
                "encoder_name": "test-e5",
                "expected_embedding_dimension": 64,
                "metadata": service.models.metadata,
            }
        ),
        encoding="utf-8",
    )


def _legacy_desktop_request_payload() -> dict:
    legacy = json.loads((FIXTURE_DIR / "desktop_legacy_response.json").read_text(encoding="utf-8"))
    base = datetime(2026, 3, 15, 12, 0)
    messages = []
    for index, item in enumerate(legacy["result"]["messages"]):
        messages.append(
            {
                "message_id": str(item["id"]),
                "title": item.get("title", ""),
                "text": item.get("body", ""),
                "timestamp": (base + timedelta(minutes=index)).isoformat() + "Z",
                "source_type": item.get("source_key", ""),
                "message_type": "post",
                "url": item.get("url", ""),
            }
        )
    return {
        "request_id": "desktop-replay",
        "brand": {
            "brand_id": "tbank",
            "canonical_name": "T-Bank",
            "aliases": ["т-банк", "тбанк", "тинькофф", "t-bank", "tbank"],
            "exclusions": [],
        },
        "messages": messages,
    }


def test_openapi_contains_only_mvp_paths():
    client = TestClient(app)
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema["servers"] == [{"url": "https://example.com/ml"}]
    paths = set(schema["paths"])
    assert paths == {"/health", "/ready", "/v1/info", "/v1/events:infer"}

    infer_operation = schema["paths"]["/v1/events:infer"]["post"]
    assert infer_operation["summary"] == "Score messages and group events"
    assert infer_operation["tags"] == ["inference"]
    assert "return_mentions=true" in infer_operation["description"]
    assert set(infer_operation["responses"]) >= {"200", "422", "503"}
    assert "examples" in infer_operation["responses"]["503"]["content"]["application/json"]
    assert "default" in infer_operation["requestBody"]["content"]["application/json"]["examples"]


def test_swagger_ui_route_is_available():
    client = TestClient(app)
    response = client.get("/docs")
    assert response.status_code == 200
    assert "Swagger UI" in response.text


def test_health_and_validation_error_envelope():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

    invalid = client.post("/v1/events:infer", json={"request_id": "bad"})
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "validation_error"


def test_ready_and_artifact_loading(monkeypatch, tmp_path: Path):
    artifact_dir = tmp_path / "bundle"
    artifact_dir.mkdir()
    _write_artifact_bundle(artifact_dir)

    summary = describe_artifact_bundle(artifact_dir)
    assert summary["models_ready"] is True
    assert summary["manifest_ready"] is True
    assert summary["online_compatible"] is True

    monkeypatch.delenv("PROD_PIPELINE_EVENT_ENCODER_BACKEND", raising=False)
    monkeypatch.delenv("PROD_PIPELINE_EVENT_ENCODER_MODEL", raising=False)
    monkeypatch.setattr("prod_pipeline.online.build_embedder", lambda backend, model_name: FakeProdEmbedder(64, "test-e5"))
    service = load_online_inference_service(artifact_dir)
    assert service.model_info.encoder_name == "test-e5"
    assert service.event_embedder is service.embedder

    previous_service = getattr(app.state, "online_service", None)
    previous_error = getattr(app.state, "ready_error", None)
    client = TestClient(app)
    try:
        app.state.online_service = service
        app.state.ready_error = None
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json()["result"]["model_info"]["schema_version"] == ONLINE_SERVICE_SCHEMA_VERSION
    finally:
        app.state.online_service = previous_service
        app.state.ready_error = previous_error


def test_load_online_service_falls_back_when_event_encoder_is_unavailable(monkeypatch, tmp_path: Path):
    artifact_dir = tmp_path / "bundle"
    artifact_dir.mkdir()
    _write_artifact_bundle(artifact_dir)

    calls = {"count": 0}

    def _build_embedder(backend, model_name, device_override=None):
        calls["count"] += 1
        if calls["count"] == 1:
            return FakeProdEmbedder(64, "test-e5")
        raise OSError("event encoder cache is missing")

    monkeypatch.setenv("PROD_PIPELINE_EVENT_ENCODER_BACKEND", "transformers")
    monkeypatch.setenv("PROD_PIPELINE_EVENT_ENCODER_MODEL", "ai-forever/ruBert-base")
    monkeypatch.setattr("prod_pipeline.online.build_embedder", _build_embedder)
    service = load_online_inference_service(artifact_dir)

    assert service.startup_grouping_mode == "startup-scoring-encoder-fallback"
    assert service.startup_degraded_reason is not None
    assert service.event_embedder is service.embedder


def test_ready_returns_503_when_not_configured():
    previous_service = getattr(app.state, "online_service", None)
    previous_error = getattr(app.state, "ready_error", None)
    client = TestClient(app)
    try:
        app.state.online_service = None
        app.state.ready_error = "Online inference service is not configured."
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["status"] == "error"
    finally:
        app.state.online_service = previous_service
        app.state.ready_error = previous_error


def test_infer_events_processes_all_non_empty_messages_without_online_keyword_filtering():
    previous_service = getattr(app.state, "online_service", None)
    previous_error = getattr(app.state, "ready_error", None)
    client = TestClient(app)
    try:
        app.state.online_service = _build_online_service()
        app.state.ready_error = None
        response = client.post(
            "/v1/events:infer",
            json={
                "request_id": "req-1",
                "brand": {
                    "brand_id": "tbank",
                    "canonical_name": "T-Bank",
                    "aliases": ["t-bank", "tbank"],
                    "exclusions": ["t-mobile"],
                },
                "messages": [
                    {
                        "message_id": "m1",
                        "title": "T-Bank app issue",
                        "text": "T-Bank app is down again",
                        "timestamp": "2026-03-01T10:00:00Z",
                        "source_type": "social",
                        "message_type": "post",
                        "url": "https://example.com/1",
                    },
                    {
                        "message_id": "m2",
                        "title": "Login",
                        "text": "Cannot login to T-Bank app",
                        "timestamp": "2026-03-01T10:03:00Z",
                        "source_type": "social",
                        "message_type": "post",
                        "url": "https://example.com/2",
                    },
                    {
                        "message_id": "m3",
                        "title": "Duplicate",
                        "text": "Cannot login to T-Bank app",
                        "timestamp": "2026-03-01T10:04:00Z",
                        "source_type": "social",
                        "message_type": "post",
                        "url": "https://example.com/2",
                    },
                    {
                        "message_id": "m4",
                        "title": "Bot promo",
                        "text": "T-Bank bot sent a promo update",
                        "timestamp": "2026-03-01T10:06:00Z",
                        "source_type": "bot",
                        "message_type": "message",
                        "url": "https://example.com/4",
                    },
                    {
                        "message_id": "m5",
                        "title": "Other topic",
                        "text": "Weather is nice today",
                        "timestamp": "2026-03-01T10:15:00Z",
                        "source_type": "social",
                        "message_type": "post",
                        "url": "https://example.com/5",
                    },
                ],
                "return_mentions": True,
            },
        )
        assert response.status_code == 200
        result = response.json()["result"]
        mention_ids = {mention["message_id"] for mention in result["mentions"]}
        assert result["processed_count"] == 5
        assert result["duplicate_count"] == 0
        assert result["relevant_count"] == 5
        assert mention_ids == {"m1", "m2", "m3", "m4", "m5"}
        assert len(result["events"]) >= 1
        assert all(mention["relevance_label"] == "relevant" for mention in result["mentions"])
    finally:
        app.state.online_service = previous_service
        app.state.ready_error = previous_error


def test_infer_events_returns_mentions_by_default():
    previous_service = getattr(app.state, "online_service", None)
    previous_error = getattr(app.state, "ready_error", None)
    client = TestClient(app)
    try:
        app.state.online_service = _build_online_service()
        app.state.ready_error = None
        response = client.post(
            "/v1/events:infer",
            json={
                "request_id": "req-default-mentions",
                "brand": {
                    "brand_id": "tbank",
                    "canonical_name": "T-Bank",
                    "aliases": ["t-bank", "tbank"],
                    "exclusions": [],
                },
                "messages": [
                    {
                        "message_id": "m1",
                        "title": "T-Bank app issue",
                        "text": "T-Bank app is down again",
                        "timestamp": "2026-03-01T10:00:00Z",
                        "source_type": "social",
                        "message_type": "post",
                        "url": "https://example.com/default-1",
                    }
                ],
            },
        )
        assert response.status_code == 200
        result = response.json()["result"]
        assert result["mentions"] is not None
        assert len(result["mentions"]) == 1
        assert result["events"][0]["cohesion_score"] is not None
        assert "explanation" in result["events"][0]
        assert "risk_components" in result["events"][0]["explanation"]
        assert {
            "message_id",
            "relevance_score",
            "relevance_label",
            "risk_score",
            "sentiment_label",
            "confidence",
            "low_confidence",
            "explanation",
            "event_id",
        } <= set(result["mentions"][0].keys())
        assert {"p_negative", "p_neutral", "p_positive"}.isdisjoint(result["mentions"][0].keys())
        assert result["events"][0]["risk_score"] == pytest.approx(result["mentions"][0]["risk_score"])
    finally:
        app.state.online_service = previous_service
        app.state.ready_error = previous_error


def test_infer_events_can_suppress_mentions_explicitly():
    previous_service = getattr(app.state, "online_service", None)
    previous_error = getattr(app.state, "ready_error", None)
    client = TestClient(app)
    try:
        app.state.online_service = _build_online_service()
        app.state.ready_error = None
        response = client.post(
            "/v1/events:infer",
            json={
                "request_id": "req-no-mentions",
                "brand": {
                    "brand_id": "tbank",
                    "canonical_name": "T-Bank",
                    "aliases": ["t-bank", "tbank"],
                    "exclusions": [],
                },
                "messages": [
                    {
                        "message_id": "m1",
                        "title": "T-Bank app issue",
                        "text": "T-Bank app is down again",
                        "timestamp": "2026-03-01T10:00:00Z",
                        "source_type": "social",
                        "message_type": "post",
                        "url": "https://example.com/no-mentions-1",
                    }
                ],
                "return_mentions": False,
            },
        )
        assert response.status_code == 200
        assert response.json()["result"]["mentions"] is None
    finally:
        app.state.online_service = previous_service
        app.state.ready_error = previous_error


def test_infer_events_separates_distinct_keyword_events():
    previous_service = getattr(app.state, "online_service", None)
    previous_error = getattr(app.state, "ready_error", None)
    client = TestClient(app)
    try:
        app.state.online_service = _build_online_service()
        app.state.ready_error = None
        response = client.post(
            "/v1/events:infer",
            json={
                "request_id": "req-multi",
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
                        "text": "T-Bank app is down and customers cannot log in",
                        "timestamp": "2026-03-01T10:00:00Z",
                        "source_type": "social",
                        "message_type": "post",
                        "url": "https://example.com/outage-1",
                    },
                    {
                        "message_id": "m2",
                        "title": "Transfers",
                        "text": "T-Bank transfers are failing again this morning",
                        "timestamp": "2026-03-01T10:05:00Z",
                        "source_type": "social",
                        "message_type": "post",
                        "url": "https://example.com/outage-2",
                    },
                    {
                        "message_id": "m3",
                        "title": "Deposit rates",
                        "text": "T-Bank increased deposit rates for premium clients",
                        "timestamp": "2026-03-01T14:00:00Z",
                        "source_type": "news",
                        "message_type": "post",
                        "url": "https://example.com/rates-1",
                    },
                    {
                        "message_id": "m4",
                        "title": "Promo bot",
                        "text": "T-Bank bot sent a new cashback promo this evening",
                        "timestamp": "2026-03-01T18:00:00Z",
                        "source_type": "bot",
                        "message_type": "post",
                        "url": "https://example.com/promo-1",
                    },
                ],
            },
        )
        assert response.status_code == 200
        payload = response.json()["result"]
        assert len(payload["events"]) >= 2
        event_ids = {item["event_id"] for item in payload["mentions"]}
        assert len(event_ids) >= 2
    finally:
        app.state.online_service = previous_service
        app.state.ready_error = previous_error


def test_desktop_legacy_fixture_replay_keeps_current_api_shape():
    previous_service = getattr(app.state, "online_service", None)
    previous_error = getattr(app.state, "ready_error", None)
    client = TestClient(app)
    try:
        app.state.online_service = _build_online_service()
        app.state.ready_error = None
        response = client.post("/v1/events:infer", json=_legacy_desktop_request_payload())
        assert response.status_code == 200
        result = response.json()["result"]
        assert result["processed_count"] == 110
        assert result["relevant_count"] == 110
        assert "topic" not in result
        assert "messages" not in result
        assert len(result["mentions"]) == 110
    finally:
        app.state.online_service = previous_service
        app.state.ready_error = previous_error


def test_infer_events_collapses_syndicated_story_copies_before_grouping():
    previous_service = getattr(app.state, "online_service", None)
    previous_error = getattr(app.state, "ready_error", None)
    client = TestClient(app)
    try:
        app.state.online_service = _build_online_service()
        app.state.ready_error = None
        response = client.post(
            "/v1/events:infer",
            json={
                "request_id": "req-syndicated",
                "brand": {
                    "brand_id": "tbank",
                    "canonical_name": "T-Bank",
                    "aliases": ["t-bank", "tbank"],
                    "exclusions": [],
                },
                "messages": [
                    {
                        "message_id": "m1",
                        "title": "T-Bank resumes flights promotion in app",
                        "text": (
                            "T-Bank announced inside the app that Red Wings plans to resume flights to Tel Aviv "
                            "from Moscow, Sochi and Saint Petersburg. Ticket sales have started and flights will "
                            "operate on the approved schedule, the carrier said."
                        ),
                        "timestamp": "2026-03-01T10:00:00Z",
                        "source_type": "news",
                        "message_type": "article",
                        "url": "https://example.com/story-a",
                    },
                    {
                        "message_id": "m2",
                        "title": "T-Bank app highlights Red Wings Tel Aviv return",
                        "text": (
                            "T-Bank highlighted that Red Wings intends to relaunch flights to Tel Aviv from "
                            "Moscow, Sochi and Saint Petersburg. According to the carrier, ticket sales are already "
                            "open and the flights will run under the approved timetable."
                        ),
                        "timestamp": "2026-03-02T04:00:00Z",
                        "source_type": "news",
                        "message_type": "article",
                        "url": "https://example.com/story-b",
                    },
                    {
                        "message_id": "m3",
                        "title": "T-Bank cashback update",
                        "text": "T-Bank launched a new cashback campaign for travel spending.",
                        "timestamp": "2026-03-02T05:00:00Z",
                        "source_type": "news",
                        "message_type": "article",
                        "url": "https://example.com/story-c",
                    },
                ],
                "return_mentions": True,
            },
        )
        assert response.status_code == 200
        result = response.json()["result"]
        mention_ids = {mention["message_id"] for mention in result["mentions"]}
        assert result["duplicate_count"] == 0
        assert result["relevant_count"] == 3
        assert mention_ids == {"m1", "m2", "m3"}
    finally:
        app.state.online_service = previous_service
        app.state.ready_error = previous_error


def test_infer_events_logs_request_summary_without_message_text(caplog):
    service = _build_online_service()
    payload = _legacy_desktop_request_payload()
    request_text = payload["messages"][0]["text"]
    from prod_pipeline.api_models import InferEventsRequest

    caplog.set_level("INFO", logger="prod_pipeline")
    result = service.infer_events(InferEventsRequest.model_validate(payload))

    assert result.relevant_count == 110
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "infer_stage request_id=desktop-replay brand_id=tbank stage=canonicalize" in messages
    assert "infer_complete request_id=desktop-replay brand_id=tbank" in messages
    assert "processed=110" in messages
    assert "included=110" in messages
    assert "score_embed_ms=" in messages
    assert "event_embed_ms=" in messages
    assert "total_embed_ms=" in messages
    assert "grouping_mode=shared-scoring-encoder" in messages
    assert "event_embed_ms=0.00" in messages
    assert request_text not in messages


def test_infer_events_reuses_scoring_embeddings_for_equivalent_event_embedder(caplog):
    service = _build_online_service()
    service.event_embedder = FakeProdEmbedder(64, service.embedder.model_name)
    payload = {
        "request_id": "shared-embed-1",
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
                "url": "https://example.com/1",
            }
        ],
        "return_mentions": True,
    }
    from prod_pipeline.api_models import InferEventsRequest

    caplog.set_level("INFO", logger="prod_pipeline")
    result = service.infer_events(InferEventsRequest.model_validate(payload))

    assert result.events[0].explanation["grouping_mode"] == "shared-scoring-encoder"
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "grouping_mode=shared-scoring-encoder" in messages
    assert "event_embed_ms=0.00" in messages


def test_app_lifespan_logs_startup_and_ready_summary(monkeypatch, caplog):
    service = _build_online_service()
    monkeypatch.setenv("PROD_PIPELINE_ARTIFACTS_DIR", "/tmp/model-bundle")
    monkeypatch.setenv("PROD_PIPELINE_ENCODER_MODEL", "test-e5")
    monkeypatch.setattr("prod_pipeline.api.load_online_inference_service", lambda artifacts_dir, encoder_model=None: service)

    caplog.set_level("INFO", logger="prod_pipeline")
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200

    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "service_startup" in messages
    assert "service_ready artifacts_dir=/tmp/model-bundle" in messages


def test_infer_events_rejects_concurrent_request_with_service_busy():
    previous_service = getattr(app.state, "online_service", None)
    previous_error = getattr(app.state, "ready_error", None)

    class BlockingService:
        def __init__(self, delegate):
            self.delegate = delegate
            self.entered = threading.Event()
            self.release = threading.Event()

        def infer_events(self, request):
            self.entered.set()
            assert self.release.wait(timeout=5)
            return self.delegate.infer_events(request)

    request_payload = {
        "request_id": "busy-1",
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
                "url": "https://example.com/1",
            }
        ],
    }

    with TestClient(app) as client:
        blocking_service = BlockingService(_build_online_service())
        app.state.online_service = blocking_service
        app.state.ready_error = None

        first_response = {}

        def _send_first():
            first_response["value"] = client.post("/v1/events:infer", json=request_payload)

        worker = threading.Thread(target=_send_first)
        worker.start()
        assert blocking_service.entered.wait(timeout=5)

        busy_response = client.post(
            "/v1/events:infer",
            json={**request_payload, "request_id": "busy-2"},
        )

        blocking_service.release.set()
        worker.join(timeout=5)

        assert busy_response.status_code == 503
        payload = busy_response.json()
        assert payload["status"] == "error"
        assert payload["error"]["code"] == "service_busy"
        assert "busy" in payload["error"]["message"].lower()
        assert first_response["value"].status_code == 200

    app.state.online_service = previous_service
    app.state.ready_error = previous_error
