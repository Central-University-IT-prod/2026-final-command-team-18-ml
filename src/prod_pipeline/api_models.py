from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class ApiError(BaseModel):
    code: str = Field(description="Stable machine-readable error code.")
    message: str = Field(description="Human-readable error description.")


class ApiEnvelope(BaseModel):
    status: str = Field(description="Top-level request status: `ok` or `error`.")
    result: Optional[Dict[str, Any]] = Field(default=None, description="Endpoint-specific success payload.")
    error: Optional[ApiError] = Field(default=None, description="Error payload when `status=error`.")

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "status": "error",
                    "result": None,
                    "error": {
                        "code": "validation_error",
                        "message": "Input payload does not match the request schema.",
                    },
                }
            ]
        }
    )


class BrandPayload(BaseModel):
    brand_id: str = Field(..., min_length=1, description="Stable machine-readable brand identifier.")
    canonical_name: str = Field(..., min_length=1, description="Human-readable brand name shown to operators.")
    aliases: List[str] = Field(..., min_length=1, description="Brand aliases kept in the schema for compatibility and upstream metadata.")
    exclusions: List[str] = Field(default_factory=list, description="Optional compatibility metadata from the upstream caller.")


class MessagePayload(BaseModel):
    message_id: str = Field(..., min_length=1, description="Stable upstream message identifier.")
    title: str = Field(default="", description="Optional upstream title or headline.")
    text: str = Field(default="", description="Optional upstream body text.")
    timestamp: datetime = Field(description="Original message timestamp in ISO 8601 format.")
    source_type: str = Field(default="", description="High-level source family, for example `social` or `media`.")
    message_type: str = Field(default="", description="Upstream content type, for example `post`, `comment`, or `repost`.")
    url: str = Field(default="", description="Original source URL if available.")


class InferEventsRequest(BaseModel):
    request_id: str = Field(..., min_length=1, description="Stable caller request identifier.")
    brand: BrandPayload = Field(description="Inline brand metadata preserved in the request schema for compatibility.")
    messages: List[MessagePayload] = Field(..., min_length=1, description="Incoming raw messages to score and group.")
    return_mentions: bool = Field(default=True, description="Whether the response should include per-message mention results. Defaults to `true`.")
    max_representative_messages: int = Field(default=3, ge=1, le=10, description="Maximum number of representative messages returned for each event.")

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "request_id": "req-001",
                    "brand": {
                        "brand_id": "tbank",
                        "canonical_name": "T-Bank",
                        "aliases": ["т-банк", "тбанк", "тинькофф", "t-bank", "tbank"],
                        "exclusions": ["t-mobile"],
                    },
                    "messages": [
                        {
                            "message_id": "m1",
                            "title": "T-Bank app issue",
                            "text": "Cannot log in to T-Bank app for 20 minutes.",
                            "timestamp": "2026-03-14T10:00:00Z",
                            "source_type": "social",
                            "message_type": "post",
                            "url": "https://example.com/post/1",
                        },
                        {
                            "message_id": "m2",
                            "title": "T-Bank status update",
                            "text": "Users report login problems in the mobile app.",
                            "timestamp": "2026-03-14T10:03:00Z",
                            "source_type": "media",
                            "message_type": "news",
                            "url": "https://example.com/post/2",
                        },
                    ],
                    "return_mentions": True,
                    "max_representative_messages": 3,
                }
            ]
        }
    )


class RepresentativeMessage(BaseModel):
    message_id: str = Field(description="Referenced upstream message identifier.")
    timestamp: datetime = Field(description="Timestamp of the representative message.")
    source_type: str = Field(description="Source type copied from the original message.")
    text: str = Field(description="Normalized display text used in the UI.")


class EventResult(BaseModel):
    event_id: str = Field(description="Deterministic event identifier scoped to the request.")
    start_time: datetime = Field(description="Earliest message timestamp in the event.")
    end_time: datetime = Field(description="Latest message timestamp in the event.")
    size: int = Field(description="Number of mentions assigned to the event.")
    source_count: int = Field(description="Distinct source types represented inside the event.")
    event_polarity: str = Field(description="Aggregated tone label for the event.")
    event_strength: float = Field(description="Strength of the dominant event polarity.")
    risk_score: float = Field(description="Probability-derived event prioritization score.")
    cohesion_score: Optional[float] = Field(default=None, description="Semantic cohesion of the grouped event.")
    low_confidence: Optional[bool] = Field(default=None, description="Whether the event should be treated cautiously by the operator.")
    explanation: Optional[Dict[str, Any]] = Field(default=None, description="Operator-facing explanation payload for grouping and risk.")
    representative_messages: List[RepresentativeMessage] = Field(description="Display messages used to represent the event.")
    mention_ids: List[str] = Field(description="All mention identifiers assigned to the event.")


class MentionResult(BaseModel):
    message_id: str = Field(description="Upstream message identifier.")
    relevance_score: float = Field(description="Compatibility relevance score retained for downstream consumers.")
    relevance_label: str = Field(description="Compatibility relevance label. Currently `relevant` for every included incoming message.")
    risk_score: float = Field(description="Single message-level prioritization score.")
    sentiment_label: str = Field(description="Thresholded tone label after calibration and guardrails.")
    confidence: Optional[float] = Field(default=None, description="Maximum tone-class probability for the message.")
    low_confidence: Optional[bool] = Field(default=None, description="Whether the message-level tone should be reviewed cautiously.")
    explanation: Optional[Dict[str, Any]] = Field(default=None, description="Operator-facing explanation payload for inclusion, tone, and guardrails.")
    event_id: Optional[str] = Field(default=None, description="Assigned grouped event id, or `null` if no event was assigned.")


class ModelInfo(BaseModel):
    schema_version: str = Field(description="Stable response contract version.")
    model_version: str = Field(description="Artifact build timestamp or version identifier.")
    encoder_name: str = Field(description="Scoring encoder actually used by the service.")
    relevance_threshold: float = Field(description="Compatibility relevance threshold exposed for downstream consumers.")
    threshold_version: str = Field(description="Version tag for online thresholding and inclusion semantics.")


class InferEventsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(description="Echoed caller request identifier.")
    brand_id: str = Field(description="Echoed brand identifier.")
    processed_count: int = Field(description="Number of incoming messages received by the endpoint.")
    dropped_count: int = Field(description="Messages dropped before scoring because both title and text were empty.")
    duplicate_count: int = Field(description="Compatibility counter. Currently `0` because online duplicate suppression is disabled.")
    relevant_count: int = Field(description="Incoming non-empty messages included into scoring and grouping.")
    events: List[EventResult] = Field(description="Grouped semantic events returned to the caller.")
    mentions: Optional[List[MentionResult]] = Field(default=None, description="Per-message outputs. Present by default unless `return_mentions=false`.")
    model_info: ModelInfo = Field(description="Artifact and threshold metadata for this response.")


class HealthResult(BaseModel):
    service: str = Field(description="Stable service identifier.")
    version: str = Field(description="Running application version.")


class ReadyResult(BaseModel):
    service: str = Field(description="Stable service identifier.")
    ready: bool = Field(description="Whether the service has a loaded and usable artifact bundle.")
    model_info: ModelInfo = Field(description="Loaded artifact metadata returned by the readiness probe.")


class InfoResult(BaseModel):
    service: str = Field(description="Stable service identifier.")
    version: str = Field(description="Running application version.")
    ready: bool = Field(description="Whether the service is currently ready for inference.")
    public_endpoints: List[str] = Field(description="Public HTTP endpoints exposed by the service.")
    artifact_bundle: Optional[Dict[str, Any]] = Field(default=None, description="Best-effort bundle summary from the configured artifact directory.")


class HealthEnvelope(BaseModel):
    status: str = Field(description="Top-level request status: `ok` or `error`.")
    result: Optional[HealthResult] = None
    error: Optional[ApiError] = None


class ReadyEnvelope(BaseModel):
    status: str = Field(description="Top-level request status: `ok` or `error`.")
    result: Optional[ReadyResult] = None
    error: Optional[ApiError] = None


class InfoEnvelope(BaseModel):
    status: str = Field(description="Top-level request status: `ok` or `error`.")
    result: Optional[InfoResult] = None
    error: Optional[ApiError] = None


class InferEventsEnvelope(BaseModel):
    status: str = Field(description="Top-level request status: `ok` or `error`.")
    result: Optional[InferEventsResponse] = None
    error: Optional[ApiError] = None
