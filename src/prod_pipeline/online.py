from __future__ import annotations

import gc
from collections import defaultdict
from dataclasses import dataclass, field
import os
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import numpy as np

from .api_models import (
    EventResult,
    InferEventsRequest,
    InferEventsResponse,
    MentionResult,
    ModelInfo,
    RepresentativeMessage,
)
from .config import BrandConfig
from .constants import (
    ONLINE_SERVICE_SCHEMA_VERSION,
    PRODUCTION_ENCODER_BACKEND,
)
from .embeddings import BaseEmbedder, build_embedder, cleanup_device_memory, device_memory_stats, is_oom_error
from .events import RuntimeState, assign_events
from .heuristics import detect_heuristic_tags, extract_adverse_signal_features
from .io import read_json
from .logging_utils import get_logger
from .modeling import TrainedModels, score_tone_mentions
from .runtime import near_deduplicate
from .schemas import CanonicalMention
from .utils import build_final_text, clean_text, cosine_similarity, normalize_for_matching, normalize_url, sha256_text

logger = get_logger("online")


def _resolve_batch_size(env_name: str, default: int) -> int:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(1, value)


def _resolve_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _resolve_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _mention_confidence(mention: CanonicalMention) -> float:
    return _probability_confidence(
        float(mention.p_negative or 0.0),
        float(mention.p_neutral or 0.0),
        float(mention.p_positive or 0.0),
    )


def _probability_confidence(negative: float, neutral: float, positive: float) -> float:
    return float(max(negative, neutral, positive))


def _risk_components(negative: float, neutral: float, positive: float) -> Dict[str, float]:
    confidence = _probability_confidence(negative, neutral, positive)
    negativity_margin = max(0.0, negative - max(positive, neutral))
    return {
        "negative_signal": float(negative),
        "confidence": float(confidence),
        "negativity_margin": float(negativity_margin),
    }


def _risk_score_from_probabilities(negative: float, neutral: float, positive: float) -> float:
    components = _risk_components(negative, neutral, positive)
    score = (
        0.75 * components["negative_signal"]
        + 0.15 * components["confidence"]
        + 0.10 * components["negativity_margin"]
    )
    return float(min(1.0, max(0.0, score)))


def _mention_risk_score(mention: CanonicalMention) -> float:
    return _risk_score_from_probabilities(
        float(mention.p_negative or 0.0),
        float(mention.p_neutral or 0.0),
        float(mention.p_positive or 0.0),
    )


def _low_confidence_threshold() -> float:
    return _resolve_float("PROD_PIPELINE_CONFIDENCE_THRESHOLD", 0.60)


def _memory_warning_delta_mb() -> float:
    return _resolve_float("PROD_PIPELINE_MEMORY_WARNING_DELTA_MB", 128.0)


def _event_confidence(mentions: List[CanonicalMention], cohesion_score: float) -> float:
    if not mentions:
        return 0.0
    mean_confidence = float(np.mean([_mention_confidence(mention) for mention in mentions]))
    return float(min(1.0, max(0.0, 0.6 * mean_confidence + 0.4 * cohesion_score)))


def _normalized_embedding_dimension(embedder: BaseEmbedder) -> int:
    probe = embedder.encode(["readiness probe"], batch_size=1)
    if probe.ndim != 2 or probe.shape[0] != 1:
        raise ValueError("Embedder readiness probe returned an unexpected shape.")
    return int(probe.shape[1])


def _build_brand_config(request: InferEventsRequest) -> BrandConfig:
    return BrandConfig(
        brand_id=request.brand.brand_id,
        canonical_name=request.brand.canonical_name,
        aliases=list(request.brand.aliases),
        exclusions=list(request.brand.exclusions),
    )


def canonicalize_payload_messages(request: InferEventsRequest) -> Tuple[List[CanonicalMention], Dict[str, int]]:
    mentions: List[CanonicalMention] = []
    stats: Dict[str, int] = defaultdict(int)
    for row_index, item in enumerate(request.messages, start=1):
        stats["processed_rows"] += 1
        title = clean_text(item.title)
        text = clean_text(item.text)
        final_text = build_final_text(title, text)
        if not final_text:
            stats["dropped_empty_rows"] += 1
            continue
        normalized_title = normalize_for_matching(title)
        normalized_text = normalize_for_matching(final_text)
        alias_hits: List[str] = []
        exclusion_hits: List[str] = []
        stats["alias_hit_rows"] += 1
        adverse = extract_adverse_signal_features(normalized_title, normalized_text)
        mentions.append(
            CanonicalMention(
                mention_id=item.message_id,
                brand_id=request.brand.brand_id,
                published_at=item.timestamp,
                raw_row_id=row_index,
                title=title,
                text=text,
                final_text=final_text,
                normalized_text=normalized_text,
                normalized_title=normalized_title,
                source_type=clean_text(item.source_type),
                message_type=clean_text(item.message_type),
                source_url=clean_text(item.url),
                normalized_url=normalize_url(item.url),
                message_hash=sha256_text(normalized_text),
                alias_hits=alias_hits,
                exclusion_hits=exclusion_hits,
                heuristic_tags=detect_heuristic_tags(normalized_text),
                adverse_categories=list(adverse["adverse_categories"]),
                headline_adverse_categories=list(adverse["headline_adverse_categories"]),
                adverse_category_counts=dict(adverse["adverse_category_counts"]),
                headline_adverse_category_counts=dict(adverse["headline_adverse_category_counts"]),
                # Legacy feature field preserved for artifact compatibility.
                brand_similarity=1.0,
            )
        )
        stats["included_rows"] += 1
    mentions.sort(key=lambda item: (item.published_at, item.mention_id))
    return mentions, stats


def _event_centroid(vectors: List[np.ndarray]) -> np.ndarray:
    return np.mean(np.vstack(vectors), axis=0)


def _normalize_volume(size: int, included_total: int) -> float:
    return float(min(1.0, np.log1p(size) / np.log1p(max(included_total, 2))))


def _normalize_source_diversity(mentions: List[CanonicalMention]) -> float:
    if not mentions:
        return 0.0
    distinct = len({mention.source_type or "unknown" for mention in mentions})
    return float(min(1.0, distinct / max(1.0, min(len(mentions), 5))))


def _normalize_burst(mentions: List[CanonicalMention]) -> float:
    if len(mentions) <= 1:
        return 0.0
    start = mentions[0].published_at
    end = mentions[-1].published_at
    span_hours = max((end - start).total_seconds() / 3600.0, 1.0 / 12.0)
    density = len(mentions) / span_hours
    return float(min(1.0, density / 6.0))


def _normalize_cohesion(vectors: List[np.ndarray]) -> float:
    if len(vectors) <= 1:
        return 1.0
    centroid = _event_centroid(vectors)
    return float(min(1.0, max(0.0, np.mean([cosine_similarity(vector, centroid) for vector in vectors]))))


def _event_vector_stats(vectors: List[np.ndarray]) -> Tuple[np.ndarray, float]:
    if len(vectors) <= 1:
        centroid = vectors[0] if vectors else np.zeros((1,), dtype=np.float32)
        return centroid, 1.0
    centroid = _event_centroid(vectors)
    cohesion = float(min(1.0, max(0.0, np.mean([cosine_similarity(vector, centroid) for vector in vectors]))))
    return centroid, cohesion


def _event_probabilities(mentions: List[CanonicalMention]) -> Dict[str, float]:
    probabilities = {
        "negative": float(np.mean([mention.p_negative or 0.0 for mention in mentions])),
        "neutral": float(np.mean([mention.p_neutral or 0.0 for mention in mentions])),
        "positive": float(np.mean([mention.p_positive or 0.0 for mention in mentions])),
    }
    total = sum(probabilities.values())
    if total <= 0:
        return {"negative": 0.0, "neutral": 1.0, "positive": 0.0}
    return {key: value / total for key, value in probabilities.items()}


def _representative_messages(
    mentions: List[CanonicalMention],
    vectors: List[np.ndarray],
    max_messages: int,
    centroid: np.ndarray,
) -> List[RepresentativeMessage]:
    ranked = sorted(
        zip(mentions, vectors),
        key=lambda item: (
            cosine_similarity(item[1], centroid),
            max(item[0].p_negative or 0.0, item[0].p_positive or 0.0),
            item[0].mention_id,
        ),
        reverse=True,
    )
    return [
        RepresentativeMessage(
            message_id=mention.mention_id,
            timestamp=mention.published_at,
            source_type=mention.source_type,
            text=mention.final_text[:400],
        )
        for mention, _ in ranked[:max_messages]
    ]


def _build_event_result(
    request_id: str,
    event_index: int,
    mentions: List[CanonicalMention],
    vectors: List[np.ndarray],
    max_representative_messages: int,
    grouping_mode: str,
    grouping_encoder: str,
    degraded_reason: Optional[str],
) -> EventResult:
    mentions = sorted(mentions, key=lambda item: (item.published_at, item.mention_id))
    probabilities = _event_probabilities(mentions)
    centroid, cohesion_score = _event_vector_stats(vectors)
    event_polarity = max(probabilities.items(), key=lambda item: item[1])[0]
    event_strength = float(max(probabilities["negative"], probabilities["positive"]))
    mention_confidences = [_mention_confidence(mention) for mention in mentions]
    mean_confidence = float(np.mean(mention_confidences)) if mention_confidences else 0.0
    event_confidence = float(min(1.0, max(0.0, 0.6 * mean_confidence + 0.4 * cohesion_score)))
    tone_guard_count = sum(1 for mention in mentions if mention.tone_guard_applied)
    risk_components = _risk_components(
        probabilities["negative"],
        probabilities["neutral"],
        probabilities["positive"],
    )
    risk_score = _risk_score_from_probabilities(
        probabilities["negative"],
        probabilities["neutral"],
        probabilities["positive"],
    )
    return EventResult(
        event_id=f"{request_id}-event-{event_index}",
        start_time=mentions[0].published_at,
        end_time=mentions[-1].published_at,
        size=len(mentions),
        source_count=len({mention.source_type or "unknown" for mention in mentions}),
        event_polarity=event_polarity,
        event_strength=event_strength,
        risk_score=risk_score,
        cohesion_score=cohesion_score,
        low_confidence=event_confidence < _low_confidence_threshold(),
        explanation={
            "matched_aliases": sorted({alias for mention in mentions for alias in mention.alias_hits}),
            "top_probabilities": {key: round(value, 6) for key, value in probabilities.items()},
            "risk_components": {key: round(value, 6) for key, value in risk_components.items()},
            "mean_confidence": round(mean_confidence, 6),
            "grouping_mode": grouping_mode,
            "grouping_encoder": grouping_encoder,
            "fallback_reason": degraded_reason,
            "cohesion_score": round(cohesion_score, 6),
            "size": len(mentions),
            "tone_guard_count": tone_guard_count,
        },
        representative_messages=_representative_messages(mentions, vectors, max_representative_messages, centroid),
        mention_ids=[mention.mention_id for mention in mentions],
    )


def _exact_deduplicate_for_inference(mentions: List[CanonicalMention]) -> Tuple[List[CanonicalMention], int]:
    return mentions, 0


def _can_reuse_scoring_embeddings(score_embedder: BaseEmbedder, event_embedder: BaseEmbedder) -> bool:
    return (
        score_embedder is event_embedder
        or (
            score_embedder.backend == event_embedder.backend
            and score_embedder.model_name == event_embedder.model_name
        )
    )


@dataclass
class OnlineInferenceService:
    models: TrainedModels
    embedder: BaseEmbedder
    manifest: Dict[str, object]
    event_embedder: BaseEmbedder | None = None
    startup_grouping_mode: Optional[str] = None
    startup_degraded_reason: Optional[str] = None
    _cpu_embedder_cache: Dict[tuple[str, str], BaseEmbedder] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.event_embedder is None:
            self.event_embedder = self.embedder

    @property
    def model_info(self) -> ModelInfo:
        tone_thresholds = self.models.metadata.get("sentiment_thresholds", {})
        threshold_version = str(tone_thresholds.get("selection_version", "tone-threshold-missing"))
        return ModelInfo(
            schema_version=str(self.manifest.get("service_schema_version", ONLINE_SERVICE_SCHEMA_VERSION)),
            model_version=str(self.manifest.get("training_completed_at", "unknown")),
            encoder_name=str(self.manifest.get("encoder_name", self.embedder.model_name)),
            relevance_threshold=1.0,
            threshold_version=f"prefiltered-input-v1+{threshold_version}",
        )

    def _empty_cache_after_request(self) -> bool:
        return _resolve_flag("PROD_PIPELINE_EMPTY_CACHE_AFTER_REQUEST", False)

    def _cleanup_request_devices(self, *embedders: BaseEmbedder, force: bool = False) -> None:
        if not force and not self._empty_cache_after_request():
            return
        for embedder in embedders:
            if embedder is None:
                continue
            cleanup_device_memory(embedder.device)
        gc.collect()

    def _log_memory(self, request_id: str, brand_id: str, stage: str, embedder: BaseEmbedder, boundary: str) -> Dict[str, float]:
        stats = device_memory_stats(embedder.device)
        if stats:
            logger.info(
                "infer_memory request_id=%s brand_id=%s stage=%s boundary=%s device=%s allocated_mb=%.3f reserved_mb=%.3f peak_allocated_mb=%.3f",
                request_id,
                brand_id,
                stage,
                boundary,
                embedder.device,
                stats.get("allocated_mb", 0.0),
                stats.get("reserved_mb", 0.0),
                stats.get("peak_allocated_mb", 0.0),
            )
        return stats

    def _warn_if_memory_grows(
        self,
        request_id: str,
        brand_id: str,
        stage: str,
        before: Dict[str, float],
        after: Dict[str, float],
    ) -> None:
        if not before or not after:
            return
        before_allocated = before.get("allocated_mb", 0.0)
        after_allocated = after.get("allocated_mb", 0.0)
        delta = after_allocated - before_allocated
        if delta > _memory_warning_delta_mb():
            logger.warning(
                "infer_memory_growth_warning request_id=%s brand_id=%s stage=%s allocated_delta_mb=%.3f before_allocated_mb=%.3f after_allocated_mb=%.3f",
                request_id,
                brand_id,
                stage,
                delta,
                before_allocated,
                after_allocated,
            )

    def _cpu_fallback_embedder(self, embedder: BaseEmbedder) -> BaseEmbedder:
        key = (embedder.backend, embedder.model_name)
        cached = self._cpu_embedder_cache.get(key)
        if cached is None:
            cached = build_embedder(embedder.backend, embedder.model_name, device_override="cpu")
            self._cpu_embedder_cache[key] = cached
        return cached

    def _encode_with_resilience(
        self,
        *,
        request_id: str,
        brand_id: str,
        stage_name: str,
        embedder: BaseEmbedder,
        texts: List[str],
        batch_size: int,
        allow_cpu_fallback: bool = False,
    ) -> tuple[np.ndarray, BaseEmbedder, int, Optional[str]]:
        before = self._log_memory(request_id, brand_id, stage_name, embedder, "before")
        try:
            matrix = embedder.encode(texts, batch_size=batch_size)
            after = self._log_memory(request_id, brand_id, stage_name, embedder, "after")
            self._warn_if_memory_grows(request_id, brand_id, stage_name, before, after)
            return matrix, embedder, batch_size, None
        except Exception as exc:
            if not is_oom_error(exc):
                raise
            logger.warning(
                "infer_stage_oom request_id=%s brand_id=%s stage=%s encoder=%s device=%s batch_size=%d error=%s",
                request_id,
                brand_id,
                stage_name,
                embedder.model_name,
                embedder.device,
                batch_size,
                str(exc),
            )
            self._cleanup_request_devices(embedder, force=True)
            retry_batch_size = max(1, batch_size // 2)
            if retry_batch_size < batch_size:
                try:
                    matrix = embedder.encode(texts, batch_size=retry_batch_size)
                    after = self._log_memory(request_id, brand_id, stage_name, embedder, "after_retry")
                    self._warn_if_memory_grows(request_id, brand_id, stage_name, before, after)
                    return matrix, embedder, retry_batch_size, "reduced_batch_after_oom"
                except Exception as retry_exc:
                    if not is_oom_error(retry_exc):
                        raise
                    logger.warning(
                        "infer_stage_retry_oom request_id=%s brand_id=%s stage=%s encoder=%s device=%s batch_size=%d error=%s",
                        request_id,
                        brand_id,
                        stage_name,
                        embedder.model_name,
                        embedder.device,
                        retry_batch_size,
                        str(retry_exc),
                    )
                    self._cleanup_request_devices(embedder, force=True)
            if allow_cpu_fallback and embedder.device != "cpu":
                cpu_embedder = self._cpu_fallback_embedder(embedder)
                logger.warning(
                    "infer_stage_cpu_fallback request_id=%s brand_id=%s stage=%s encoder=%s from_device=%s",
                    request_id,
                    brand_id,
                    stage_name,
                    embedder.model_name,
                    embedder.device,
                )
                cpu_before = self._log_memory(request_id, brand_id, stage_name, cpu_embedder, "before_cpu_fallback")
                matrix = cpu_embedder.encode(texts, batch_size=max(1, retry_batch_size))
                cpu_after = self._log_memory(request_id, brand_id, stage_name, cpu_embedder, "after_cpu_fallback")
                self._warn_if_memory_grows(request_id, brand_id, stage_name, cpu_before, cpu_after)
                self._cleanup_request_devices(cpu_embedder, force=True)
                return matrix, cpu_embedder, max(1, retry_batch_size), "cpu_fallback_after_oom"
            raise

    def infer_events(self, request: InferEventsRequest) -> InferEventsResponse:
        overall_started = perf_counter()
        stage_started = overall_started
        mentions, stats = canonicalize_payload_messages(request)
        mentions, exact_removed = _exact_deduplicate_for_inference(mentions)
        canonicalize_ms = (perf_counter() - stage_started) * 1000.0
        logger.info(
            "infer_stage request_id=%s brand_id=%s stage=canonicalize processed=%d alias_hits=%d excluded=%d dropped_empty=%d exact_duplicates=%d duration_ms=%.2f",
            request.request_id,
            request.brand.brand_id,
            stats["processed_rows"],
            stats["alias_hit_rows"],
            stats["excluded_rows"],
            stats["dropped_empty_rows"],
            exact_removed,
            canonicalize_ms,
        )
        if not mentions:
            logger.warning(
                "infer_no_included_mentions request_id=%s brand_id=%s processed=%d alias_hits=%d excluded=%d dropped_empty=%d",
                request.request_id,
                request.brand.brand_id,
                stats["processed_rows"],
                stats["alias_hit_rows"],
                stats["excluded_rows"],
                stats["dropped_empty_rows"],
            )
            return InferEventsResponse(
                request_id=request.request_id,
                brand_id=request.brand.brand_id,
                processed_count=stats["processed_rows"],
                dropped_count=stats["dropped_empty_rows"],
                duplicate_count=exact_removed,
                relevant_count=0,
                events=[],
                mentions=[] if request.return_mentions else None,
                model_info=self.model_info,
            )

        config = _build_brand_config(request)
        score_batch_size = _resolve_batch_size("PROD_PIPELINE_SCORE_EMBED_BATCH_SIZE", 128)
        event_batch_size = _resolve_batch_size("PROD_PIPELINE_EVENT_EMBED_BATCH_SIZE", 64)
        stage_started = perf_counter()
        texts = [mention.final_text for mention in mentions]
        score_embeddings, active_score_embedder, actual_score_batch_size, score_fallback_reason = self._encode_with_resilience(
            request_id=request.request_id,
            brand_id=request.brand.brand_id,
            stage_name="score_embed",
            embedder=self.embedder,
            texts=texts,
            batch_size=score_batch_size,
            allow_cpu_fallback=True,
        )
        score_embedding_ms = (perf_counter() - stage_started) * 1000.0
        logger.info(
            "infer_stage request_id=%s brand_id=%s stage=score_embed mention_count=%d duration_ms=%.2f encoder=%s device=%s batch_size=%d",
            request.request_id,
            request.brand.brand_id,
            len(mentions),
            score_embedding_ms,
            active_score_embedder.model_name,
            active_score_embedder.device,
            actual_score_batch_size,
        )
        stage_started = perf_counter()
        grouping_mode = self.startup_grouping_mode or "dedicated-event-encoder"
        grouping_encoder = self.event_embedder.model_name
        degraded_reason = score_fallback_reason or self.startup_degraded_reason
        active_event_embedder = self.event_embedder
        if _can_reuse_scoring_embeddings(active_score_embedder, self.event_embedder):
            event_embeddings = score_embeddings
            event_embedding_ms = 0.0
            grouping_mode = self.startup_grouping_mode or "shared-scoring-encoder"
            grouping_encoder = active_score_embedder.model_name
            active_event_embedder = active_score_embedder
        else:
            try:
                event_embeddings, active_event_embedder, actual_event_batch_size, event_fallback_reason = self._encode_with_resilience(
                    request_id=request.request_id,
                    brand_id=request.brand.brand_id,
                    stage_name="event_embed",
                    embedder=self.event_embedder,
                    texts=texts,
                    batch_size=event_batch_size,
                )
                event_embedding_ms = (perf_counter() - stage_started) * 1000.0
                grouping_encoder = active_event_embedder.model_name
                if event_fallback_reason:
                    grouping_mode = "dedicated-event-encoder-retried"
                    degraded_reason = event_fallback_reason
                logger.info(
                    "infer_stage request_id=%s brand_id=%s stage=event_embed mention_count=%d duration_ms=%.2f encoder=%s device=%s batch_size=%d",
                    request.request_id,
                    request.brand.brand_id,
                    len(mentions),
                    event_embedding_ms,
                    active_event_embedder.model_name,
                    active_event_embedder.device,
                    actual_event_batch_size,
                )
            except Exception as exc:
                logger.warning(
                    "infer_event_embed_fallback request_id=%s brand_id=%s encoder=%s device=%s error=%s",
                    request.request_id,
                    request.brand.brand_id,
                    self.event_embedder.model_name,
                    self.event_embedder.device,
                    str(exc),
                )
                self._cleanup_request_devices(self.event_embedder, force=True)
                event_embeddings = score_embeddings
                event_embedding_ms = (perf_counter() - stage_started) * 1000.0
                grouping_mode = "scoring-encoder-fallback"
                grouping_encoder = active_score_embedder.model_name
                active_event_embedder = active_score_embedder
                degraded_reason = str(exc)
        stage_started = perf_counter()
        near_removed = near_deduplicate(mentions, event_embeddings)
        tone_started = perf_counter()
        score_tone_mentions(self.models, mentions, score_embeddings)
        tone_ms = (perf_counter() - tone_started) * 1000.0

        group_started = perf_counter()
        state = RuntimeState(dim=event_embeddings.shape[1])
        assign_events(mentions, event_embeddings, config, state)
        grouping_ms = (perf_counter() - group_started) * 1000.0
        deduplicate_ms = (tone_started - stage_started) * 1000.0

        build_started = perf_counter()
        grouped: Dict[str, Dict[str, List[object]]] = defaultdict(lambda: {"mentions": [], "vectors": []})
        included_mentions: List[CanonicalMention] = []
        for mention, vector in zip(mentions, event_embeddings):
            if mention.is_duplicate:
                continue
            included_mentions.append(mention)
            if mention.event_id:
                grouped[mention.event_id]["mentions"].append(mention)
                grouped[mention.event_id]["vectors"].append(vector)
        ordered_groups = sorted(
            grouped.values(),
            key=lambda items: (
                min(item.published_at for item in items["mentions"]),
                min(item.mention_id for item in items["mentions"]),
            ),
        )

        events = []
        mention_event_ids: Dict[str, str] = {}
        low_confidence_mentions = 0
        for event_index, group in enumerate(ordered_groups, start=1):
            event = _build_event_result(
                request_id=request.request_id,
                event_index=event_index,
                mentions=group["mentions"],
                vectors=group["vectors"],
                max_representative_messages=request.max_representative_messages,
                grouping_mode=grouping_mode,
                grouping_encoder=grouping_encoder,
                degraded_reason=degraded_reason,
            )
            events.append(event)
            for mention in group["mentions"]:
                mention_event_ids[mention.mention_id] = event.event_id

        mention_results = None
        if request.return_mentions:
            mention_results = []
            confidence_threshold = _low_confidence_threshold()
            for mention in included_mentions:
                confidence = _mention_confidence(mention)
                risk_components = _risk_components(
                    float(mention.p_negative or 0.0),
                    float(mention.p_neutral or 0.0),
                    float(mention.p_positive or 0.0),
                )
                mention_results.append(
                    MentionResult(
                        message_id=mention.mention_id,
                        relevance_score=float(mention.relevance_score or 1.0),
                        relevance_label="relevant",
                        risk_score=_mention_risk_score(mention),
                        sentiment_label=mention.sentiment_label or "neutral",
                        confidence=confidence,
                        low_confidence=confidence < confidence_threshold,
                        explanation={
                            "matched_aliases": list(mention.alias_hits),
                            "adverse_categories": list(mention.adverse_categories),
                            "headline_adverse_categories": list(mention.headline_adverse_categories),
                            "risk_components": {key: round(value, 6) for key, value in risk_components.items()},
                            "tone_guard_applied": mention.tone_guard_applied,
                            "tone_guard_reason": mention.tone_guard_reason,
                        },
                        event_id=mention_event_ids.get(mention.mention_id),
                    )
                )
            low_confidence_mentions = sum(1 for mention in mention_results if mention.low_confidence)
        response_build_ms = (perf_counter() - build_started) * 1000.0
        total_ms = (perf_counter() - overall_started) * 1000.0
        total_embedding_ms = score_embedding_ms + event_embedding_ms

        if len(included_mentions) >= 5 and len(events) == 1:
            logger.warning(
                "infer_single_event_warning request_id=%s brand_id=%s included=%d event_count=%d exact_duplicates=%d near_duplicates=%d",
                request.request_id,
                request.brand.brand_id,
                len(included_mentions),
                len(events),
                exact_removed,
                near_removed,
            )
        if degraded_reason:
            logger.warning(
                "infer_degraded_mode request_id=%s brand_id=%s grouping_mode=%s reason=%s",
                request.request_id,
                request.brand.brand_id,
                grouping_mode,
                degraded_reason,
            )
        logger.info(
            "infer_complete request_id=%s brand_id=%s processed=%d alias_hits=%d excluded=%d dropped_empty=%d exact_duplicates=%d near_duplicates=%d included=%d event_count=%d low_confidence_mentions=%d grouping_mode=%s canonicalize_ms=%.2f score_embed_ms=%.2f event_embed_ms=%.2f total_embed_ms=%.2f deduplicate_ms=%.2f tone_ms=%.2f grouping_ms=%.2f response_ms=%.2f total_ms=%.2f",
            request.request_id,
            request.brand.brand_id,
            stats["processed_rows"],
            stats["alias_hit_rows"],
            stats["excluded_rows"],
            stats["dropped_empty_rows"],
            exact_removed,
            near_removed,
            len(included_mentions),
            len(events),
            low_confidence_mentions,
            grouping_mode,
            canonicalize_ms,
            score_embedding_ms,
            event_embedding_ms,
            total_embedding_ms,
            deduplicate_ms,
            tone_ms,
            grouping_ms,
            response_build_ms,
            total_ms,
        )
        self._cleanup_request_devices(active_score_embedder, active_event_embedder)

        return InferEventsResponse(
            request_id=request.request_id,
            brand_id=request.brand.brand_id,
            processed_count=stats["processed_rows"],
            dropped_count=stats["dropped_empty_rows"],
            duplicate_count=exact_removed + near_removed,
            relevant_count=len(included_mentions),
            events=events,
            mentions=mention_results,
            model_info=self.model_info,
        )


def describe_artifact_bundle(artifacts_dir: str | Path) -> Dict[str, object]:
    artifacts_root = Path(artifacts_dir)
    manifest_path = artifacts_root / "training_manifest.json"
    models_path = artifacts_root / "models.joblib"
    summary: Dict[str, object] = {
        "artifacts_dir": str(artifacts_root),
        "models_ready": models_path.exists(),
        "manifest_ready": manifest_path.exists(),
        "online_compatible": False,
    }
    if not manifest_path.exists():
        return summary

    manifest = read_json(manifest_path)
    encoder_name = str(manifest.get("encoder_name", ""))
    expected_dimension = manifest.get("expected_embedding_dimension")
    summary["manifest"] = {
        "service_schema_version": manifest.get("service_schema_version"),
        "training_completed_at": manifest.get("training_completed_at"),
        "encoder_name": encoder_name,
        "expected_embedding_dimension": expected_dimension,
        "metadata": manifest.get("metadata", {}),
    }
    summary["online_compatible"] = (
        manifest.get("service_schema_version") == ONLINE_SERVICE_SCHEMA_VERSION
        and bool(encoder_name)
        and not encoder_name.startswith("hash-")
        and isinstance(expected_dimension, int)
        and expected_dimension > 0
        and models_path.exists()
    )
    return summary


def load_online_inference_service(artifacts_dir: str | Path, encoder_model: Optional[str] = None) -> OnlineInferenceService:
    artifacts_root = Path(artifacts_dir)
    manifest_path = artifacts_root / "training_manifest.json"
    models_path = artifacts_root / "models.joblib"
    if not manifest_path.exists():
        raise ValueError(f"training_manifest.json not found in {artifacts_root}")
    if not models_path.exists():
        raise ValueError(f"models.joblib not found in {artifacts_root}")
    manifest = read_json(manifest_path)
    if manifest.get("service_schema_version") != ONLINE_SERVICE_SCHEMA_VERSION:
        raise ValueError("Training manifest schema version is missing or incompatible for online inference.")
    encoder_name = str(manifest.get("encoder_name", ""))
    if not encoder_name:
        raise ValueError("Training manifest does not declare encoder_name.")
    if encoder_name.startswith("hash-"):
        raise ValueError("Hash embedder artifacts are not allowed for the online inference service.")
    expected_dimension = manifest.get("expected_embedding_dimension")
    if not isinstance(expected_dimension, int) or expected_dimension <= 0:
        raise ValueError("Training manifest does not declare a valid expected_embedding_dimension.")
    scoring_embedder = build_embedder(PRODUCTION_ENCODER_BACKEND, encoder_model or encoder_name)
    if _normalized_embedding_dimension(scoring_embedder) != expected_dimension:
        raise ValueError("Embedder dimension does not match the trained model manifest.")
    event_backend = os.getenv("PROD_PIPELINE_EVENT_ENCODER_BACKEND", "").strip() or PRODUCTION_ENCODER_BACKEND
    event_model = os.getenv("PROD_PIPELINE_EVENT_ENCODER_MODEL", "").strip() or (encoder_model or encoder_name)
    startup_grouping_mode = None
    startup_degraded_reason = None
    if event_backend == PRODUCTION_ENCODER_BACKEND and event_model == (encoder_model or encoder_name):
        event_embedder = scoring_embedder
    else:
        try:
            event_embedder = build_embedder(event_backend, event_model)
        except Exception as exc:
            logger.warning(
                "event_encoder_startup_fallback artifacts_dir=%s requested_backend=%s requested_model=%s reason=%s",
                str(artifacts_root),
                event_backend,
                event_model,
                str(exc),
            )
            event_embedder = scoring_embedder
            startup_grouping_mode = "startup-scoring-encoder-fallback"
            startup_degraded_reason = str(exc)
    models = TrainedModels.load(models_path)
    if str(models.metadata.get("encoder_name", encoder_name)) != encoder_name:
        raise ValueError("Loaded models metadata does not match the encoder declared in the manifest.")
    service = OnlineInferenceService(
        models=models,
        embedder=scoring_embedder,
        event_embedder=event_embedder,
        manifest=manifest,
        startup_grouping_mode=startup_grouping_mode,
        startup_degraded_reason=startup_degraded_reason,
    )
    logger.info(
        "artifact_bundle_loaded artifacts_dir=%s scoring_encoder=%s scoring_device=%s event_encoder=%s event_device=%s expected_dimension=%s schema_version=%s",
        str(artifacts_root),
        encoder_name,
        getattr(scoring_embedder, "device", "unknown"),
        event_embedder.model_name,
        event_embedder.device,
        expected_dimension,
        manifest.get("service_schema_version"),
    )
    return service
