from __future__ import annotations

from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
import os
import threading

from fastapi import Body, FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .api_models import (
    ApiEnvelope,
    HealthEnvelope,
    InferEventsEnvelope,
    InferEventsRequest,
    InfoEnvelope,
    ReadyEnvelope,
)
from .logging_utils import get_logger
from .online import OnlineInferenceService, describe_artifact_bundle, load_online_inference_service


try:
    APP_VERSION = version("prod-pipeline")
except PackageNotFoundError:
    APP_VERSION = "0.1.0"

logger = get_logger("api")


OPENAPI_TAGS = [
    {"name": "health", "description": "Process and readiness probes for deployment and operations."},
    {"name": "info", "description": "Static service metadata and active artifact-bundle summary."},
    {"name": "inference", "description": "Main ML inference endpoint for message scoring and event grouping."},
]

VALIDATION_ERROR_EXAMPLE = {
    "status": "error",
    "result": None,
    "error": {
        "code": "validation_error",
        "message": "1 validation error for Request\nbody -> brand\n  Field required",
    },
}

NOT_READY_ERROR_EXAMPLE = {
    "status": "error",
    "result": None,
    "error": {
        "code": "http_error",
        "message": "Online inference service is not configured.",
    },
}

SERVICE_BUSY_ERROR_EXAMPLE = {
    "status": "error",
    "result": None,
    "error": {
        "code": "service_busy",
        "message": "Inference service is busy; retry later.",
    },
}

INFER_REQUEST_EXAMPLE = {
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

HEALTH_OK_EXAMPLE = {
    "status": "ok",
    "result": {"service": "prod-ml-api", "version": APP_VERSION},
    "error": None,
}

READY_OK_EXAMPLE = {
    "status": "ok",
    "result": {
        "service": "prod-ml-api",
        "ready": True,
        "model_info": {
            "schema_version": "backend-event-inference-v1",
            "model_version": "2026-03-16T17:04:37.720558Z",
            "encoder_name": "intfloat/multilingual-e5-large-instruct",
            "relevance_threshold": 1.0,
            "threshold_version": "prefiltered-input-v1+tone-threshold-v1",
        },
    },
    "error": None,
}

INFO_OK_EXAMPLE = {
    "status": "ok",
    "result": {
        "service": "prod-ml-api",
        "version": APP_VERSION,
        "ready": True,
        "public_endpoints": [
            "GET /health",
            "GET /ready",
            "GET /v1/info",
            "POST /v1/events:infer",
        ],
        "artifact_bundle": {
            "artifacts_dir": "/absolute/path/to/model_bundle",
            "manifest_ready": True,
            "models_ready": True,
            "online_compatible": True,
        },
    },
    "error": None,
}

INFER_OK_EXAMPLE = {
    "status": "ok",
    "result": {
        "request_id": "req-001",
        "brand_id": "tbank",
        "processed_count": 2,
        "dropped_count": 0,
        "duplicate_count": 0,
        "relevant_count": 2,
        "events": [
            {
                "event_id": "req-001-event-1",
                "start_time": "2026-03-14T10:00:00+00:00",
                "end_time": "2026-03-14T10:03:00+00:00",
                "size": 2,
                "source_count": 2,
                "event_polarity": "negative",
                "event_strength": 0.91,
                "risk_score": 0.91,
                "cohesion_score": 0.94,
                "low_confidence": False,
                "explanation": {
                    "grouping_mode": "shared-scoring-encoder",
                    "grouping_encoder": "intfloat/multilingual-e5-large-instruct",
                    "risk_components": {
                        "negative_signal": 0.91,
                        "confidence": 0.91,
                        "negativity_margin": 0.84,
                    },
                },
                "representative_messages": [
                    {
                        "message_id": "m1",
                        "timestamp": "2026-03-14T10:00:00+00:00",
                        "source_type": "social",
                        "text": "T-Bank app issue\n\nCannot log in to T-Bank app for 20 minutes.",
                    }
                ],
                "mention_ids": ["m1", "m2"],
            }
        ],
        "mentions": [
            {
                "message_id": "m1",
                "relevance_score": 1.0,
                "relevance_label": "relevant",
                "risk_score": 0.91,
                "sentiment_label": "negative",
                "confidence": 0.91,
                "low_confidence": False,
                "explanation": {
                    "matched_aliases": [],
                    "adverse_categories": ["outage", "complaints"],
                    "tone_guard_applied": False,
                    "tone_guard_reason": None,
                    "risk_components": {
                        "negative_signal": 0.91,
                        "confidence": 0.91,
                        "negativity_margin": 0.84,
                    },
                },
                "event_id": "req-001-event-1",
            }
        ],
        "model_info": {
            "schema_version": "backend-event-inference-v1",
            "model_version": "2026-03-16T17:04:37.720558Z",
            "encoder_name": "intfloat/multilingual-e5-large-instruct",
            "relevance_threshold": 1.0,
            "threshold_version": "prefiltered-input-v1+tone-threshold-v1",
        },
    },
    "error": None,
}


def _max_concurrent_inferences() -> int:
    raw = os.getenv("PROD_PIPELINE_MAX_CONCURRENT_INFERENCES", "").strip()
    if not raw:
        return 1
    try:
        value = int(raw)
    except ValueError:
        return 1
    return max(1, value)


def _try_acquire_inference_slot() -> bool:
    gate = getattr(app.state, "inference_gate", None)
    if gate is None:
        return True
    acquired = gate.acquire(blocking=False)
    if acquired:
        with app.state.inference_gate_lock:
            app.state.active_inferences += 1
    return acquired


def _release_inference_slot() -> None:
    gate = getattr(app.state, "inference_gate", None)
    if gate is None:
        return
    with app.state.inference_gate_lock:
        app.state.active_inferences = max(0, app.state.active_inferences - 1)
    gate.release()


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=ApiEnvelope(status="error", error={"code": code, "message": message}).model_dump(),
    )


def _get_online_service() -> OnlineInferenceService:
    service = getattr(app.state, "online_service", None)
    if service is None:
        raise HTTPException(
            status_code=503,
            detail=getattr(app.state, "ready_error", "Online inference service is not ready."),
        )
    return service


@asynccontextmanager
async def app_lifespan(_: FastAPI):
    app.state.online_service = None
    app.state.ready_error = "Online inference service is not configured."
    app.state.inference_gate = threading.BoundedSemaphore(_max_concurrent_inferences())
    app.state.inference_gate_lock = threading.Lock()
    app.state.active_inferences = 0
    artifacts_dir = os.getenv("PROD_PIPELINE_ARTIFACTS_DIR", "").strip()
    encoder_model = os.getenv("PROD_PIPELINE_ENCODER_MODEL", "").strip() or None
    logger.info(
        "service_startup version=%s artifacts_dir=%s encoder_override=%s",
        APP_VERSION,
        artifacts_dir or "",
        encoder_model or "",
    )
    if artifacts_dir:
        try:
            app.state.online_service = load_online_inference_service(artifacts_dir, encoder_model=encoder_model)
            app.state.ready_error = None
            model_info = app.state.online_service.model_info
            device = getattr(app.state.online_service.embedder, "device", "unknown")
            logger.info(
                "service_ready artifacts_dir=%s encoder=%s device=%s model_version=%s schema_version=%s",
                artifacts_dir,
                model_info.encoder_name,
                device,
                model_info.model_version,
                model_info.schema_version,
            )
        except Exception as exc:  # pragma: no cover - readiness is tested through state injection
            app.state.online_service = None
            app.state.ready_error = str(exc)
            logger.warning(
                "service_ready_failed artifacts_dir=%s encoder_override=%s local_files_only=%s hf_home=%s sentence_transformers_home=%s error=%s",
                artifacts_dir,
                encoder_model or "",
                os.getenv("PROD_PIPELINE_ENCODER_LOCAL_FILES_ONLY", "").strip() or "0",
                os.getenv("HF_HOME", "").strip(),
                os.getenv("SENTENCE_TRANSFORMERS_HOME", "").strip(),
                str(exc),
            )
    else:
        logger.info("service_startup_no_artifacts version=%s", APP_VERSION)
    yield


app = FastAPI(
    title="PROD ML Inference API",
    summary="Alias-driven message scoring and semantic event grouping for the PROD case.",
    description=(
        "This service receives backend-prefiltered raw messages and inline brand metadata, scores tone for "
        "all non-empty incoming messages, and groups those messages into semantic events. The live path "
        "reuses shared E5 embeddings for scoring and grouping by default and returns a stable "
        "`events + mentions` contract."
    ),
    version=APP_VERSION,
    lifespan=app_lifespan,
    servers=[
        {
            "url": "https://example.com/ml",
        }
    ],
    openapi_tags=OPENAPI_TAGS,
    swagger_ui_parameters={
        "displayRequestDuration": True,
        "docExpansion": "list",
        "defaultModelsExpandDepth": 1,
    },
)


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException) -> JSONResponse:
    logger.warning(
        "http_exception path=%s status=%s detail=%s",
        request.url.path,
        exc.status_code,
        str(exc.detail),
    )
    return _error_response(exc.status_code, "http_error", str(exc.detail))


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError) -> JSONResponse:
    logger.warning(
        "validation_error path=%s error_count=%s",
        request.url.path,
        len(exc.errors()),
    )
    return _error_response(status_code=422, code="validation_error", message=str(exc))


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled_exception path=%s", request.url.path)
    return _error_response(status_code=500, code="internal_error", message=str(exc))


@app.get(
    "/health",
    response_model=HealthEnvelope,
    tags=["health"],
    summary="Liveness probe",
    description="Returns process-level liveness and application version. This endpoint does not require a loaded model bundle.",
    responses={200: {"description": "Service process is alive.", "content": {"application/json": {"example": HEALTH_OK_EXAMPLE}}}},
)
async def health() -> HealthEnvelope:
    return HealthEnvelope(status="ok", result={"service": "prod-ml-api", "version": APP_VERSION})


@app.get(
    "/ready",
    response_model=ReadyEnvelope,
    tags=["health"],
    summary="Readiness probe",
    description="Returns loaded artifact metadata when the service is ready for inference. If the artifact bundle is missing or incompatible, this endpoint returns 503.",
    responses={
        200: {"description": "Artifact bundle and models are loaded.", "content": {"application/json": {"example": READY_OK_EXAMPLE}}},
        503: {
            "description": "The service is not ready because the artifact bundle could not be loaded.",
            "content": {"application/json": {"example": NOT_READY_ERROR_EXAMPLE}},
        },
    },
)
async def ready() -> ReadyEnvelope:
    service = _get_online_service()
    return ReadyEnvelope(
        status="ok",
        result={
            "service": "prod-ml-api",
            "ready": True,
            "model_info": service.model_info.model_dump(),
        },
    )


@app.get(
    "/v1/info",
    response_model=InfoEnvelope,
    tags=["info"],
    summary="Service metadata",
    description="Returns public endpoint inventory, application version, readiness flag, and a best-effort summary of the configured artifact bundle.",
    responses={200: {"description": "Service metadata and current artifact-bundle summary.", "content": {"application/json": {"example": INFO_OK_EXAMPLE}}}},
)
async def info() -> InfoEnvelope:
    artifacts_dir = os.getenv("PROD_PIPELINE_ARTIFACTS_DIR", "").strip()
    bundle = describe_artifact_bundle(artifacts_dir) if artifacts_dir else None
    return InfoEnvelope(
        status="ok",
        result={
            "service": "prod-ml-api",
            "version": APP_VERSION,
            "ready": getattr(app.state, "online_service", None) is not None,
            "public_endpoints": [
                "GET /health",
                "GET /ready",
                "GET /v1/info",
                "POST /v1/events:infer",
            ],
            "artifact_bundle": bundle,
        },
    )


@app.post(
    "/v1/events:infer",
    response_model=InferEventsEnvelope,
    tags=["inference"],
    summary="Score messages and group events",
    description=(
        "Scores tone for all non-empty incoming messages, then groups those messages into semantic events. "
        "`return_mentions=true` by default, duplicate suppression is disabled in the online path, "
        "and event grouping reuses the scoring E5 embeddings unless event-encoder env overrides are configured."
    ),
    responses={
        200: {"description": "Inference completed successfully.", "content": {"application/json": {"example": INFER_OK_EXAMPLE}}},
        422: {
            "description": "The request payload does not satisfy the schema.",
            "content": {"application/json": {"example": VALIDATION_ERROR_EXAMPLE}},
        },
        503: {
            "description": "The service is busy or not ready to accept inference requests.",
            "content": {
                "application/json": {
                    "examples": {
                        "busy": {
                            "summary": "Single-flight gate is occupied",
                            "value": SERVICE_BUSY_ERROR_EXAMPLE,
                        },
                        "not_ready": {
                            "summary": "Artifact bundle not loaded",
                            "value": NOT_READY_ERROR_EXAMPLE,
                        },
                    }
                }
            },
        },
    },
)
async def infer_events(
    request: InferEventsRequest = Body(
        ...,
        openapi_examples={
            "default": {
                "summary": "Two-message outage example",
                "description": "Reviewer-ready example that shows the stable contract, default `return_mentions=true`, and inline aliases.",
                "value": INFER_REQUEST_EXAMPLE,
            }
        },
    )
) -> InferEventsEnvelope:
    service = _get_online_service()
    if not _try_acquire_inference_slot():
        active_inferences = getattr(app.state, "active_inferences", 0)
        logger.warning(
            "infer_rejected_busy request_id=%s brand_id=%s active_inferences=%d max_concurrent=%d",
            request.request_id,
            request.brand.brand_id,
            active_inferences,
            _max_concurrent_inferences(),
        )
        return _error_response(503, "service_busy", "Inference service is busy; retry later.")
    try:
        result = await run_in_threadpool(service.infer_events, request)
        return InferEventsEnvelope(status="ok", result=result.model_dump(mode="json"))
    finally:
        _release_inference_slot()
