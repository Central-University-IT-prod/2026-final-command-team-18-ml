# Backend Contract

## Purpose

`POST /v1/events:infer` receives backend-prefiltered raw messages and inline brand metadata, then returns:

- included messages with one calculated message-level risk score
- grouped semantic events
- model metadata used for the response

The live service assumes the backend already sends messages for the target brand stream:

- the input schema still includes aliases and exclusions for compatibility
- the service no longer performs keyword filtering before scoring
- semantic brand-relatedness is not used as a production filter

## Public Endpoints

- `GET /health`
- `GET /ready`
- `GET /v1/info`
- `POST /v1/events:infer`

## Request

```json
{
  "request_id": "req-001",
  "brand": {
    "brand_id": "tbank",
    "canonical_name": "T-Bank",
    "aliases": ["т-банк", "тбанк", "тинькофф", "t-bank", "tbank"],
    "exclusions": ["t-mobile"]
  },
  "messages": [
    {
      "message_id": "m1",
      "title": "T-Bank app issue",
      "text": "Cannot log in to T-Bank app for 20 minutes.",
      "timestamp": "2026-03-14T10:00:00Z",
      "source_type": "social",
      "message_type": "post",
      "url": "https://example.com/post/1"
    }
  ],
  "return_mentions": true,
  "max_representative_messages": 3
}
```

### Field Rules

Top level:

- `request_id`: required, stable caller identifier
- `brand`: required inline brand config
- `messages`: required non-empty array
- `return_mentions`: optional, defaults to `true`; set `false` to suppress per-message scores
- `max_representative_messages`: optional, defaults to `3`, allowed range `1..10`

`brand`:

- `brand_id`: required machine-readable identifier
- `canonical_name`: required display name
- `aliases`: required non-empty alias list kept for compatibility and upstream metadata
- `exclusions`: optional compatibility metadata from the caller

`messages[]`:

- `message_id`: required stable id from backend
- `timestamp`: required ISO 8601 datetime
- `title`: optional string
- `text`: optional string
- `source_type`: optional string
- `message_type`: optional string
- `url`: optional original source URL

If both `title` and `text` are empty after normalization, the message is dropped.

## Response

```json
{
  "status": "ok",
  "result": {
    "request_id": "req-001",
    "brand_id": "tbank",
    "processed_count": 1,
    "dropped_count": 0,
    "duplicate_count": 0,
    "relevant_count": 1,
    "events": [
      {
        "event_id": "req-001-event-1",
        "start_time": "2026-03-14T10:00:00+00:00",
        "end_time": "2026-03-14T10:00:00+00:00",
        "size": 1,
        "source_count": 1,
        "event_polarity": "negative",
        "event_strength": 0.91,
        "risk_score": 0.91,
        "representative_messages": [
          {
            "message_id": "m1",
            "timestamp": "2026-03-14T10:00:00+00:00",
            "source_type": "social",
            "text": "T-Bank app issue\n\nCannot log in to T-Bank app for 20 minutes."
          }
        ],
        "mention_ids": ["m1"]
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
        "low_confidence": false,
        "explanation": {
          "matched_aliases": [],
          "risk_components": {
            "negative_signal": 0.91,
            "confidence": 0.91,
            "negativity_margin": 0.84
          }
        },
        "event_id": "req-001-event-1"
      }
    ],
    "model_info": {
      "schema_version": "backend-event-inference-v1",
      "model_version": "2026-03-14T10:52:09Z",
      "encoder_name": "intfloat/multilingual-e5-large-instruct",
      "relevance_threshold": 1.0,
      "threshold_version": "prefiltered-input-v1+tone-threshold-v1"
    }
  },
  "error": null
}
```

### Result Semantics

- `processed_count`: number of request messages seen
- `dropped_count`: empty messages removed before scoring
- `duplicate_count`: currently always `0`; duplicate suppression is disabled in the online path
- `relevant_count`: incoming non-empty messages included in grouping
- `events`: grouped semantic incidents
- `mentions`: present by default; omitted only when `return_mentions=false`

### Mention Fields

- `relevance_score`: compatibility field for backend; equals `1.0` for included incoming messages
- `relevance_label`: compatibility field; equals `relevant` for included incoming messages
- `risk_score`: single message-level prioritization score derived from the negative signal, confidence, and negativity margin
- `sentiment_label`: thresholded tone class derived from calibrated probabilities
- `confidence`: max tone-class probability for the message
- `low_confidence`: `true` when `confidence` is below the configured threshold
- `explanation.risk_components`: compact breakdown of the mention-level risk calculation
- `explanation.adverse_categories`: matched adverse-news categories used for guard/debugging
- `explanation.tone_guard_applied`: optional boolean when a borderline `positive` label was blocked
- `explanation.tone_guard_reason`: optional string with the applied tone-guard reason
- `event_id`: assigned grouped event or `null`

Operator meaning:

- `confidence` and `low_confidence` tell the operator whether the label should drive product action directly or needs review.
- `explanation.adverse_categories` and `explanation.tone_guard_*` explain why obviously bad news was prevented from becoming a false `positive`.
- `matched_aliases` is preserved for backward compatibility and is typically empty when the backend has already prefiltered the message stream.

Shared risk formula for mentions and events:

```text
risk_score =
clip_0_1(
  0.75 * negative_signal
+ 0.15 * confidence
+ 0.10 * negativity_margin
)
```

Where:
- `negative_signal = p_negative`
- `confidence = max(p_negative, p_neutral, p_positive)`
- `negativity_margin = max(0, p_negative - max(p_neutral, p_positive))`

### Event Fields

- `event_id`: deterministic within request, derived from `request_id`
- `start_time`, `end_time`: min and max mention timestamps inside the event
- `size`: mention count inside the event
- `source_count`: distinct source types inside the event
- `event_polarity`: aggregated from mean tone probabilities
- `event_strength`: max of mean negative and mean positive probability
- `risk_score`: same probability-based prioritization score used for mentions, applied to event-aggregated tone probabilities
- `representative_messages`: top central messages used for display
- `mention_ids`: included message ids for the event
- `explanation.risk_components`: compact breakdown of the event-level risk calculation
- `explanation.tone_guard_count`: number of mentions inside the event whose tone label was adjusted by the adverse-news guard

Operator meaning:

- `grouping_mode` tells whether the event came from the normal shared-embedding path or a degraded fallback path.
- `grouping_encoder` tells which embedding backbone actually grouped the event.
- `fallback_reason` explains degraded grouping when an override path failed.
- `cohesion_score` and `low_confidence` help the operator judge whether a grouped event is trustworthy.

## Behavioral Notes

- All non-empty incoming messages enter the live pipeline.
- The backend is responsible for prefiltering the brand stream before calling this service.
- Duplicate suppression is currently disabled in the online path.
- Event grouping is semantic and time-aware.
- By default, event grouping reuses the scoring encoder embeddings, so there is no second embedding pass unless the event-encoder envs are overridden.
- Event polarity is aggregated from probabilities, not hard-label majority vote.
- Tone labeling is not plain argmax:
  - `negative` when `p_negative >= t_negative`
  - else `positive` when `p_positive >= t_positive`
  - else `neutral`
- A narrow adverse-news guard can downgrade borderline `positive` outputs to `neutral` or `negative`.
- Ads, bot messages, and service posts can still appear in the incoming stream if the backend forwards them; they can later be filtered in the dashboard by tone or source metadata.

## Health and Readiness

- `GET /health`: process is alive
- `GET /ready`: artifact bundle loaded and encoder/heads ready for inference
- `GET /v1/info`: service version, endpoint list, and current artifact bundle summary

If the external artifact bundle is missing or incompatible, `/ready` returns `503`.

If the service is already running the maximum number of in-flight inferences, `POST /v1/events:infer` returns `503` with:

- `error.code = "service_busy"`
- `error.message = "Inference service is busy; retry later."`
