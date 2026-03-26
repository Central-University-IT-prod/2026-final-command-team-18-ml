# ML Safe Mode Matrix

| Situation | Trigger | User-visible behavior | Operator-visible signal | Main scenario survives |
|---|---|---|---|---|
| Bundle missing | `models.joblib` or `training_manifest.json` absent | `/ready` returns `503` | `service_ready_failed` log | Yes |
| Bundle incompatible | schema/version/dimension mismatch | `/ready` returns `503` | `service_ready_failed` log | Yes |
| Scoring encoder OOM | GPU OOM during `score_embed` | request retries with smaller batch; can fall back to CPU | `infer_stage_oom`, `infer_stage_retry_oom`, `infer_stage_cpu_fallback` | Yes |
| Overridden event encoder fails | operator sets a separate event encoder and it fails | request still returns grouped events using scoring embeddings | `event_encoder_startup_fallback` or `infer_event_embed_fallback` | Yes |
| GPU saturation | another inference is already running | `503 service_busy` | `infer_rejected_busy` log | Yes |
| Low-confidence tone | mention confidence below threshold | result is returned with `low_confidence=true` | `low_confidence_mentions` count in `infer_complete` | Yes |
| Borderline adverse false positive | adverse-news guard condition hits | label is downgraded from `positive` to `neutral` or `negative` | `tone_guard_*` explanation fields | Yes |

## Design Intent

- Safe mode is explicit, not silent.
- The product either returns a degraded but valid answer or rejects quickly with a clear operational reason.
- Failures do not mutate shared state or leave the service half-ready.
