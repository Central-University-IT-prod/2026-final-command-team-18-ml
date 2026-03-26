# ML Monitoring Runbook

This file lists the runtime signals that should be watched during operation.

## Request-Level Signals

Watch these log events:

- `infer_complete`
- `infer_rejected_busy`
- `infer_single_event_warning`
- `infer_degraded_mode`
- `infer_memory_growth_warning`

## What They Mean

- `infer_complete`
  - the primary per-request summary
  - contains counts, stage timings, confidence summary, and total latency
- `infer_rejected_busy`
  - the service is saturated and rejecting requests quickly instead of queueing
- `infer_single_event_warning`
  - many included messages collapsed into one event; investigate grouping quality
- `infer_degraded_mode`
  - the runtime answered using a fallback path
- `infer_memory_growth_warning`
  - allocated device memory rose more than expected within a stage

## Suggested Operator Checks

Use container logs or log aggregation to search for:

```bash
rg 'infer_complete|infer_rejected_busy|infer_single_event_warning|infer_degraded_mode|infer_memory_growth_warning'
```

Healthy patterns:

- `infer_complete` present for each request
- `score_embed_ms` visible
- `event_embed_ms=0.00` in the default shared-E5 path
- rare or zero `infer_degraded_mode`
- rare or zero `infer_rejected_busy`

Warning patterns:

- rising `low_confidence_mentions`
- frequent `infer_single_event_warning`
- frequent `infer_rejected_busy`
- repeated `infer_stage_cpu_fallback`
- repeated `service_ready_failed`

## Degradation Review Checklist

If quality or stability looks worse:

1. inspect the current bundle with `artifacts-info`
2. compare the active bundle against the promoted bundle summary
3. review recent `infer_degraded_mode` and `infer_memory_growth_warning` logs
4. re-run `evaluate` on the promoted bundle
5. roll back the bundle if needed
