# ML Behavior Examples

These examples are reviewer-facing illustrations of how the current runtime behaves.

## 1. Normal Negative Case

- message: obvious outage complaint
- expected output:
  - `sentiment_label = negative`
  - `risk_score` high
  - `low_confidence = false`

## 2. Low-Confidence Case

- message: vague finance discussion with weak sentiment cues
- expected output:
  - result is still returned
  - `low_confidence = true`
  - `confidence` explains why the label should be treated cautiously

## 3. Adverse-News Guard Case

- message: model leans `positive`, but headline/body contains adverse categories such as regulatory action or outage
- expected output:
  - borderline `positive` is blocked
  - `explanation.tone_guard_applied = true`
  - `explanation.tone_guard_reason` explains the downgrade

## 4. Degraded Grouping Case

- operator overrides the event encoder and it fails
- expected output:
  - service still groups events
  - `grouping_mode = scoring-encoder-fallback`
  - `fallback_reason` is visible in the event explanation

## 5. Busy-Service Rejection

- second request arrives while the single inference slot is occupied
- expected output:
  - HTTP `503`
  - `error.code = service_busy`
  - the running request is unaffected
