# ML Limits and Applicability

## Known Limits

- Generic bank roundup texts can still connect otherwise unrelated mentions if timestamps are poor or missing.
- Missing or synthetic timestamps reduce the quality of event separation.
- Domain drift outside Russian-language bank/service discussions can degrade tone quality.
- Lexical alias inclusion intentionally keeps benign bot/promotional content in the stream.
- By default the service groups with the same scoring embeddings it already computed; a separate event encoder is only an optional override.
- Tone metrics are measured on weak labels, so regression trends matter more than absolute business claims.

## Typical Failure Modes

- Over-grouping of short generic complaints into one event when texts are too similar.
- Under-grouping when timestamps are sparse and wording differs strongly.
- Neutral/promotional messages can enter the same brand stream if the backend forwards them together with clearly relevant content.
- Borderline adverse texts can still require the tone guard to block false `positive` labels.
- Single-message events can be correct, but they are not proof of perfect topic separation.

## Safe Product Behavior

- Low-confidence mentions and events are flagged instead of silently hidden.
- Event grouping can stay on or fall back to the scoring encoder if an overridden dedicated event encoder fails.
- Scoring can retry with smaller batch sizes and CPU fallback on GPU OOM.
- If the service is saturated, it rejects with `service_busy` instead of queueing unpredictably.

## Operational Signals to Watch

- rising low-confidence rate
- repeated single-event-collapse warnings
- event-encoder fallback activation
- request-level GPU memory growth warnings
- sudden changes in split label balance during retraining

## What The Product Intentionally Does Not Do

- It does not use semantic brand filtering in the live inclusion path.
- It does not hide uncertain outputs; it returns them with explicit uncertainty signals.
- It does not treat training metrics as a guarantee of final dashboard usefulness without slice-level review.
