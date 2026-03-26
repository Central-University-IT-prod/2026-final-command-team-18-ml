# ML Approach Rationale

## Why upstream backend prefiltering

- The product needs predictable brand gating in the live path.
- The backend already owns that responsibility, so repeating keyword filtering inside the ML service would duplicate work and create two inconsistent sources of truth.
- Keeping the ML service focused on tone and grouping keeps the online contract stable and moves ambiguity into the parts of the pipeline that are explicit and measurable.

## Why CatBoost for tone

- CatBoost trains quickly on frozen embedding features.
- It works well with mixed dense features plus lightweight lexical severity features.
- It is simpler to retrain and version than a heavier end-to-end fine-tuned serving stack.

## Why shared E5 embeddings now

- The runtime already depends on E5 for scoring features and the current bundle was trained on that representation.
- Reusing the same embedding matrix for grouping removes the second embedding pass and reduces inference latency.
- The shared-embedding path is simpler to deploy because it avoids a second required event-encoder cache by default.

## Why not semantic relevance filtering online

- The current product semantics assume the backend already sends the brand stream.
- A semantic relevance gate would make production inclusion harder to explain and more failure-prone.
- Relevance remains in the bundle only for compatibility and diagnostics, not as the online source of truth.

## Why thresholds and an adverse-news guard

- Plain argmax was leaking too many clearly adverse texts into `positive`.
- Thresholds let the release process tune class decisions against validation goals.
- The adverse-news guard is intentionally narrow and only corrects the most dangerous borderline positives.

## Alternatives considered and not promoted

- Dedicated event encoder by default:
  - can help grouping quality in some slices
  - was rejected as the default because it adds latency and deployment complexity
- Pure end-to-end semantic relevance online:
  - rejected because upstream backend filtering plus explicit downstream scoring is easier to operate and explain
- Replacing CatBoost with a larger end-to-end tone model:
  - rejected for now because it raises serving complexity and retraining cost without proof of a sufficient gain
