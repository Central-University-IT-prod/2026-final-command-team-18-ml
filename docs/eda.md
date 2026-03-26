# EDA Summary

This repository does not commit raw private texts or raw training data. This document is a safe aggregate-only summary of the reference dataset used for the current promoted bundle and reviewer validation.

For the reproducible offline workflow, see [Data workflow](data_workflow.md). For the promoted bundle that uses this dataset summary, see [Promoted bundle summary](ml_promoted_bundle.md).

## Dataset Scope and Provenance

- source kind: external Excel export outside git
- preparation schema: `prepared-dataset-v2`
- covered time range: `2025-07-01` to `2026-03-04`
- processed rows: `188,278`
- visible mentions after cleaning: `174,846`
- empty rows dropped: `151` (`0.08%`)
- exact duplicates removed during preparation: `13,281` (`7.05%`)

Main takeaway:

- the raw export is large enough for stable chronological splits
- duplicate removal is not optional at training time
- the live service intentionally does not reuse this exact duplicate-suppression logic online

## Source and Message-Type Distribution

Top source types in visible mentions:

| Source type | Count | Share |
| --- | ---: | ---: |
| `Соцсети` | `73,099` | `41.81%` |
| `Мессенджеры чаты` | `59,817` | `34.21%` |
| `Мессенджеры каналы` | `14,723` | `8.42%` |
| `Видео` | `13,354` | `7.64%` |
| `Онлайн-СМИ` | `4,162` | `2.38%` |

Message-type distribution:

| Message type | Count | Share |
| --- | ---: | ---: |
| `Пост` | `92,033` | `52.64%` |
| `Комментарий с поисковыми словами` | `34,304` | `19.62%` |
| `Комментарий без поисковых слов` | `29,064` | `16.62%` |
| `Репост` | `18,913` | `10.82%` |
| `Репост с дополнением` | `503` | `0.29%` |

Main takeaway:

- social/chat traffic dominates the corpus, so the model must handle short, noisy, conversational Russian text
- this distribution explains why a lightweight CatBoost head on top of sentence embeddings is a better fit than a slower end-to-end deep classifier for the deployed service

## Weak Labels and Heuristic Signals

Weak relevance labels:

| Label | Count | Share |
| --- | ---: | ---: |
| `relevant` | `117,697` | `67.31%` |
| `irrelevant` | `57,149` | `32.69%` |

Weak sentiment labels:

| Label | Count | Share |
| --- | ---: | ---: |
| `negative` | `29,093` | `16.64%` |
| `neutral` | `115,840` | `66.25%` |
| `positive` | `29,913` | `17.11%` |

Selected heuristic/adverse indicators:

| Signal | Count | Share |
| --- | ---: | ---: |
| `tmobile_reference` | `79,738` | `45.60%` |
| `payment_or_donation` | `49,982` | `28.59%` |
| `short_or_colloquial` | `40,944` | `23.42%` |
| `ad_or_contact_boilerplate` | `35,099` | `20.07%` |
| `sarcasm_or_irony` | `935` | `0.53%` |

Main takeaway:

- the dataset is highly neutral-heavy, so plain argmax tone labeling is a bad fit
- lexical noise is substantial, which justifies explicit heuristic features and the adverse-news guard
- exclusion logic matters because `tmobile_reference` is common enough to create real alias noise

## Duplicate and Conflict Observations

Preparation-time observations:

- exact duplicates removed before training: `13,281`
- conflicting duplicate-text groups removed from tone training: `139`
- tone-training cleanup kept `65,454` training rows out of `149,711` train candidates
- tone-training cleanup kept `929` validation rows out of `10,902` validation candidates

Main takeaway:

- duplicate-text conflicts are common enough to pollute tone learning if not cleaned
- the tone model should be trained only on relevant rows with valid tone labels after conflict cleanup

## Chronological Split

Reference split sizes:

| Split | Count | Share |
| --- | ---: | ---: |
| `train` | `149,711` | `85.62%` |
| `val` | `10,902` | `6.24%` |
| `test` | `14,233` | `8.14%` |

Boundaries:

- train end: `2026-02-20`
- validation end: `2026-02-25`
- test end: `2026-03-04`

Main takeaway:

- the repo uses chronological splits because the case is operational and time-ordered, not i.i.d.
- this is stricter than a random split and better matches how the service is actually used

## Validation Slice That Influenced Modeling

Reference tone evaluation for the promoted bundle:

| Metric | Value |
| --- | ---: |
| accuracy | `71.81%` |
| macro-F1 | `66.92%` |
| weighted-F1 | `70.55%` |
| negative precision | `67.39%` |
| negative recall | `52.23%` |
| negative F1 | `58.85%` |

Adverse-news slice on the tone test set:

| Metric | Value |
| --- | ---: |
| support | `865` |
| share of tone test support | `39.02%` |
| negative precision | `69.68%` |
| negative recall | `48.28%` |
| negative F1 | `57.04%` |
| positive leakage rate | `7.05%` |

Main takeaway:

- adverse-news performance is important enough to track separately from overall tone accuracy
- the thresholded tone policy and adverse-news guard were added because this slice is operationally riskier than generic neutral drift

## Why This EDA Matters for the Final Design

This aggregate EDA directly shaped the final system choices:

- backend prefiltering stayed upstream because the corpus is dominated by short, noisy social/chat mentions where additional in-service keyword gating would add little value and duplicate work
- the scoring backbone stayed on `intfloat/multilingual-e5-large-instruct` because it is already compatible with the trained CatBoost bundle
- shared E5 grouping became the default because it reduces latency and operational complexity compared with a second embedding pass
- the tone head uses `E+A+B` features because the dataset contains real lexical severity signals that help adverse-news handling
- thresholded tone labeling and the adverse-news guard were kept because the negative slice is more important than raw balanced argmax behavior
