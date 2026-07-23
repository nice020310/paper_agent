# Day 4 Compound Question Evaluation

## Setup

- Corpus: the Day 2 eleven-chunk evaluation corpus.
- Retrieval: BM25 + Dense + RRF + Cross-Encoder.
- Compound question has two labeled evidence chunks: `storage` and `tfidf`.
- Final retrieval is intentionally Top-1 to expose intent competition.
- Generation uses a deterministic evidence oracle, not DeepSeek, so the result
  measures retrieval coverage rather than generation variability.

## Result

| Mode | Retrieved evidence | Relevant evidence recall | Coverage |
|---|---|---:|---:|
| One compound query | `tfidf` | 0.500 | Not available |
| Two sub-queries | `storage`, `tfidf` | 1.000 | 1.000 |

The one-query baseline lets the two intents compete for the same Top-1 slot.
Decomposition gives each intent its own retrieval budget, recovering both
labeled chunks in this example.

## Failure Found During Evaluation

An accidental invalid expression in the analyzer call was caught by the broad
fallback handler. The request did not crash, but every compound question became
one sub-query. The evaluation failed when it expected labeled sub-query output.

The call was fixed and the deterministic test now explicitly asserts both the
compound task type and the two expected sub-queries. This demonstrates why
fallback must be observable: availability without a fallback signal can hide a
quality regression.

## Limits

- One compound question is a behavior demonstration, not production evidence.
- The analyzer is fixed for this evaluation; real DeepSeek decomposition still
  requires a labeled evaluation set.
- The verifier checks citation IDs and coverage, not semantic claim entailment.
- Top-1 exaggerates intent competition by design. Candidate count must be tuned
  with a larger dataset.
