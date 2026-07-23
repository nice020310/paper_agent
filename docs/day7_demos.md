# Day 7 Deterministic Demos

## Purpose

These four demos make the workflow behavior reproducible without downloading a
model or calling DeepSeek. They validate orchestration, state transitions,
fallbacks, and report timing. They do not prove real-model semantic quality.

## Run

```powershell
.\.venv\Scripts\python.exe -m examples.demo_day7_workflows
```

## Cases

### 1. Normal grounded answer

- Retrieval returns relevant evidence.
- Generator emits a valid citation.
- Verify produces full coverage.
- Expected status: `answered`.

### 2. Out-of-knowledge refusal

- Retrieval returns no candidate.
- Generator call count remains zero.
- Expected status: `refused/no_candidates`.

### 3. Reranker failure fallback

- Retrieval exposes RRF evidence with `reranker_unavailable`.
- The answer is preserved without applying the reranker threshold.
- Expected status: `degraded/reranker_unavailable`.

### 4. Bounded Agent report

```text
summarize_paper
-> observation
-> extract_metrics
-> observation
-> generate_report pending
-> Verify
-> post-verify report persistence
```

- Expected status: `answered`.
- Expected real tool calls: `3`.
- The report path is content-derived and idempotent.

## Interview Boundary

Say: "These are deterministic workflow demos backed by fake model decisions. I
use them to prove branch behavior. Real DeepSeek output quality and latency are
evaluated separately and are not guaranteed by these demos."
