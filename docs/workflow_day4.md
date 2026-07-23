# Day 4 Paper QA Workflow

## Flow

```text
QueryAnalyzer
-> Retrieve per sub-query (Hybrid -> Rerank -> Gate)
-> Merge by chunk_id
-> Structured Generator
-> Citation/Coverage Verifier
-> Response Formatter
```

The workflow keeps one typed state with request identity, query analysis,
per-sub-query retrieval results, merged sources, answer parts, coverage, and
final status.

## Status Rules

| Condition | Status |
|---|---|
| No answer part has a valid citation | `refused` |
| Some but not all sub-queries have valid cited answers | `partial` |
| Full coverage with a retrieval fallback | `degraded` |
| Full coverage without fallback | `answered` |

Query analysis failure falls back to the original question as one sub-query.
Structured generation is retried once; another failure returns no unverified
answer. The verifier accepts a citation only when its chunk ID was retrieved
for the same sub-query.

## Compatibility

The existing `answer`, `sources`, `status`, `confidence`, and `reason` response
fields remain. Day 4 adds `request_id`, `task_type`, `sub_queries`, `coverage`,
and `missing_sub_questions`.

The current verifier checks citation-ID validity and sub-query coverage. It does
not yet perform semantic claim entailment.
