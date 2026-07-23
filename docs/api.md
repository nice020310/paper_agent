# API Notes

## Current Endpoints

- `GET /`
- `GET /health`
- `GET /api/papers/status`
- `GET /api/images/status`
- `GET /api/reports/status`

More endpoints will be added incrementally:

- `POST /api/papers/upload`
- `POST /api/papers/ask`
- `POST /api/papers/analyze`
- `POST /api/papers/compare`
- `POST /api/images/metrics`
- `POST /api/reports/markdown`
# Paper Question API

`POST /api/papers/ask` keeps the existing `answer` and `sources` fields and
adds retrieval-state metadata:

```json
{
  "answer": "...",
  "sources": [],
  "status": "answered",
  "confidence": 0.91,
  "reason": null
}
```

- `status`: `answered`, `refused`, or `degraded`.
- `confidence`: the top Cross-Encoder score, or `null` after RRF fallback.
- `reason`: `no_candidates`, `low_relevance`, or `reranker_unavailable`.
- Reranked sources additionally contain `rerank_score` and `rerank_rank`.

Refused requests do not call the LLM and return an empty `sources` list.

Day 4 adds Workflow metadata without removing existing fields:

```json
{
  "request_id": "9f...",
  "task_type": "compound_paper_qa",
  "sub_queries": ["Why Chroma?", "What is wrong with TF-IDF?"],
  "coverage": 0.5,
  "missing_sub_questions": ["What is wrong with TF-IDF?"]
}
```

`partial` means at least one sub-query has a valid cited answer while another
sub-query is missing. Sources include `sub_query_hits` after merge.
