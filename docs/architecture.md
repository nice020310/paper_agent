# Architecture

## Positioning

The system is a **Workflow-Orchestrated Bounded Agent**. Retrieval, relevance
gating, citation verification, status transitions, and report timing remain in
a deterministic workflow. A bounded planner dynamically selects only approved
paper tools from request-scoped observations.

## Offline Ingestion

```mermaid
flowchart LR
    PDF["Uploaded PDF"] --> PARSE["PyMuPDF by page"]
    PARSE --> CHUNK["Chunk 1000 / overlap 100"]
    CHUNK --> META["chunk_id + page_number + text"]
    META --> EMB["all-MiniLM-L6-v2 / 384d"]
    EMB --> CHROMA["Chroma collection"]
    META --> BM25["BM25 corpus"]
```

The API currently creates an independent in-process engine and Chroma
collection per uploaded paper. Paper-to-engine mappings are not persisted.

## Online Workflow

```mermaid
flowchart TB
    Q["question"] --> QA["QueryAnalyzer"]
    QA --> TR["ToolRouter"]
    TR --> SUB["sub_queries"]
    SUB --> RET["RetrieveNode"]
    RET --> DENSE["Dense Top-N"]
    RET --> SPARSE["BM25 Top-N"]
    DENSE --> RRF["RRF k=60"]
    SPARSE --> RRF
    RRF --> CE["Cross-Encoder Top-10 -> Top-3"]
    CE --> GATE["Relevance Gate"]
    GATE --> MERGE["MergeNode / chunk_id"]
    MERGE --> MODE{"task path"}
    MODE --> GEN["GenerateNode"]
    MODE --> PRE["Summary or Metrics Tool"]
    MODE --> BA["BoundedPaperAgentNode"]
    GEN --> VER["VerifyNode"]
    PRE --> VER
    BA --> VER
    VER --> POST["Post-Verify Report Tool"]
    POST --> FMT["FormatNode"]
```

## Retrieval Contract

Dense and sparse candidates share:

```text
chunk_id, page_number, text, rank, raw score
```

Fused sources additionally expose:

```text
dense_rank, bm25_rank, rrf_score, matched_by
```

Each route requests `min(corpus_size, max(10, top_k * 3))` candidates. RRF
deduplicates by `chunk_id`, and the reranker receives Hybrid Top-10 before the
final Top-3 and relevance gate.

## Workflow State and Verification

`WorkflowState` is the request-level contract. It contains normalized queries,
sub-query outcomes, merged sources, answer parts, coverage, tools, agent state,
and operational trace.

Verification requires each citation to:

1. exist in the merged source set; and
2. belong to the sub-query answered by that answer part.

Coverage maps to `answered`, `partial`, or `refused`. A usable fallback may
override `answered` with `degraded` while preserving the supported answer.

The verifier checks citation identity and ownership. It does not yet run an
entailment model over every claim.

## Tool Execution

```mermaid
flowchart LR
    INTENT["task_type or Agent action"] --> REG["ToolRegistry"]
    REG --> NAME["allowlist"]
    NAME --> STAGE["allowed stage"]
    STAGE --> INPUT["input schema"]
    INPUT --> TIMEOUT["handler + timeout"]
    TIMEOUT --> OUTPUT["output schema"]
    OUTPUT --> AUDIT["call/result records"]
```

The registered tools are `summarize_paper`, `extract_metrics`, and
`generate_report`. The report tool uses a SHA-256 content-derived ID and a
deterministic path, so identical verified input returns the existing report.

## Bounded Agent

```mermaid
flowchart LR
    GOAL["Goal"] --> PLAN["Planner"]
    PLAN --> ACT["Tool or Finish"]
    ACT --> OBS["Structured Observation"]
    OBS --> PLAN
    ACT --> VERIFY["Outer Workflow Verify"]
```

Safety and cost boundaries:

- three real tool calls;
- five planner rounds;
- 20-second wall-clock deadline;
- strict action schema and tool allowlist;
- payloads built from trusted server state;
- successful-signature reuse and failed-signature blocking;
- no cross-session memory;
- report execution deferred until after verification.

## Failure Semantics

| Condition | Behavior |
|---|---|
| No retrieval candidates | `refused/no_candidates`; no Planner or Generator |
| Low rerank relevance | Refuse before calling the LLM |
| Reranker unavailable | Fall back to RRF and mark `degraded` |
| Analyzer failure | Fall back to the original single query and trace it |
| Planner invalid twice | Fall back to the grounded Generator and mark degraded |
| Agent budget exhausted with valid output | Preserve output and mark degraded |
| Agent budget exhausted without output | Refuse |
| Invalid citations | Remove unsupported answer parts and recompute coverage |
| Report failure after valid answer | Preserve answer and mark degraded |

## Trace Layers

- Node trace: request path, status, latency, counts, fallback, error code.
- Agent steps: each Planner action and tool result status.
- Aggregate metrics: QPS, P95/P99, errors, timeouts, fallback rate.
- Offline quality: Recall@3, MRR, Top-1, coverage, and refusal metrics.

Only the first two are implemented in-process. Aggregate production telemetry
is a deployment concern, while offline quality is produced by separate scripts.

## Implemented and Designed Boundaries

| Area | Status |
|---|---|
| Hybrid/RRF/Rerank/Gate | Implemented |
| Workflow, tools, bounded agent, trace | Implemented and deterministically tested |
| DeepSeek analyzer/generator/tool/planner clients | Implemented; planner quality not yet fully evaluated |
| Redis checkpoint and cache consistency | Designed, not connected |
| RabbitMQ Outbox, retries, idempotent worker | Designed, not connected |
| JWT tool and report authorization | Designed, not connected |
| LLM gateway, MCP, GPU scheduler | Understood as next-step infrastructure, not implemented |
| Long-term memory and multi-agent runtime | Not implemented |
