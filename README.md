# Multimedia Forensics Paper Agent

A paper research system that evolved from a basic RAG prototype into a
**Workflow-Orchestrated Bounded Agent**. It targets long multimedia-forensics
papers, where users need grounded answers, structured summaries, experiment
metrics, and reproducible reports with citations.

The project keeps retrieval and verification deterministic, while allowing a
bounded planner to select approved tools from observations.

## Current Status

- Hybrid retrieval, reranking, relevance gating, explicit workflow, tools,
  bounded-agent execution, and node tracing are implemented.
- `47` deterministic tests pass.
- Day 2 and Day 3 quality results come from small demonstration datasets. They
  show behavior and failure modes, not production quality.
- Redis, RabbitMQ, JWT authorization, an LLM gateway, MCP, and GPU scheduling
  are productionization designs only. They are not deployed in this project.

## Architecture

```mermaid
flowchart TB
    subgraph Offline["Offline document ingestion"]
        UP["PDF upload"] --> PARSE["PyMuPDF page parsing"]
        PARSE --> SPLIT["Chunk 1000 / overlap 100"]
        SPLIT --> EMB["all-MiniLM-L6-v2 / 384 dimensions"]
        SPLIT --> BMIDX["BM25 corpus"]
        EMB --> CHROMA["Chroma dense index + metadata"]
    end

    subgraph Online["Online paper workflow"]
        Q["Question"] --> ANALYZE["QueryAnalyzer"]
        ANALYZE --> ROUTER["ToolRouter / task type"]
        ROUTER --> RETRIEVE["Retrieve each sub-query"]
        CHROMA --> RETRIEVE
        BMIDX --> RETRIEVE
        RETRIEVE --> RRF["RRF fusion / Hybrid Top-10"]
        RRF --> RERANK["Cross-Encoder rerank / Top-3"]
        RERANK --> GATE["Relevance Gate"]
        GATE --> MERGE["Merge by chunk_id"]
        MERGE --> BRANCH{"Execution path"}
        BRANCH --> GEN["Grounded Generator"]
        BRANCH --> TOOLS["Summary / Metrics Tool"]
        BRANCH --> AGENT["Bounded Agent Loop"]
        AGENT --> PLAN["Plan -> Act -> Observe -> Replan"]
        PLAN --> AGENT
        GEN --> VERIFY["Citation + coverage Verify"]
        TOOLS --> VERIFY
        AGENT --> VERIFY
        VERIFY --> REPORT["Post-Verify report tool"]
        REPORT --> FORMAT["Answer + cited sources + trace"]
    end

    DEEPSEEK["DeepSeek API"] --> ANALYZE
    DEEPSEEK --> GEN
    DEEPSEEK --> TOOLS
    DEEPSEEK --> PLAN
```

See [docs/architecture.md](docs/architecture.md) for node contracts, failure
paths, and implemented-versus-designed boundaries.

## Retrieval Pipeline

```text
BM25 Top-N + Dense Top-N
-> stable chunk_id deduplication
-> Reciprocal Rank Fusion, k=60
-> Hybrid Top-10
-> cross-encoder/ms-marco-MiniLM-L-6-v2
-> Relevance Gate
-> final Top-3
```

| Parameter | Value |
|---|---|
| PDF parser | PyMuPDF |
| Chunk size / overlap | `1000 / 100` characters in the upload path |
| Dense model | `all-MiniLM-L6-v2` |
| Embedding dimension | `384` |
| Vector store | Chroma |
| RRF constant | `60` |
| Candidates per recall route | `min(corpus_size, max(10, top_k * 3))` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Reranker max length / batch | `512 / 8` |
| Rerank candidates / final output | `Top-10 / Top-3` |

Dense and BM25 scores are not added directly because their scales and
directions differ. RRF combines ranks, while the Cross-Encoder jointly reads a
query and candidate for finer ordering.

## Workflow and Agent

The explicit workflow supports query decomposition, per-sub-query retrieval,
source merging, citation validation, and coverage-aware states:

- `answered`: every sub-question has supported evidence.
- `partial`: only part of a compound question is supported.
- `refused`: no supported answer remains.
- `degraded`: a fallback path returned a usable result.

Three registered tools are available:

- `summarize_paper`: evidence-scoped structured summary.
- `extract_metrics`: metric, value, dataset, baseline, and citations.
- `generate_report`: idempotent Markdown report from verified findings.

The bounded agent is constrained by:

- `3` real tool calls, `5` planner rounds, and a `20s` deadline.
- Strict `tool` or `finish` action schema.
- Tool allowlist and server-built payloads.
- Duplicate successful-action reuse and failed-action blocking.
- Request-scoped observations only.
- Mandatory verification before report persistence.

It is not an open-ended autonomous or multi-agent runtime.

## Evaluation

### Hybrid retrieval, six labeled questions

| Mode | Recall@3 | MRR | Top-1 |
|---|---:|---:|---:|
| Dense | 0.833 | 0.750 | 0.667 |
| BM25 + Dense + RRF | 1.000 | 0.917 | 0.833 |

BM25 recovered the exact identifier `ZXQ-9471`; dense retrieval preserved the
semantic-paraphrase case. See
[docs/retrieval_evaluation_day2.md](docs/retrieval_evaluation_day2.md).

### Reranker and gate, small calibration set

| Metric | Result |
|---|---:|
| Refusal precision | 1.000 |
| Refusal recall | 0.750 |
| False-answer rate | 0.250 |
| Warm CPU rerank P95 | about 184 ms |

The English reranker moved the correct English evidence for a Chinese query out
of Top-3. Recall@3 fell from `1.000` to `0.833`, and MRR fell from `0.917` to
`0.833`. This failure is retained because reranking does not guarantee an
improvement when model language capability does not match traffic. See
[docs/rerank_evaluation_day3.md](docs/rerank_evaluation_day3.md).

## Observability

Each node trace contains only operational metadata:

```text
request_id, node, status, latency_ms,
input_count, output_count, fallback, error_code
```

Agent decisions are recorded separately in `agent_steps`. Full paper text,
prompts, sources, JWTs, and tool payloads are excluded from high-frequency
trace records.

## API Compatibility

`POST /api/papers/ask` preserves the original fields:

```text
answer, sources, status, confidence, reason
```

Workflow, tool, agent, and trace metadata are additive optional fields, so an
older client can continue reading `answer + sources`.

## Run Locally

Use Python 3.8 and install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m streamlit run frontend\streamlit_app.py
```

Environment variables are documented in [.env.example](.env.example). More
details are in [run_local.md](run_local.md).

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The deterministic suite uses fake analyzers, planners, retrievers, models, and
tools. It verifies code contracts and failure branches without requiring model
downloads or external APIs. Real-model evaluations are kept separate.

## Deterministic Demos

Run the four interview demos:

```powershell
.\.venv\Scripts\python.exe -m examples.demo_day7_workflows
```

They cover a normal answer, an out-of-knowledge refusal, a reranker fallback,
and a bounded-agent report. See [docs/day7_demos.md](docs/day7_demos.md).

## Important Limitations

- Chroma engines and paper records are held in process memory; restart requires
  re-upload and index rebuild.
- `all-MiniLM-L6-v2` and the English reranker are weak for Chinese-query to
  English-document traffic.
- The gate threshold was calibrated on only 10 positive and 10 hard-negative
  pairs.
- Verification checks citation IDs and sub-query ownership, not semantic
  entailment of every claim.
- Analyzer fallback can silently reduce a compound question to one query; trace
  exposes this as a fallback.
- Real DeepSeek planner reliability, production concurrency, Redis/RabbitMQ,
  authorization, LLM gateway routing, MCP integration, and GPU scheduling have
  not been production-tested here.

## Project Layout

```text
app/api/        FastAPI endpoints
app/rag/        PDF, hybrid retrieval, reranking, and calibration
app/workflow/   Explicit paper QA workflow and verification
app/agents/     Bounded agent and existing domain agents
app/tools/      Tool registry, paper tools, metrics, and reports
tests/          Deterministic unit and workflow tests
docs/           Architecture and small real-model evaluations
examples/       Evaluation scripts and labeled demonstration data
frontend/       Streamlit client
```
