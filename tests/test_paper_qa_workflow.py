from types import SimpleNamespace

from app.workflow.paper_qa_workflow import PaperQAWorkflow, QueryAnalysis
from app.tools.paper_tools import ToolRegistry, ToolSpec


def source(chunk_id, text=None, score=0.9):
    return {
        "chunk_id": chunk_id,
        "page_number": 1,
        "text": text or f"evidence for {chunk_id}",
        "rerank_score": score,
    }


class FakeAnalyzer:
    def __init__(self, analysis=None, error=None):
        self.analysis = analysis
        self.error = error

    def analyze(self, question):
        if self.error:
            raise self.error
        return self.analysis


class FakeRetriever:
    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = []

    def search_with_status(self, query, top_k=3):
        self.calls.append((query, top_k))
        return self.outcomes[query]


class FakeLLM:
    def __init__(self, parts=None, errors=None):
        self.parts = parts or []
        self.errors = list(errors or [])
        self.calls = 0

    def generate_answer_parts(self, question, subquery_results):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.parts


def outcome(sources, status="answered", confidence=0.9, reason=None):
    return SimpleNamespace(
        sources=sources,
        status=status,
        confidence=confidence,
        reason=reason,
    )


def compound_analysis():
    return QueryAnalysis(
        normalized_query="Why Chroma? What is wrong with TF-IDF?",
        task_type="compound_paper_qa",
        sub_queries=["Why Chroma?", "What is wrong with TF-IDF?"],
    )


def test_compound_workflow_deduplicates_sources_and_answers_all_parts():
    shared = source("shared")
    retriever = FakeRetriever(
        {
            "Why Chroma?": outcome([shared, source("chroma")]),
            "What is wrong with TF-IDF?": outcome(
                [shared, source("tfidf")],
                confidence=0.8,
            ),
        }
    )
    llm = FakeLLM(
        [
            {
                "sub_query": "Why Chroma?",
                "answer": "Chroma manages metadata.",
                "citation_chunk_ids": ["chroma", "shared"],
            },
            {
                "sub_query": "What is wrong with TF-IDF?",
                "answer": "TF-IDF has weak semantic recall.",
                "citation_chunk_ids": ["tfidf", "shared"],
            },
        ]
    )
    workflow = PaperQAWorkflow(
        retriever,
        llm,
        relevance_threshold=0.5,
        analyzer=FakeAnalyzer(compound_analysis()),
    )

    state = workflow.run("compound", top_k=3)

    assert state.task_type == "compound_paper_qa"
    assert state.sub_queries == [
        "Why Chroma?",
        "What is wrong with TF-IDF?",
    ]
    assert state.status == "answered"
    assert state.coverage == 1.0
    assert state.missing_sub_questions == []
    assert state.confidence == 0.8
    assert [call[0] for call in retriever.calls] == [
        "Why Chroma?",
        "What is wrong with TF-IDF?",
    ]
    merged_shared = next(
        item for item in state.sources if item["chunk_id"] == "shared"
    )
    assert merged_shared["sub_query_hits"] == [
        "Why Chroma?",
        "What is wrong with TF-IDF?",
    ]


def test_invalid_citation_produces_partial_answer():
    retriever = FakeRetriever(
        {
            "Why Chroma?": outcome([source("chroma")]),
            "What is wrong with TF-IDF?": outcome([source("tfidf")]),
        }
    )
    llm = FakeLLM(
        [
            {
                "sub_query": "Why Chroma?",
                "answer": "Supported answer.",
                "citation_chunk_ids": ["chroma"],
            },
            {
                "sub_query": "What is wrong with TF-IDF?",
                "answer": "Unsupported answer.",
                "citation_chunk_ids": ["missing-chunk"],
            },
        ]
    )
    workflow = PaperQAWorkflow(
        retriever,
        llm,
        relevance_threshold=0.5,
        analyzer=FakeAnalyzer(compound_analysis()),
    )

    state = workflow.run("compound")

    assert state.status == "partial"
    assert state.coverage == 0.5
    assert state.missing_sub_questions == ["What is wrong with TF-IDF?"]
    assert [part.sub_query for part in state.answer_parts] == ["Why Chroma?"]
    assert [item["chunk_id"] for item in state.sources] == ["chroma"]
    assert "Unsupported answer" not in state.answer


def test_zero_coverage_refuses_without_calling_generator():
    retriever = FakeRetriever(
        {
            "Why Chroma?": outcome([], "refused", 0.0, "no_candidates"),
            "What is wrong with TF-IDF?": outcome(
                [],
                "refused",
                0.1,
                "low_relevance",
            ),
        }
    )
    llm = FakeLLM()
    workflow = PaperQAWorkflow(
        retriever,
        llm,
        relevance_threshold=0.5,
        analyzer=FakeAnalyzer(compound_analysis()),
    )

    state = workflow.run("compound")

    assert state.status == "refused"
    assert state.coverage == 0.0
    assert state.sources == []
    assert llm.calls == 0


def test_analyzer_failure_falls_back_to_original_question():
    question = "single question"
    retriever = FakeRetriever({question: outcome([source("one")])})
    llm = FakeLLM(
        [
            {
                "sub_query": question,
                "answer": "answer",
                "citation_chunk_ids": ["one"],
            }
        ]
    )
    workflow = PaperQAWorkflow(
        retriever,
        llm,
        relevance_threshold=0.5,
        analyzer=FakeAnalyzer(error=RuntimeError("analyzer unavailable")),
    )

    state = workflow.run(question)

    assert state.task_type == "paper_qa"
    assert state.sub_queries == [question]
    assert state.status == "answered"


def test_invalid_generation_retries_once_then_refuses():
    question = "single question"
    retriever = FakeRetriever({question: outcome([source("one")])})
    llm = FakeLLM(
        errors=[ValueError("bad json"), ValueError("still bad")]
    )
    workflow = PaperQAWorkflow(
        retriever,
        llm,
        relevance_threshold=0.5,
        analyzer=FakeAnalyzer(error=RuntimeError("fallback")),
    )

    state = workflow.run(question)

    assert llm.calls == 2
    assert state.status == "refused"
    assert state.reason == "generation_invalid"
    assert state.sources == []


def test_full_coverage_with_reranker_fallback_is_degraded():
    question = "single question"
    retriever = FakeRetriever(
        {
            question: outcome(
                [source("one")],
                status="degraded",
                confidence=None,
                reason="reranker_unavailable",
            )
        }
    )
    llm = FakeLLM(
        [
            {
                "sub_query": question,
                "answer": "fallback answer",
                "citation_chunk_ids": ["one"],
            }
        ]
    )
    workflow = PaperQAWorkflow(
        retriever,
        llm,
        relevance_threshold=0.99,
        analyzer=FakeAnalyzer(error=RuntimeError("fallback")),
    )

    state = workflow.run(question)

    assert state.coverage == 1.0
    assert state.status == "degraded"
    assert state.reason == "reranker_unavailable"
    assert state.confidence is None


def tool_analysis(task_type, question):
    return QueryAnalysis(
        normalized_query=question,
        task_type=task_type,
        sub_queries=[question],
    )


def registry_with(spec):
    registry = ToolRegistry()
    registry.register(spec)
    return registry


def test_summary_tool_skips_regular_generator_and_is_verified():
    question = "Summarize this paper"
    retriever = FakeRetriever({question: outcome([source("summary")])})
    llm = FakeLLM()
    registry = registry_with(
        ToolSpec(
            name="summarize_paper",
            description="summary",
            input_schema={"question": str, "sources": list},
            output_schema={"sections": list},
            handler=lambda payload: {
                "sections": [
                    {
                        "name": "method",
                        "content": "A grounded method summary.",
                        "citation_chunk_ids": ["summary"],
                    }
                ]
            },
            allowed_stages=("pre_verify",),
        )
    )
    workflow = PaperQAWorkflow(
        retriever,
        llm,
        relevance_threshold=0.5,
        analyzer=FakeAnalyzer(tool_analysis("paper_summary", question)),
        tool_registry=registry,
    )

    state = workflow.run(question)

    assert state.selected_tool == "summarize_paper"
    assert state.status == "answered"
    assert state.coverage == 1.0
    assert llm.calls == 0
    assert state.tool_calls[0]["status"] == "succeeded"
    assert state.sources[0]["chunk_id"] == "summary"
    assert "grounded method" in state.answer.lower()


def test_summary_tool_failure_falls_back_to_generator_as_degraded():
    question = "Summarize this paper"
    retriever = FakeRetriever({question: outcome([source("summary")])})
    llm = FakeLLM(
        [
            {
                "sub_query": question,
                "answer": "Fallback summary.",
                "citation_chunk_ids": ["summary"],
            }
        ]
    )

    def fail(_payload):
        raise RuntimeError("tool unavailable")

    registry = registry_with(
        ToolSpec(
            name="summarize_paper",
            description="summary",
            input_schema={"question": str, "sources": list},
            output_schema={"sections": list},
            handler=fail,
            allowed_stages=("pre_verify",),
        )
    )
    workflow = PaperQAWorkflow(
        retriever,
        llm,
        relevance_threshold=0.5,
        analyzer=FakeAnalyzer(tool_analysis("paper_summary", question)),
        tool_registry=registry,
    )

    state = workflow.run(question)

    assert llm.calls == 1
    assert state.answer == "Fallback summary."
    assert state.status == "degraded"
    assert state.reason == "summarize_paper_unavailable"
    assert state.tool_results[0]["error_code"] == "tool_execution_error"


def test_report_failure_preserves_verified_answer_as_degraded():
    question = "Generate a report"
    retriever = FakeRetriever({question: outcome([source("report")])})
    llm = FakeLLM(
        [
            {
                "sub_query": question,
                "answer": "Verified report content.",
                "citation_chunk_ids": ["report"],
            }
        ]
    )

    def fail(_payload):
        raise RuntimeError("storage unavailable")

    registry = registry_with(
        ToolSpec(
            name="generate_report",
            description="report",
            input_schema={
                "question": str,
                "answer_parts": list,
                "sources": list,
            },
            output_schema={
                "report_id": str,
                "report_path": str,
                "status": str,
                "summary": str,
            },
            handler=fail,
            allowed_stages=("post_verify",),
        )
    )
    workflow = PaperQAWorkflow(
        retriever,
        llm,
        relevance_threshold=0.5,
        analyzer=FakeAnalyzer(tool_analysis("report_generation", question)),
        tool_registry=registry,
    )

    state = workflow.run(question)

    assert state.answer == "Verified report content."
    assert state.sources[0]["chunk_id"] == "report"
    assert state.status == "degraded"
    assert state.reason == "report_generation_failed"
    assert state.report_path is None


def test_metric_tool_routes_and_skips_regular_generator():
    question = "Extract experiment metrics"
    retriever = FakeRetriever({question: outcome([source("metric")])})
    llm = FakeLLM()
    registry = registry_with(
        ToolSpec(
            name="extract_metrics",
            description="metrics",
            input_schema={"question": str, "sources": list},
            output_schema={"metrics": list},
            handler=lambda payload: {
                "metrics": [
                    {
                        "name": "Recall@3",
                        "value": "1.0",
                        "dataset": "evaluation set",
                        "baseline": "0.833",
                        "citation_chunk_ids": ["metric"],
                    }
                ]
            },
            allowed_stages=("pre_verify",),
        )
    )
    workflow = PaperQAWorkflow(
        retriever,
        llm,
        relevance_threshold=0.5,
        analyzer=FakeAnalyzer(tool_analysis("metric_extraction", question)),
        tool_registry=registry,
    )

    state = workflow.run(question)

    assert state.selected_tool == "extract_metrics"
    assert state.status == "answered"
    assert llm.calls == 0
    assert "Recall@3" in state.answer
    assert state.sources[0]["chunk_id"] == "metric"


def test_report_tool_runs_after_verification_and_exposes_path():
    question = "Generate a report"
    retriever = FakeRetriever({question: outcome([source("report")])})
    llm = FakeLLM(
        [
            {
                "sub_query": question,
                "answer": "Verified report content.",
                "citation_chunk_ids": ["report"],
            }
        ]
    )
    captured = {}

    def generate_report(payload):
        captured.update(payload)
        return {
            "report_id": "stable-report",
            "report_path": "reports/stable-report.md",
            "status": "created",
            "summary": "one verified finding",
        }

    registry = registry_with(
        ToolSpec(
            name="generate_report",
            description="report",
            input_schema={
                "question": str,
                "answer_parts": list,
                "sources": list,
            },
            output_schema={
                "report_id": str,
                "report_path": str,
                "status": str,
                "summary": str,
            },
            handler=generate_report,
            allowed_stages=("post_verify",),
        )
    )
    workflow = PaperQAWorkflow(
        retriever,
        llm,
        relevance_threshold=0.5,
        analyzer=FakeAnalyzer(tool_analysis("report_generation", question)),
        tool_registry=registry,
    )

    state = workflow.run(question)

    assert state.status == "answered"
    assert state.report_path == "reports/stable-report.md"
    assert captured["answer_parts"][0]["citation_chunk_ids"] == ["report"]
    assert captured["sources"][0]["chunk_id"] == "report"
