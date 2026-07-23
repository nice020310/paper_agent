"""Run four deterministic Day 7 workflow demonstrations.

These demos verify orchestration and failure semantics without network access.
They do not measure real-model answer quality.
"""

import json
from pathlib import Path
from types import SimpleNamespace

from app.tools.paper_tools import build_default_tool_registry
from app.workflow.paper_qa_workflow import PaperQAWorkflow, QueryAnalysis


class StaticAnalyzer:
    def __init__(self, task_type="paper_qa"):
        self.task_type = task_type

    def analyze(self, question):
        return QueryAnalysis(
            normalized_query=question,
            task_type=self.task_type,
            sub_queries=[question],
        )


class StaticRetriever:
    def __init__(
        self,
        sources,
        status="answered",
        confidence=0.9,
        reason=None,
    ):
        self.sources = sources
        self.status = status
        self.confidence = confidence
        self.reason = reason

    def search_with_status(self, query, top_k=3):
        return SimpleNamespace(
            sources=list(self.sources),
            status=self.status,
            confidence=self.confidence,
            reason=self.reason,
        )


class DemoLLM:
    def __init__(self):
        self.answer_calls = 0

    def generate_answer_parts(self, question, subquery_results):
        self.answer_calls += 1
        source_id = subquery_results[0].sources[0]["chunk_id"]
        return {
            "answer_parts": [
                {
                    "sub_query": subquery_results[0].sub_query,
                    "answer": "The answer is grounded in the retrieved paper evidence.",
                    "citation_chunk_ids": [source_id],
                }
            ]
        }

    def summarize_paper(self, question, sources):
        return {
            "sections": [
                {
                    "name": "method",
                    "content": "The method combines dense and lexical retrieval.",
                    "citation_chunk_ids": [sources[0]["chunk_id"]],
                }
            ]
        }

    def extract_metrics(self, question, sources):
        return {
            "metrics": [
                {
                    "name": "Recall@3",
                    "value": "1.000",
                    "dataset": "six-query demonstration set",
                    "baseline": "0.833",
                    "citation_chunk_ids": [sources[0]["chunk_id"]],
                }
            ]
        }


class SequencePlanner:
    def __init__(self, actions):
        self.actions = list(actions)
        self.calls = 0

    def plan(self, goal, allowed_tools, observations, round_number):
        self.calls += 1
        return self.actions.pop(0)


def evidence():
    return {
        "chunk_id": "paper-evidence-1",
        "page_number": 3,
        "text": "The paper uses hybrid retrieval and reports Recall@3 of 1.000.",
        "rerank_score": 0.9,
    }


def build_workflow(
    retriever,
    llm,
    task_type="paper_qa",
    planner=None,
    report_dir=None,
):
    registry = build_default_tool_registry(
        llm,
        report_dir or Path("app/storage/reports/day7-demo"),
    )
    return PaperQAWorkflow(
        retriever=retriever,
        llm_client=llm,
        relevance_threshold=0.5,
        analyzer=StaticAnalyzer(task_type),
        tool_registry=registry,
        agent_planner=planner,
    )


def normal_answer_demo():
    llm = DemoLLM()
    state = build_workflow(
        StaticRetriever([evidence()]),
        llm,
    ).run("What retrieval method does the paper use?")
    assert state.status == "answered"
    assert state.coverage == 1.0
    return summarize("normal_answer", state, llm)


def refusal_demo():
    llm = DemoLLM()
    state = build_workflow(
        StaticRetriever([], "refused", 0.0, "no_candidates"),
        llm,
    ).run("What Kubernetes version was used?")
    assert state.status == "refused"
    assert llm.answer_calls == 0
    return summarize("knowledge_base_refusal", state, llm)


def reranker_fallback_demo():
    llm = DemoLLM()
    state = build_workflow(
        StaticRetriever(
            [evidence()],
            status="degraded",
            confidence=None,
            reason="reranker_unavailable",
        ),
        llm,
    ).run("What retrieval method does the paper use?")
    assert state.status == "degraded"
    assert state.reason == "reranker_unavailable"
    return summarize("reranker_fallback", state, llm)


def agent_report_demo():
    llm = DemoLLM()
    planner = SequencePlanner(
        [
            {"action": "tool", "tool_name": "summarize_paper"},
            {"action": "tool", "tool_name": "extract_metrics"},
            {"action": "tool", "tool_name": "generate_report"},
        ]
    )
    state = build_workflow(
        StaticRetriever([evidence()]),
        llm,
        task_type="agent_research_report",
        planner=planner,
    ).run("Analyze the method and metrics, then generate a report.")
    assert state.status == "answered"
    assert state.agent_tool_call_count == 3
    assert state.report_path
    result = summarize("bounded_agent_report", state, llm)
    result["planner_calls"] = planner.calls
    return result


def summarize(name, state, llm):
    return {
        "demo": name,
        "status": state.status,
        "reason": state.reason,
        "coverage": state.coverage,
        "answer_calls": llm.answer_calls,
        "source_ids": [source["chunk_id"] for source in state.sources],
        "agent_status": state.agent_status,
        "agent_tool_call_count": state.agent_tool_call_count,
        "report_path": state.report_path,
        "trace_nodes": [item["node"] for item in state.trace],
    }


def main():
    results = [
        normal_answer_demo(),
        refusal_demo(),
        reranker_fallback_demo(),
        agent_report_demo(),
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
