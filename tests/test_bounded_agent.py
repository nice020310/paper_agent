from types import SimpleNamespace
import json

from app.agents.bounded_agent import AgentAction
from app.tools.paper_tools import ToolRegistry, ToolSpec
from app.workflow.paper_qa_workflow import PaperQAWorkflow, QueryAnalysis


def source(chunk_id="evidence"):
    return {
        "chunk_id": chunk_id,
        "page_number": 1,
        "text": f"grounded text for {chunk_id}",
        "rerank_score": 0.9,
    }


class FakeAnalyzer:
    def analyze(self, question):
        return QueryAnalysis(
            normalized_query=question,
            task_type="agent_research_report",
            sub_queries=[question],
        )


class FakeRetriever:
    def __init__(self, sources):
        self.sources = sources

    def search_with_status(self, query, top_k=3):
        return SimpleNamespace(
            sources=list(self.sources),
            status="answered" if self.sources else "refused",
            confidence=0.9 if self.sources else 0.0,
            reason=None if self.sources else "no_candidates",
        )


class FakePlanner:
    def __init__(self, actions):
        self.actions = list(actions)
        self.calls = []

    def plan(self, goal, allowed_tools, observations, round_number):
        self.calls.append(
            {
                "goal": goal,
                "allowed_tools": allowed_tools,
                "observations": observations,
                "round_number": round_number,
            }
        )
        if not self.actions:
            return {"action": "finish", "reason": "done"}
        return self.actions.pop(0)


class FakeLLM:
    def __init__(self, parts=None):
        self.parts = parts or []
        self.calls = 0

    def generate_answer_parts(self, question, subquery_results):
        self.calls += 1
        return self.parts


def registry(summary_handler=None, metric_handler=None, report_handler=None):
    tools = ToolRegistry()
    tools.register(
        ToolSpec(
            name="summarize_paper",
            description="summary",
            input_schema={"question": str, "sources": list},
            output_schema={"sections": list},
            handler=summary_handler
            or (
                lambda payload: {
                    "sections": [
                        {
                            "name": "method",
                            "content": "Grounded summary.",
                            "citation_chunk_ids": ["evidence"],
                        }
                    ]
                }
            ),
            allowed_stages=("pre_verify",),
        )
    )
    tools.register(
        ToolSpec(
            name="extract_metrics",
            description="metrics",
            input_schema={"question": str, "sources": list},
            output_schema={"metrics": list},
            handler=metric_handler
            or (
                lambda payload: {
                    "metrics": [
                        {
                            "name": "Recall@3",
                            "value": "1.0",
                            "dataset": "eval",
                            "baseline": "0.833",
                            "citation_chunk_ids": ["evidence"],
                        }
                    ]
                }
            ),
            allowed_stages=("pre_verify",),
        )
    )
    tools.register(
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
            handler=report_handler
            or (
                lambda payload: {
                    "report_id": "report-1",
                    "report_path": "reports/report-1.md",
                    "status": "created",
                    "summary": "verified report",
                }
            ),
            allowed_stages=("post_verify",),
        )
    )
    return tools


def workflow(planner, tools=None, llm=None, sources=None, **kwargs):
    return PaperQAWorkflow(
        retriever=FakeRetriever([source()] if sources is None else sources),
        llm_client=llm or FakeLLM(),
        relevance_threshold=0.5,
        analyzer=FakeAnalyzer(),
        tool_registry=tools or registry(),
        agent_planner=planner,
        **kwargs,
    )


def test_agent_action_rejects_arbitrary_arguments():
    try:
        AgentAction.from_raw(
            {
                "action": "tool",
                "tool_name": "os.remove",
                "path": "paper.pdf",
            }
        )
    except ValueError as exc:
        assert "unsupported fields" in str(exc)
    else:
        raise AssertionError("unsafe action must be rejected")


def test_agent_uses_observations_and_runs_report_after_verification():
    captured = {}

    def report_handler(payload):
        captured.update(payload)
        return {
            "report_id": "agent-report",
            "report_path": "reports/agent-report.md",
            "status": "created",
            "summary": "verified report",
        }

    planner = FakePlanner(
        [
            {"action": "tool", "tool_name": "summarize_paper"},
            {"action": "tool", "tool_name": "extract_metrics"},
            {"action": "tool", "tool_name": "generate_report"},
        ]
    )
    llm = FakeLLM()
    state = workflow(
        planner,
        tools=registry(report_handler=report_handler),
        llm=llm,
    ).run("Analyze methods and metrics, then create a report")

    assert llm.calls == 0
    assert planner.calls[1]["observations"][0]["tool_name"] == "summarize_paper"
    assert planner.calls[2]["observations"][1]["tool_name"] == "extract_metrics"
    assert state.agent_status == "completed"
    assert state.agent_tool_call_count == 3
    assert state.status == "answered"
    assert state.report_path == "reports/agent-report.md"
    assert "Grounded summary" in state.answer
    assert "Recall@3" in state.answer
    assert captured["answer_parts"][0]["citation_chunk_ids"] == ["evidence"]
    assert state.agent_steps[-1]["tool_name"] == "generate_report"
    assert state.agent_steps[-1]["status"] == "succeeded"


def test_repeated_successful_action_reuses_result_without_side_effect():
    calls = {"summary": 0}

    def summary_handler(payload):
        calls["summary"] += 1
        return {
            "sections": [
                {
                    "name": "method",
                    "content": "Only once.",
                    "citation_chunk_ids": ["evidence"],
                }
            ]
        }

    planner = FakePlanner(
        [
            {"action": "tool", "tool_name": "summarize_paper"}
            for _ in range(5)
        ]
    )
    state = workflow(
        planner,
        tools=registry(summary_handler=summary_handler),
    ).run("Repeat summary")

    assert calls["summary"] == 1
    assert state.agent_tool_call_count == 1
    assert state.status == "degraded"
    assert state.reason == "agent_budget_exhausted"
    assert any(step["status"] == "reused" for step in state.agent_steps)


def test_unknown_tool_twice_falls_back_to_regular_generator():
    planner = FakePlanner(
        [
            {"action": "tool", "tool_name": "os.remove"},
            {"action": "tool", "tool_name": "subprocess.run"},
        ]
    )
    llm = FakeLLM(
        [
            {
                "sub_query": "Unsafe plan",
                "answer": "Safe fallback answer.",
                "citation_chunk_ids": ["evidence"],
            }
        ]
    )
    state = workflow(planner, llm=llm).run("Unsafe plan")

    assert llm.calls == 1
    assert state.status == "degraded"
    assert state.reason == "agent_planner_unavailable"
    assert state.answer == "Safe fallback answer."
    assert state.agent_tool_call_count == 0


def test_no_sources_refuses_without_calling_planner_or_generator():
    planner = FakePlanner(
        [{"action": "tool", "tool_name": "summarize_paper"}]
    )
    llm = FakeLLM()
    state = workflow(planner, llm=llm, sources=[]).run("No evidence")

    assert planner.calls == []
    assert llm.calls == 0
    assert state.status == "refused"
    assert state.agent_status == "refused"
    assert state.agent_tool_call_count == 0


def test_failed_action_loop_stops_and_refuses_without_valid_result():
    def fail(_payload):
        raise RuntimeError("tool unavailable")

    planner = FakePlanner(
        [
            {"action": "tool", "tool_name": "summarize_paper"}
            for _ in range(5)
        ]
    )
    state = workflow(
        planner,
        tools=registry(summary_handler=fail),
    ).run("Unavailable summary")

    assert state.agent_tool_call_count == 1
    assert state.status == "refused"
    assert state.agent_status == "refused"
    assert any(
        step["error_code"] == "duplicate_failed_action"
        for step in state.agent_steps
    )


def test_report_is_blocked_when_verification_removes_all_answers():
    report_calls = {"count": 0}

    def report_handler(payload):
        report_calls["count"] += 1
        return {
            "report_id": "bad-report",
            "report_path": "reports/bad-report.md",
            "status": "created",
            "summary": "should not exist",
        }

    planner = FakePlanner(
        [{"action": "tool", "tool_name": "generate_report"}]
    )
    llm = FakeLLM(
        [
            {
                "sub_query": "Invalid report",
                "answer": "Unsupported.",
                "citation_chunk_ids": ["missing"],
            }
        ]
    )
    state = workflow(
        planner,
        tools=registry(report_handler=report_handler),
        llm=llm,
    ).run("Invalid report")

    assert report_calls["count"] == 0
    assert state.status == "refused"
    assert state.report_path is None
    assert state.agent_tool_call_count == 0
    assert state.agent_steps[-1]["status"] == "blocked"
    assert state.agent_steps[-1]["error_code"] == "verification_failed"


def test_node_trace_is_complete_and_excludes_sensitive_content():
    planner = FakePlanner(
        [
            {"action": "tool", "tool_name": "summarize_paper"},
            {"action": "finish"},
        ]
    )
    secret_question = "SECRET_QUESTION_VALUE"
    state = workflow(planner).run(secret_question)

    required_fields = {
        "request_id",
        "node",
        "status",
        "latency_ms",
        "input_count",
        "output_count",
        "fallback",
        "error_code",
    }
    assert {
        "QueryAnalyzer",
        "Retrieve",
        "Merge",
        "BoundedAgent",
        "Verify",
        "Format",
    }.issubset({item["node"] for item in state.trace})
    assert all(required_fields == set(item) for item in state.trace)
    assert all(item["request_id"] == state.request_id for item in state.trace)
    serialized = json.dumps(state.trace, ensure_ascii=False)
    assert secret_question not in serialized
    assert "grounded text for evidence" not in serialized
    assert "sources" not in serialized
    assert "prompt" not in serialized.lower()


def test_agent_trace_marks_budget_fallback_without_exposing_observations():
    planner = FakePlanner(
        [
            {"action": "tool", "tool_name": "summarize_paper"}
            for _ in range(5)
        ]
    )
    state = workflow(planner).run("Repeat until budget")

    agent_trace = next(
        item for item in state.trace if item["node"] == "BoundedAgent"
    )
    assert agent_trace["status"] == "degraded"
    assert agent_trace["fallback"] is True
    assert agent_trace["error_code"] == "agent_budget_exhausted"
    assert agent_trace["input_count"] == 1
    assert agent_trace["output_count"] == len(state.agent_observations)
