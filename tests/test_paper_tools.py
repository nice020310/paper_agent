from pathlib import Path
from uuid import uuid4

from app.tools.paper_tools import build_default_tool_registry


class FakeToolLLM:
    def summarize_paper(self, question, sources):
        return {
            "sections": [
                {
                    "name": "method",
                    "content": "The paper uses hybrid retrieval.",
                    "citation_chunk_ids": [sources[0]["chunk_id"]],
                }
            ]
        }

    def extract_metrics(self, question, sources):
        return {
            "metrics": [
                {
                    "name": "Recall@3",
                    "value": "1.0",
                    "dataset": "six-query evaluation",
                    "baseline": "0.833",
                    "citation_chunk_ids": [sources[0]["chunk_id"]],
                }
            ]
        }


def source(chunk_id="evidence"):
    return {
        "chunk_id": chunk_id,
        "page_number": 2,
        "text": "The paper reports Recall@3 of 1.0.",
    }


def test_registry_rejects_unknown_tool_and_invalid_input():
    registry = build_default_tool_registry(FakeToolLLM(), "unused")

    unknown = registry.execute("os.system", {}, "pre_verify")
    invalid = registry.execute(
        "summarize_paper",
        {"question": "summary"},
        "pre_verify",
    )

    assert unknown.status == "failed"
    assert unknown.error_code == "tool_not_allowed"
    assert invalid.status == "failed"
    assert invalid.error_code == "invalid_tool_input"


def test_summary_and_metric_tools_return_structured_citations():
    registry = build_default_tool_registry(FakeToolLLM(), Path("unused"))
    payload = {"question": "inspect", "sources": [source()]}

    summary = registry.execute("summarize_paper", payload, "pre_verify")
    metrics = registry.execute("extract_metrics", payload, "pre_verify")

    assert summary.status == "succeeded"
    assert summary.output["sections"][0]["citation_chunk_ids"] == ["evidence"]
    assert metrics.status == "succeeded"
    assert metrics.output["metrics"][0]["name"] == "Recall@3"


def test_report_tool_is_idempotent_for_same_verified_content():
    report_dir = Path("tests/.tool-test-artifacts") / uuid4().hex
    registry = build_default_tool_registry(FakeToolLLM(), report_dir)
    payload = {
        "question": "Generate a report",
        "answer_parts": [
            {
                "sub_query": "Finding",
                "answer": "Grounded answer.",
                "citation_chunk_ids": ["evidence"],
            }
        ],
        "sources": [source()],
    }

    try:
        first = registry.execute("generate_report", payload, "post_verify")
        second = registry.execute("generate_report", payload, "post_verify")

        assert first.status == "succeeded"
        assert first.output["status"] == "created"
        assert second.status == "succeeded"
        assert second.output["status"] == "existing"
        assert first.output["report_id"] == second.output["report_id"]
        assert first.output["report_path"] == second.output["report_path"]
        assert len(list(report_dir.glob("*.md"))) == 1
    finally:
        for artifact in report_dir.glob("*"):
            artifact.unlink()
        if report_dir.exists():
            report_dir.rmdir()
        parent = report_dir.parent
        if parent.exists() and not any(parent.iterdir()):
            parent.rmdir()
