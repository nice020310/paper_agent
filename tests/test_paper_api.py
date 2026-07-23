import asyncio
from types import SimpleNamespace

from app.api import paper_api


class FakeEngine:
    def answer(self, question, top_k=3):
        assert question == "What metrics are used?"
        assert top_k == 2
        return SimpleNamespace(
            answer="PSNR and SSIM.",
            status="answered",
            confidence=0.93,
            reason=None,
            sources=[
                {
                    "chunk_id": "metrics",
                    "page_number": 2,
                    "text": "PSNR and SSIM are used.",
                    "rrf_score": 0.03,
                    "dense_rank": 1,
                    "bm25_rank": 1,
                    "matched_by": ["dense", "bm25"],
                    "rerank_score": 0.93,
                    "rerank_rank": 1,
                }
            ],
        )


def test_ask_api_remains_compatible_with_additive_source_fields():
    file_id = "hybrid-test"
    paper_api.PAPER_ENGINES[file_id] = FakeEngine()
    try:
        response = asyncio.run(
            paper_api.ask_paper(
                paper_api.AskRequest(
                    file_id=file_id,
                    question="What metrics are used?",
                    top_k=2,
                )
            )
        )
    finally:
        paper_api.PAPER_ENGINES.pop(file_id, None)

    assert response["answer"] == "PSNR and SSIM."
    assert response["sources"][0]["page_number"] == 2
    assert response["sources"][0]["matched_by"] == ["dense", "bm25"]
    assert response["status"] == "answered"
    assert response["confidence"] == 0.93
    assert response["reason"] is None
    assert response["selected_tool"] is None
    assert response["tool_calls"] == []
    assert response["tool_results"] == []
    assert response["report_path"] is None
