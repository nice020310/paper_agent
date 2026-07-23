from concurrent.futures import TimeoutError as FutureTimeoutError

import numpy as np

from app.rag.reranker import CrossEncoderReranker, RerankingRetriever


def candidate(chunk_id, hybrid_rank):
    return {
        "chunk_id": chunk_id,
        "page_number": hybrid_rank,
        "text": f"text for {chunk_id}",
        "hybrid_rank": hybrid_rank,
        "rrf_score": 1 / (60 + hybrid_rank),
        "matched_by": ["dense", "bm25"],
    }


class FakeModel:
    def predict(self, pairs, **kwargs):
        assert kwargs["batch_size"] == 8
        assert kwargs["convert_to_numpy"] is True
        return np.array([0.2, 0.9, 0.9])


class FakeBaseRetriever:
    def __init__(self, candidates):
        self.candidates = candidates
        self.requested_top_k = None

    def search(self, query, top_k=3):
        self.requested_top_k = top_k
        return self.candidates[:top_k]


class FakeFuture:
    def __init__(self, result=None, error=None):
        self.value = result
        self.error = error
        self.cancelled = False

    def result(self, timeout=None):
        if self.error:
            raise self.error
        return self.value

    def cancel(self):
        self.cancelled = True


class FakeExecutor:
    def __init__(self, future):
        self.future = future

    def submit(self, *args, **kwargs):
        return self.future


class DummyReranker:
    def rerank(self, query, candidates, top_k):
        raise AssertionError("FakeExecutor should not invoke this method")


def test_cross_encoder_reorders_candidates_and_preserves_metadata():
    candidates = [candidate("a", 1), candidate("b", 2), candidate("c", 3)]
    reranker = CrossEncoderReranker(model=FakeModel())

    results = reranker.rerank("query", candidates, top_k=2)

    assert [result["chunk_id"] for result in results] == ["b", "c"]
    assert [result["rerank_rank"] for result in results] == [1, 2]
    assert results[0]["hybrid_rank"] == 2
    assert results[0]["matched_by"] == ["dense", "bm25"]
    assert "rerank_score" not in candidates[1]


def test_reranking_retriever_requests_ten_candidates():
    candidates = [candidate(str(index), index + 1) for index in range(12)]
    base = FakeBaseRetriever(candidates)
    reranked = [
        {**candidates[3], "rerank_score": 0.8, "rerank_rank": 1},
        {**candidates[1], "rerank_score": 0.7, "rerank_rank": 2},
        {**candidates[0], "rerank_score": 0.6, "rerank_rank": 3},
    ]
    retriever = RerankingRetriever(
        base,
        reranker=DummyReranker(),
        executor=FakeExecutor(FakeFuture(result=reranked)),
    )

    outcome = retriever.search_with_status("query", top_k=3)

    assert base.requested_top_k == 10
    assert outcome.sources == reranked
    assert outcome.status == "answered"
    assert outcome.confidence == 0.8


def test_reranker_timeout_falls_back_to_rrf_order():
    candidates = [candidate("a", 1), candidate("b", 2)]
    future = FakeFuture(error=FutureTimeoutError())
    retriever = RerankingRetriever(
        FakeBaseRetriever(candidates),
        reranker=DummyReranker(),
        executor=FakeExecutor(future),
    )

    outcome = retriever.search_with_status("query", top_k=1)

    assert [source["chunk_id"] for source in outcome.sources] == ["a"]
    assert outcome.status == "degraded"
    assert outcome.reason == "reranker_unavailable"
    assert outcome.confidence is None
    assert future.cancelled is True


def test_reranker_error_falls_back_to_rrf_order():
    candidates = [candidate("a", 1)]
    retriever = RerankingRetriever(
        FakeBaseRetriever(candidates),
        reranker=DummyReranker(),
        executor=FakeExecutor(FakeFuture(error=RuntimeError("model failed"))),
    )

    outcome = retriever.search_with_status("query", top_k=3)

    assert outcome.sources == candidates
    assert outcome.status == "degraded"
