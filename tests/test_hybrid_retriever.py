import pytest

from app.rag.hybrid_retriever import BM25Retriever, HybridRetriever


class FakeRetriever:
    def __init__(self, results=None, error=None):
        self.results = results or []
        self.error = error
        self.requested_top_k = None

    def search(self, query, top_k=3):
        self.requested_top_k = top_k
        if self.error:
            raise self.error
        return self.results[:top_k]


def candidate(chunk_id, rank, retriever, page_number=1, score=1.0):
    result = {
        "chunk_id": chunk_id,
        "page_number": page_number,
        "text": f"text for {chunk_id}",
        "retriever": retriever,
        "rank": rank,
        "raw_score": score,
    }
    if retriever == "dense":
        result["dense_distance"] = score
    else:
        result["bm25_score"] = score
    return result


def test_bm25_ranks_exact_technical_term_first():
    retriever = BM25Retriever(
        [
            {"chunk_id": "model", "page_number": 1, "text": "The embedding model is all-MiniLM-L6-v2 with 384 dimensions."},
            {"chunk_id": "metrics", "page_number": 2, "text": "PSNR and SSIM measure image quality."},
            {"chunk_id": "storage", "page_number": 3, "text": "Chroma stores vectors and metadata."},
        ]
    )

    results = retriever.search("all-MiniLM-L6-v2", top_k=3)

    assert results[0]["chunk_id"] == "model"
    assert results[0]["retriever"] == "bm25"
    assert results[0]["bm25_score"] > 0


def test_bm25_handles_corpus_without_searchable_tokens():
    retriever = BM25Retriever(
        [{"chunk_id": "punctuation", "page_number": 1, "text": "... !!!"}]
    )

    assert retriever.search("query", top_k=3) == []


def test_rrf_deduplicates_and_rewards_candidates_from_both_routes():
    dense = FakeRetriever(
        [candidate("a", 1, "dense"), candidate("b", 2, "dense")]
    )
    sparse = FakeRetriever(
        [candidate("b", 1, "bm25"), candidate("c", 2, "bm25")]
    )
    retriever = HybridRetriever(dense, sparse, corpus_size=3, rrf_k=60)

    results = retriever.search("query", top_k=3)

    assert [item["chunk_id"] for item in results] == ["b", "a", "c"]
    assert results[0]["matched_by"] == ["dense", "bm25"]
    assert results[0]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)
    assert results[0]["dense_rank"] == 2
    assert results[0]["bm25_rank"] == 1


def test_hybrid_keeps_candidates_found_by_only_one_route():
    dense = FakeRetriever([candidate("dense-only", 1, "dense")])
    sparse = FakeRetriever([candidate("bm25-only", 1, "bm25")])
    retriever = HybridRetriever(dense, sparse, corpus_size=2)

    results = retriever.search("query", top_k=2)

    assert {item["chunk_id"] for item in results} == {
        "dense-only",
        "bm25-only",
    }
    assert {tuple(item["matched_by"]) for item in results} == {
        ("dense",),
        ("bm25",),
    }


def test_hybrid_falls_back_when_one_route_fails():
    dense = FakeRetriever(error=RuntimeError("dense unavailable"))
    sparse = FakeRetriever([candidate("bm25", 1, "bm25")])
    retriever = HybridRetriever(dense, sparse, corpus_size=1)

    results = retriever.search("PSNR", top_k=3)

    assert [item["chunk_id"] for item in results] == ["bm25"]
    assert results[0]["matched_by"] == ["bm25"]


def test_hybrid_handles_empty_query_and_caps_route_top_k():
    dense = FakeRetriever([candidate(str(i), i + 1, "dense") for i in range(4)])
    sparse = FakeRetriever([])
    retriever = HybridRetriever(dense, sparse, corpus_size=4)

    assert retriever.search("", top_k=10) == []
    results = retriever.search("query", top_k=10)

    assert len(results) == 4
    assert dense.requested_top_k == 4


def test_rrf_k_must_be_positive():
    with pytest.raises(ValueError):
        HybridRetriever(FakeRetriever(), FakeRetriever(), corpus_size=1, rrf_k=0)
