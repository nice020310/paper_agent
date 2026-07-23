from app.rag.rag_engine import REFUSAL_ANSWER, RagEngine
from app.rag.reranker import RetrievalOutcome


class FakeRetriever:
    def __init__(self, sources):
        self.sources = sources
        self.calls = []

    def search(self, query, top_k=3):
        self.calls.append((query, top_k))
        return self.sources[:top_k]


class FakeLLM:
    def __init__(self):
        self.question = None
        self.context = None

    def generate_answer(self, question, context):
        self.question = question
        self.context = context
        return "grounded answer"


def test_rag_engine_uses_injected_hybrid_sources_as_context():
    sources = [
        {
            "chunk_id": "metrics",
            "page_number": 4,
            "text": "PSNR and SSIM are evaluation metrics.",
            "rrf_score": 0.03,
            "matched_by": ["dense", "bm25"],
        }
    ]
    retriever = FakeRetriever(sources)
    llm = FakeLLM()
    engine = RagEngine(retriever=retriever, llm_client=llm)

    answer = engine.answer("Which metrics are used?", top_k=2)

    assert answer.answer == "grounded answer"
    assert answer.sources[0]["chunk_id"] == sources[0]["chunk_id"]
    assert answer.sources[0]["sub_query_hits"] == ["Which metrics are used?"]
    assert retriever.calls == [("Which metrics are used?", 2)]
    assert llm.question == "Which metrics are used?"
    assert llm.context == "[metrics] Page 4: PSNR and SSIM are evaluation metrics."


def test_rag_engine_does_not_call_llm_when_retrieval_is_empty():
    retriever = FakeRetriever([])
    llm = FakeLLM()
    engine = RagEngine(retriever=retriever, llm_client=llm)

    answer = engine.answer("unknown")

    assert answer.sources == []
    assert answer.answer == REFUSAL_ANSWER
    assert answer.status == "refused"
    assert answer.reason == "no_candidates"
    assert llm.question is None


class OutcomeRetriever:
    def __init__(self, outcome):
        self.outcome = outcome

    def search_with_status(self, query, top_k=3):
        return self.outcome


def test_rag_engine_refuses_low_relevance_without_calling_llm():
    source = {
        "chunk_id": "weak",
        "page_number": 1,
        "text": "Unrelated evidence.",
        "rerank_score": 0.2,
    }
    llm = FakeLLM()
    engine = RagEngine(
        retriever=OutcomeRetriever(
            RetrievalOutcome([source], "answered", confidence=0.2)
        ),
        llm_client=llm,
        relevance_threshold=0.5,
    )

    answer = engine.answer("Which GPU scheduler is used?")

    assert answer.answer == REFUSAL_ANSWER
    assert answer.sources == []
    assert answer.status == "refused"
    assert answer.reason == "low_relevance"
    assert answer.confidence == 0.2
    assert llm.question is None


def test_rag_engine_generates_for_high_relevance_result():
    source = {
        "chunk_id": "strong",
        "page_number": 2,
        "text": "PSNR and SSIM evaluate image quality.",
        "rerank_score": 0.91,
    }
    llm = FakeLLM()
    engine = RagEngine(
        retriever=OutcomeRetriever(
            RetrievalOutcome([source], "answered", confidence=0.91)
        ),
        llm_client=llm,
        relevance_threshold=0.5,
    )

    answer = engine.answer("Which metrics are used?")

    assert answer.answer == "grounded answer"
    assert answer.status == "answered"
    assert answer.confidence == 0.91
    assert answer.sources[0]["chunk_id"] == source["chunk_id"]
    assert answer.sources[0]["sub_query_hits"] == ["Which metrics are used?"]


def test_rag_engine_generates_from_rrf_fallback_as_degraded():
    source = {
        "chunk_id": "fallback",
        "page_number": 3,
        "text": "RRF fallback evidence.",
    }
    llm = FakeLLM()
    engine = RagEngine(
        retriever=OutcomeRetriever(
            RetrievalOutcome(
                [source],
                "degraded",
                reason="reranker_unavailable",
            )
        ),
        llm_client=llm,
        relevance_threshold=0.99,
    )

    answer = engine.answer("query")

    assert answer.answer == "grounded answer"
    assert answer.status == "degraded"
    assert answer.reason == "reranker_unavailable"
    assert answer.confidence is None
