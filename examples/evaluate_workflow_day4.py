"""Compare one compound query with per-sub-query Workflow retrieval."""

import sys
from pathlib import Path
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings
from app.rag.hybrid_retriever import BM25Retriever, HybridRetriever, prepare_chunks
from app.rag.reranker import CrossEncoderReranker, RerankingRetriever
from app.rag.vector_store import VectorStore
from app.workflow.paper_qa_workflow import PaperQAWorkflow, QueryAnalysis
from examples.evaluate_hybrid_retrieval import CHUNKS


COMPOUND_QUERY = (
    "Why choose Chroma, and what disadvantage does TF-IDF have compared "
    "with embedding retrieval?"
)
SUB_QUERIES = [
    "Why choose Chroma instead of FAISS?",
    "What disadvantage does TF-IDF have compared with embedding retrieval?",
]
EXPECTED_CHUNKS = {
    SUB_QUERIES[0]: "storage",
    SUB_QUERIES[1]: "tfidf",
}


class FixedAnalyzer:
    def analyze(self, question):
        return QueryAnalysis(
            normalized_query=question,
            task_type="compound_paper_qa",
            sub_queries=SUB_QUERIES,
        )


class EvidenceOracleGenerator:
    """Emit a part only when the labeled evidence was actually retrieved."""

    def generate_answer_parts(self, question, subquery_results):
        parts = []
        for result in subquery_results:
            expected_id = EXPECTED_CHUNKS[result.sub_query]
            retrieved_ids = {
                source["chunk_id"] for source in result.sources
            }
            if expected_id in retrieved_ids:
                parts.append(
                    {
                        "sub_query": result.sub_query,
                        "answer": f"Labeled evidence found in {expected_id}.",
                        "citation_chunk_ids": [expected_id],
                    }
                )
        return parts


def main():
    settings = get_settings()
    chunks = prepare_chunks(CHUNKS)
    dense = VectorStore(collection_name=f"workflow_eval_{uuid4().hex}")
    dense.add_items(chunks)
    hybrid = HybridRetriever(dense, BM25Retriever(chunks), len(chunks))
    retriever = RerankingRetriever(
        base_retriever=hybrid,
        reranker=CrossEncoderReranker(
            model_name=settings.reranker_model,
            max_length=settings.reranker_max_length,
            batch_size=settings.reranker_batch_size,
            cache_dir=str(settings.hf_cache_dir),
        ),
        candidate_k=settings.reranker_candidate_k,
        timeout_seconds=settings.reranker_timeout_seconds,
    )

    baseline = retriever.search_with_status(COMPOUND_QUERY, top_k=1)
    baseline_ids = {source["chunk_id"] for source in baseline.sources}
    relevant_ids = set(EXPECTED_CHUNKS.values())
    baseline_recall = len(baseline_ids & relevant_ids) / len(relevant_ids)

    workflow = PaperQAWorkflow(
        retriever=retriever,
        llm_client=EvidenceOracleGenerator(),
        relevance_threshold=settings.reranker_threshold,
        analyzer=FixedAnalyzer(),
    )
    state = workflow.run(COMPOUND_QUERY, top_k=1)

    print("Day 4 compound-query evaluation")
    print("-" * 60)
    print(f"baseline_top1={sorted(baseline_ids)}")
    print(f"baseline_recall={baseline_recall:.3f}")
    for result in state.subquery_results:
        ids = [source["chunk_id"] for source in result.sources]
        print(f"sub_query={result.sub_query}")
        print(f"retrieved={ids} expected={EXPECTED_CHUNKS[result.sub_query]}")
    print(f"workflow_status={state.status}")
    print(f"workflow_coverage={state.coverage:.3f}")
    print(f"missing_sub_questions={state.missing_sub_questions}")


if __name__ == "__main__":
    main()
