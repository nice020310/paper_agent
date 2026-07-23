"""Compare Hybrid RRF with Cross-Encoder rerank and relevance refusal."""

import sys
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings
from app.rag.hybrid_retriever import BM25Retriever, HybridRetriever, prepare_chunks
from app.rag.reranker import CrossEncoderReranker
from app.rag.vector_store import VectorStore
from examples.evaluate_hybrid_retrieval import CHUNKS, metrics


POSITIVE_QUESTIONS = [
    ("exact-parameter-code", "ZXQ-9471", {"exact-config-code"}),
    ("exact-metrics", "Which metrics use PSNR and SSIM?", {"metrics"}),
    (
        "semantic-paraphrase",
        "How does the method keep the marked picture looking like the original?",
        {"visual-quality"},
    ),
    ("storage-choice", "Why is Chroma used instead of FAISS?", {"storage"}),
    (
        "compound",
        "Why start with TF-IDF and why choose Chroma instead of FAISS?",
        {"tfidf", "storage"},
    ),
    (
        "cross-language-known-limit",
        "论文如何保持水印图像的视觉质量？",
        {"visual-quality"},
    ),
]

NEGATIVE_QUESTIONS = [
    "Which GPU scheduler is used in production?",
    "What learning rate trained the model?",
    "Which Kubernetes version runs the service?",
    "Who is the corresponding author?",
]


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return ordered[index]


def main():
    settings = get_settings()
    chunks = prepare_chunks(CHUNKS)
    dense = VectorStore(collection_name=f"rerank_eval_{uuid4().hex}")
    dense.add_items(chunks)
    hybrid = HybridRetriever(dense, BM25Retriever(chunks), len(chunks))
    reranker = CrossEncoderReranker(
        model_name=settings.reranker_model,
        max_length=settings.reranker_max_length,
        batch_size=settings.reranker_batch_size,
        cache_dir=str(settings.hf_cache_dir),
    )
    # Exclude one-time model loading from steady-state inference latency.
    _ = reranker.model

    summary = {"hybrid": [], "rerank": []}
    latencies = []
    print("case | mode | recall@3 | rr | top1 | ranked chunk ids")
    print("-" * 100)
    for case_name, question, relevant_ids in POSITIVE_QUESTIONS:
        hybrid_top3 = hybrid.search(question, top_k=3)
        candidates = hybrid.search(question, top_k=10)
        started = perf_counter()
        reranked = reranker.rerank(question, candidates, top_k=3)
        latencies.append((perf_counter() - started) * 1000)
        for mode, results in (("hybrid", hybrid_top3), ("rerank", reranked)):
            recall, rr, top_one, ranked_ids = metrics(results, relevant_ids)
            summary[mode].append((recall, rr, top_one))
            print(
                f"{case_name} | {mode} | {recall:.2f} | {rr:.2f} | "
                f"{top_one:.0f} | {ranked_ids}"
            )

    refused_positive = 0
    refused_negative = 0
    for _, question, _ in POSITIVE_QUESTIONS:
        candidates = hybrid.search(question, top_k=10)
        result = reranker.rerank(question, candidates, top_k=1)
        if not result or result[0]["rerank_score"] < settings.reranker_threshold:
            refused_positive += 1
    negative_results = []
    for question in NEGATIVE_QUESTIONS:
        candidates = hybrid.search(question, top_k=10)
        started = perf_counter()
        result = reranker.rerank(question, candidates, top_k=1)
        latencies.append((perf_counter() - started) * 1000)
        refused = (
            not result
            or result[0]["rerank_score"] < settings.reranker_threshold
        )
        negative_results.append(
            (
                question,
                result[0]["rerank_score"] if result else 0.0,
                refused,
            )
        )
        if refused:
            refused_negative += 1

    print("\naggregate | recall@3 | mrr | top1 accuracy")
    print("-" * 55)
    for mode in ("hybrid", "rerank"):
        values = summary[mode]
        print(
            f"{mode} | {mean(item[0] for item in values):.3f} | "
            f"{mean(item[1] for item in values):.3f} | "
            f"{mean(item[2] for item in values):.3f}"
        )

    total_refused = refused_positive + refused_negative
    refusal_precision = (
        refused_negative / total_refused if total_refused else 0.0
    )
    refusal_recall = refused_negative / len(NEGATIVE_QUESTIONS)
    false_answer_rate = 1.0 - refusal_recall
    print("\nrelevance gate")
    print(f"threshold={settings.reranker_threshold:.6f}")
    print(
        f"refusal_precision={refusal_precision:.3f} "
        f"refusal_recall={refusal_recall:.3f} "
        f"false_answer_rate={false_answer_rate:.3f}"
    )
    for question, score, refused in negative_results:
        print(
            f"{'refused' if refused else 'answered'} | "
            f"score={score:.6f} | {question}"
        )
    print("\nCPU rerank latency (warm model)")
    print(
        f"mean_ms={mean(latencies):.1f} median_ms={median(latencies):.1f} "
        f"p95_ms={percentile(latencies, 0.95):.1f} max_ms={max(latencies):.1f}"
    )


if __name__ == "__main__":
    main()
