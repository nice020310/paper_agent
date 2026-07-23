"""Compare dense retrieval with BM25 + dense RRF on six labeled queries."""

from statistics import mean
from uuid import uuid4

from app.rag.hybrid_retriever import (
    BM25Retriever,
    HybridRetriever,
    prepare_chunks,
)
from app.rag.vector_store import VectorStore


CHUNKS = [
    {
        "chunk_id": "model",
        "page_number": 1,
        "text": "The system uses all-MiniLM-L6-v2 to create 384-dimensional embeddings.",
    },
    {
        "chunk_id": "metrics",
        "page_number": 2,
        "text": "PSNR and SSIM are used to evaluate image quality after watermark embedding.",
    },
    {
        "chunk_id": "visual-quality",
        "page_number": 3,
        "text": "Imperceptibility means the watermarked image remains visually similar to the original image.",
    },
    {
        "chunk_id": "storage",
        "page_number": 4,
        "text": "Chroma was selected because it manages documents and metadata, while FAISS focuses on high-performance vector search.",
    },
    {
        "chunk_id": "tfidf",
        "page_number": 5,
        "text": "TF-IDF was used first to validate the MVP, then embedding retrieval was added for better semantic recall.",
    },
    {
        "chunk_id": "rerank",
        "page_number": 6,
        "text": "The current version has no reranker or relevance threshold.",
    },
    {
        "chunk_id": "exact-config-code",
        "page_number": 7,
        "text": (
            "The experiment evaluates image quality and robustness under "
            "compression, noise, cropping, rotation, and filtering. " * 12
            + "The reference configuration code is ZXQ-9471."
        ),
    },
    {
        "chunk_id": "config-decoy-1",
        "page_number": 8,
        "text": "This section lists experiment reference identifiers and configuration codes.",
    },
    {
        "chunk_id": "config-decoy-2",
        "page_number": 9,
        "text": "The appendix explains which section contains each run identifier.",
    },
    {
        "chunk_id": "config-decoy-3",
        "page_number": 10,
        "text": "Metadata records model names, version numbers, and experiment codes.",
    },
    {
        "chunk_id": "config-decoy-4",
        "page_number": 11,
        "text": "The robustness evaluation section reports configuration details.",
    },
]

QUESTIONS = [
    (
        "exact-parameter-code",
        "ZXQ-9471",
        {"exact-config-code"},
    ),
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


def metrics(results, relevant_ids):
    ranked_ids = [item["chunk_id"] for item in results]
    hits = [chunk_id for chunk_id in ranked_ids if chunk_id in relevant_ids]
    recall = len(set(hits)) / len(relevant_ids)
    reciprocal_rank = 0.0
    for rank, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in relevant_ids:
            reciprocal_rank = 1.0 / rank
            break
    top_one = float(bool(ranked_ids) and ranked_ids[0] in relevant_ids)
    return recall, reciprocal_rank, top_one, ranked_ids


def main():
    chunks = prepare_chunks(CHUNKS)
    dense = VectorStore(collection_name=f"retrieval_eval_{uuid4().hex}")
    dense.add_items(chunks)
    sparse = BM25Retriever(chunks)
    hybrid = HybridRetriever(dense, sparse, corpus_size=len(chunks))

    summary = {"dense": [], "hybrid": []}
    print("case | mode | recall@3 | mrr | top1 | ranked chunk ids")
    print("-" * 100)

    for case_name, question, relevant_ids in QUESTIONS:
        for mode, retriever in (("dense", dense), ("hybrid", hybrid)):
            result = retriever.search(question, top_k=3)
            recall, reciprocal_rank, top_one, ranked_ids = metrics(
                result,
                relevant_ids,
            )
            summary[mode].append((recall, reciprocal_rank, top_one))
            displayed_ids = ranked_ids
            if mode == "hybrid":
                displayed_ids = [
                    f"{item['chunk_id']}[{'+'.join(item['matched_by'])}]"
                    for item in result
                ]
            print(
                f"{case_name} | {mode} | {recall:.2f} | "
                f"{reciprocal_rank:.2f} | {top_one:.0f} | {displayed_ids}"
            )

    print("\naggregate | recall@3 | mrr | top1 accuracy")
    print("-" * 55)
    for mode in ("dense", "hybrid"):
        values = summary[mode]
        print(
            f"{mode} | {mean(item[0] for item in values):.3f} | "
            f"{mean(item[1] for item in values):.3f} | "
            f"{mean(item[2] for item in values):.3f}"
        )


if __name__ == "__main__":
    main()
