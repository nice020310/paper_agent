import logging
import re
from typing import Dict, Iterable, List, Optional

from rank_bm25 import BM25Okapi


LOGGER = logging.getLogger(__name__)
TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+(?:[-_.][a-z0-9]+)*|[\u4e00-\u9fff]",
    re.IGNORECASE,
)


def tokenize(text: str) -> List[str]:
    """Tokenize English technical terms and provide a Chinese char fallback."""
    return TOKEN_PATTERN.findall((text or "").lower())


def prepare_chunks(items: Iterable[Dict]) -> List[Dict]:
    """Copy chunks and attach stable IDs shared by sparse and dense retrieval."""
    prepared = []
    for index, item in enumerate(items):
        page_number = item["page_number"]
        prepared.append(
            {
                **item,
                "chunk_id": item.get(
                    "chunk_id",
                    f"chunk_{page_number}_{index}",
                ),
            }
        )
    return prepared


class BM25Retriever:
    def __init__(self, chunks: Iterable[Dict]):
        self.chunks = prepare_chunks(chunks)
        tokenized_corpus = [tokenize(item["text"]) for item in self.chunks]
        self.index = (
            BM25Okapi(tokenized_corpus)
            if tokenized_corpus and any(tokenized_corpus)
            else None
        )

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        if not query or top_k <= 0 or self.index is None:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(self.chunks)),
            key=lambda index: (-float(scores[index]), index),
        )

        results = []
        for index in ranked_indices:
            score = float(scores[index])
            if score <= 0:
                continue
            chunk = self.chunks[index]
            results.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "page_number": chunk["page_number"],
                    "text": chunk["text"],
                    "retriever": "bm25",
                    "rank": len(results) + 1,
                    "raw_score": score,
                    "bm25_score": score,
                }
            )
            if len(results) >= min(top_k, len(self.chunks)):
                break
        return results


class HybridRetriever:
    def __init__(
        self,
        dense_retriever,
        sparse_retriever,
        corpus_size: int,
        rrf_k: int = 60,
    ):
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.corpus_size = corpus_size
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        if not query or top_k <= 0 or self.corpus_size <= 0:
            return []

        # RRF needs a wider recall pool so complementary routes can overlap.
        route_top_k = min(self.corpus_size, max(10, top_k * 3))
        dense_results = self._safe_search(
            self.dense_retriever,
            query,
            route_top_k,
            "dense",
        )
        sparse_results = self._safe_search(
            self.sparse_retriever,
            query,
            route_top_k,
            "bm25",
        )

        fused = self._rrf_fuse(dense_results, sparse_results)
        return fused[: min(top_k, self.corpus_size)]

    @staticmethod
    def _safe_search(retriever, query: str, top_k: int, name: str) -> List[Dict]:
        try:
            return retriever.search(query, top_k=top_k)
        except Exception as exc:
            LOGGER.warning("%s retrieval failed: %s", name, exc)
            return []

    def _rrf_fuse(
        self,
        dense_results: List[Dict],
        sparse_results: List[Dict],
    ) -> List[Dict]:
        candidates: Dict[str, Dict] = {}

        for route_name, results in (
            ("dense", dense_results),
            ("bm25", sparse_results),
        ):
            for fallback_rank, result in enumerate(results, start=1):
                chunk_id = result["chunk_id"]
                rank = int(result.get("rank", fallback_rank))
                candidate = candidates.setdefault(
                    chunk_id,
                    {
                        "chunk_id": chunk_id,
                        "page_number": result["page_number"],
                        "text": result["text"],
                        "rrf_score": 0.0,
                        "dense_rank": None,
                        "bm25_rank": None,
                        "dense_distance": None,
                        "bm25_score": None,
                        "matched_by": [],
                    },
                )
                candidate["rrf_score"] += 1.0 / (self.rrf_k + rank)
                candidate[f"{route_name}_rank"] = rank
                if route_name not in candidate["matched_by"]:
                    candidate["matched_by"].append(route_name)
                if route_name == "dense":
                    candidate["dense_distance"] = result.get(
                        "dense_distance",
                        result.get("raw_score"),
                    )
                else:
                    candidate["bm25_score"] = result.get(
                        "bm25_score",
                        result.get("raw_score"),
                    )

        ranked = sorted(
            candidates.values(),
            key=lambda item: (
                -item["rrf_score"],
                min(
                    rank
                    for rank in (item["dense_rank"], item["bm25_rank"])
                    if rank is not None
                ),
                item["chunk_id"],
            ),
        )
        for hybrid_rank, candidate in enumerate(ranked, start=1):
            candidate["hybrid_rank"] = hybrid_rank
        return ranked
