import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import torch
from sentence_transformers import CrossEncoder


LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_EXECUTOR = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="cross-encoder-reranker",
)


@lru_cache(maxsize=2)
def load_cross_encoder(
    model_name: str,
    max_length: int,
    cache_dir: str,
) -> CrossEncoder:
    """Load one shared CPU model instead of one copy per uploaded paper."""
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    return CrossEncoder(
        model_name,
        max_length=max_length,
        device="cpu",
        cache_dir=cache_dir,
    )


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        max_length: int = 512,
        batch_size: int = 8,
        cache_dir: str = "app/storage/models",
        model=None,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self._model = model

    @property
    def model(self):
        if self._model is None:
            self._model = load_cross_encoder(
                self.model_name,
                self.max_length,
                self.cache_dir,
            )
        return self._model

    def rerank(self, query: str, candidates: List[Dict], top_k: int) -> List[Dict]:
        if not query or not candidates or top_k <= 0:
            return []

        pairs = [(query, candidate["text"]) for candidate in candidates]
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            activation_fct=torch.nn.Sigmoid(),
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        scored = [
            {**candidate, "rerank_score": float(score)}
            for candidate, score in zip(candidates, scores)
        ]
        # Stable sorting preserves the RRF order when two scores tie.
        scored.sort(key=lambda item: -item["rerank_score"])
        for rank, candidate in enumerate(scored, start=1):
            candidate["rerank_rank"] = rank
        return scored[: min(top_k, len(scored))]


@dataclass
class RetrievalOutcome:
    sources: List[Dict]
    status: str
    confidence: Optional[float] = None
    reason: Optional[str] = None


class RerankingRetriever:
    def __init__(
        self,
        base_retriever,
        reranker,
        candidate_k: int = 10,
        timeout_seconds: float = 15.0,
        executor=None,
    ):
        self.base_retriever = base_retriever
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.timeout_seconds = timeout_seconds
        self._executor = executor or RERANK_EXECUTOR

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        return self.search_with_status(query, top_k=top_k).sources

    def search_with_status(self, query: str, top_k: int = 3) -> RetrievalOutcome:
        if not query or top_k <= 0:
            return RetrievalOutcome([], "refused", 0.0, "no_candidates")

        requested_candidates = max(self.candidate_k, top_k * 3)
        candidates = self.base_retriever.search(query, top_k=requested_candidates)
        if not candidates:
            return RetrievalOutcome([], "refused", 0.0, "no_candidates")

        future = self._executor.submit(
            self.reranker.rerank,
            query,
            candidates,
            top_k,
        )
        try:
            reranked = future.result(timeout=self.timeout_seconds)
        except FutureTimeoutError:
            future.cancel()
            LOGGER.warning(
                "reranker exceeded %.2fs; falling back to RRF",
                self.timeout_seconds,
            )
            return self._fallback(candidates, top_k)
        except Exception as exc:
            LOGGER.warning("reranker failed; falling back to RRF: %s", exc)
            return self._fallback(candidates, top_k)

        if not reranked:
            return RetrievalOutcome([], "refused", 0.0, "no_candidates")
        return RetrievalOutcome(
            sources=reranked,
            status="answered",
            confidence=reranked[0]["rerank_score"],
        )

    @staticmethod
    def _fallback(candidates: List[Dict], top_k: int) -> RetrievalOutcome:
        return RetrievalOutcome(
            sources=candidates[: min(top_k, len(candidates))],
            status="degraded",
            confidence=None,
            reason="reranker_unavailable",
        )
