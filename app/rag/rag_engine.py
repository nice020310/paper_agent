from dataclasses import dataclass, field
from typing import List, Optional

from app.core.config import get_settings
from app.llm.deepseek_client import DeepSeekClient
from app.rag.hybrid_retriever import BM25Retriever, HybridRetriever, prepare_chunks
from app.rag.reranker import CrossEncoderReranker, RerankingRetriever
from app.rag.vector_store import VectorStore
from app.tools.paper_tools import build_default_tool_registry
from app.agents.bounded_agent import LLMAgentPlanner
from app.workflow.paper_qa_workflow import (
    LLMQueryAnalyzer,
    PaperQAWorkflow,
    REFUSAL_ANSWER,
)


@dataclass
class RagAnswer:
    answer: str
    sources: List[dict]
    status: str = "answered"
    confidence: Optional[float] = None
    reason: Optional[str] = None
    request_id: Optional[str] = None
    task_type: str = "paper_qa"
    sub_queries: List[str] = field(default_factory=list)
    coverage: float = 0.0
    missing_sub_questions: List[str] = field(default_factory=list)
    selected_tool: Optional[str] = None
    tool_calls: List[dict] = field(default_factory=list)
    tool_results: List[dict] = field(default_factory=list)
    report_path: Optional[str] = None
    agent_status: Optional[str] = None
    agent_round: int = 0
    agent_tool_call_count: int = 0
    agent_observations: List[dict] = field(default_factory=list)
    agent_steps: List[dict] = field(default_factory=list)
    trace: List[dict] = field(default_factory=list)


class RagEngine:
    """Build paper retrieval dependencies and run the explicit QA workflow."""

    def __init__(
        self,
        chunks=None,
        collection_name: str = "paper_chunks",
        retriever=None,
        llm_client=None,
        relevance_threshold: Optional[float] = None,
        query_analyzer=None,
        tool_registry=None,
        agent_planner=None,
    ):
        self.vector_store = None
        self.keyword_retriever = None
        settings = get_settings()

        if retriever is None:
            if chunks is None:
                raise ValueError("chunks are required when retriever is not provided")
            prepared_chunks = prepare_chunks(chunks)
            self.vector_store = VectorStore(collection_name=collection_name)
            self.vector_store.add_items(prepared_chunks)
            self.keyword_retriever = BM25Retriever(prepared_chunks)
            hybrid_retriever = HybridRetriever(
                dense_retriever=self.vector_store,
                sparse_retriever=self.keyword_retriever,
                corpus_size=len(prepared_chunks),
            )
            self.retriever = RerankingRetriever(
                base_retriever=hybrid_retriever,
                reranker=CrossEncoderReranker(
                    model_name=settings.reranker_model,
                    max_length=settings.reranker_max_length,
                    batch_size=settings.reranker_batch_size,
                    cache_dir=str(settings.hf_cache_dir),
                ),
                candidate_k=settings.reranker_candidate_k,
                timeout_seconds=settings.reranker_timeout_seconds,
            )
        else:
            self.retriever = retriever

        self.llm_client = llm_client or DeepSeekClient()
        self.relevance_threshold = (
            settings.reranker_threshold
            if relevance_threshold is None
            else relevance_threshold
        )
        analyzer = query_analyzer or LLMQueryAnalyzer(self.llm_client)
        registry = tool_registry or build_default_tool_registry(
            self.llm_client,
            settings.report_dir,
        )
        self.workflow = PaperQAWorkflow(
            retriever=self.retriever,
            llm_client=self.llm_client,
            relevance_threshold=self.relevance_threshold,
            analyzer=analyzer,
            tool_registry=registry,
            agent_planner=agent_planner or LLMAgentPlanner(self.llm_client),
        )

    def answer(self, question: str, top_k: int = 3) -> RagAnswer:
        state = self.workflow.run(question, top_k=top_k)
        return RagAnswer(
            answer=state.answer,
            sources=state.sources,
            status=state.status,
            confidence=state.confidence,
            reason=state.reason,
            request_id=state.request_id,
            task_type=state.task_type,
            sub_queries=state.sub_queries,
            coverage=state.coverage,
            missing_sub_questions=state.missing_sub_questions,
            selected_tool=state.selected_tool,
            tool_calls=state.tool_calls,
            tool_results=state.tool_results,
            report_path=state.report_path,
            agent_status=state.agent_status,
            agent_round=state.agent_round,
            agent_tool_call_count=state.agent_tool_call_count,
            agent_observations=state.agent_observations,
            agent_steps=state.agent_steps,
            trace=state.trace,
        )

    @staticmethod
    def build_context(sources):
        return "\n\n".join(
            f"Page {source['page_number']}: {source['text']}"
            for source in sources
            if source.get("page_number") is not None
            and source.get("text") is not None
        )

    @staticmethod
    def format_page_numbers(sources):
        pages = sorted(
            {
                source["page_number"]
                for source in sources
                if source.get("page_number") is not None
            }
        )
        if not pages:
            return "unknown pages"
        if len(pages) == 1:
            return f"page {pages[0]}"
        return "pages " + ", ".join(str(page) for page in pages)
