import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from uuid import uuid4

from app.agents.bounded_agent import BoundedPaperAgentNode


REFUSAL_ANSWER = "当前论文中没有足够相关证据，暂不生成回答。"


@dataclass
class QueryAnalysis:
    normalized_query: str
    task_type: str
    sub_queries: List[str]
    filters: Dict = field(default_factory=dict)


@dataclass
class SubqueryResult:
    sub_query: str
    sources: List[Dict]
    status: str
    confidence: Optional[float] = None
    reason: Optional[str] = None


@dataclass
class AnswerPart:
    sub_query: str
    answer: str
    citation_chunk_ids: List[str]


@dataclass
class WorkflowState:
    request_id: str
    question: str
    top_k: int
    normalized_query: str = ""
    task_type: str = "paper_qa"
    sub_queries: List[str] = field(default_factory=list)
    filters: Dict = field(default_factory=dict)
    subquery_results: List[SubqueryResult] = field(default_factory=list)
    sources: List[Dict] = field(default_factory=list)
    answer_parts: List[AnswerPart] = field(default_factory=list)
    answer: str = ""
    coverage: float = 0.0
    missing_sub_questions: List[str] = field(default_factory=list)
    status: str = "refused"
    confidence: Optional[float] = None
    reason: Optional[str] = None
    selected_tool: Optional[str] = None
    tool_calls: List[Dict] = field(default_factory=list)
    tool_results: List[Dict] = field(default_factory=list)
    report_path: Optional[str] = None
    agent_goal: str = ""
    agent_status: Optional[str] = None
    agent_round: int = 0
    agent_tool_call_count: int = 0
    agent_observations: List[Dict] = field(default_factory=list)
    agent_steps: List[Dict] = field(default_factory=list)
    pending_post_verify_tool: Optional[str] = None
    agent_deadline: Optional[float] = None
    agent_tool_outputs: List[Dict] = field(default_factory=list, repr=False)
    trace: List[Dict] = field(default_factory=list)


class QueryAnalyzerNode:
    def __init__(self, analyzer=None):
        self.analyzer = analyzer

    def run(self, state: WorkflowState) -> None:
        try:
            if self.analyzer is None:
                raise RuntimeError("no analyzer configured")
            raw_analysis = self.analyzer.analyze(state.question)
            analysis = self._normalize(raw_analysis, state.question)
        except Exception:
            analysis = QueryAnalysis(
                normalized_query=state.question.strip(),
                task_type="paper_qa",
                sub_queries=[state.question.strip()],
                filters={},
            )
            state.reason = "analyzer_fallback"

        state.normalized_query = analysis.normalized_query
        state.task_type = analysis.task_type
        state.sub_queries = analysis.sub_queries
        state.filters = analysis.filters

    @staticmethod
    def _normalize(raw_analysis, original_question: str) -> QueryAnalysis:
        if isinstance(raw_analysis, QueryAnalysis):
            analysis = raw_analysis
        else:
            analysis = QueryAnalysis(
                normalized_query=str(
                    raw_analysis.get("normalized_query") or original_question
                ).strip(),
                task_type=str(raw_analysis.get("task_type") or "paper_qa"),
                sub_queries=[
                    str(query).strip()
                    for query in raw_analysis.get("sub_queries", [])
                    if str(query).strip()
                ],
                filters=dict(raw_analysis.get("filters") or {}),
            )
        if not analysis.sub_queries:
            analysis.sub_queries = [analysis.normalized_query or original_question]
        return analysis


class LLMQueryAnalyzer:
    def __init__(self, llm_client):
        self.llm_client = llm_client

    def analyze(self, question: str):
        return self.llm_client.analyze_query(question)


class ToolRouterNode:
    TOOL_BY_TASK_TYPE = {
        "paper_summary": "summarize_paper",
        "metric_extraction": "extract_metrics",
        "report_generation": "generate_report",
    }

    def run(self, state: WorkflowState) -> None:
        state.selected_tool = self.TOOL_BY_TASK_TYPE.get(state.task_type)


class RetrieveNode:
    def __init__(self, retriever, relevance_threshold: float):
        self.retriever = retriever
        self.relevance_threshold = relevance_threshold

    def run(self, state: WorkflowState) -> None:
        state.subquery_results = [
            self._retrieve(sub_query, state.top_k)
            for sub_query in state.sub_queries
        ]

    def _retrieve(self, sub_query: str, top_k: int) -> SubqueryResult:
        try:
            if hasattr(self.retriever, "search_with_status"):
                outcome = self.retriever.search_with_status(
                    sub_query,
                    top_k=top_k,
                )
                sources = outcome.sources
                status = outcome.status
                confidence = outcome.confidence
                reason = outcome.reason
            else:
                sources = self.retriever.search(sub_query, top_k=top_k)
                status = "answered" if sources else "refused"
                confidence = (
                    sources[0].get("rerank_score") if sources else 0.0
                )
                reason = None if sources else "no_candidates"
        except Exception:
            return SubqueryResult(
                sub_query=sub_query,
                sources=[],
                status="refused",
                confidence=0.0,
                reason="retrieval_error",
            )

        if not sources:
            return SubqueryResult(
                sub_query=sub_query,
                sources=[],
                status="refused",
                confidence=0.0,
                reason=reason or "no_candidates",
            )
        if (
            status != "degraded"
            and confidence is not None
            and confidence < self.relevance_threshold
        ):
            return SubqueryResult(
                sub_query=sub_query,
                sources=[],
                status="refused",
                confidence=confidence,
                reason="low_relevance",
            )
        return SubqueryResult(
            sub_query=sub_query,
            sources=sources,
            status=status,
            confidence=confidence,
            reason=reason,
        )


class MergeNode:
    def run(self, state: WorkflowState) -> None:
        merged: Dict[str, Dict] = {}
        for result in state.subquery_results:
            for source in result.sources:
                chunk_id = source["chunk_id"]
                if chunk_id not in merged:
                    merged[chunk_id] = {
                        **source,
                        "sub_query_hits": [result.sub_query],
                    }
                elif result.sub_query not in merged[chunk_id]["sub_query_hits"]:
                    merged[chunk_id]["sub_query_hits"].append(result.sub_query)
        state.sources = list(merged.values())


class ToolExecutionNode:
    PRE_VERIFY_TOOLS = {"summarize_paper", "extract_metrics"}

    def __init__(self, registry=None):
        self.registry = registry

    def run_pre_verify(self, state: WorkflowState):
        if state.selected_tool not in self.PRE_VERIFY_TOOLS:
            return None
        execution = self._execute(
            state,
            stage="pre_verify",
            payload={"question": state.question, "sources": state.sources},
        )
        if execution is None or execution.status != "succeeded":
            return False
        try:
            if state.selected_tool == "summarize_paper":
                state.answer_parts = self._summary_answer_parts(
                    state,
                    execution.output,
                )
            else:
                state.answer_parts = self._metric_answer_parts(
                    state,
                    execution.output,
                )
        except (KeyError, TypeError, ValueError):
            self._mark_invalid_output(state, execution.call_id)
            state.answer_parts = []
            return False
        if not state.answer_parts:
            self._mark_invalid_output(state, execution.call_id)
            return False
        return True

    def run_post_verify(self, state: WorkflowState):
        if state.selected_tool != "generate_report" or not state.answer_parts:
            return None
        execution = self._execute(
            state,
            stage="post_verify",
            payload={
                "question": state.question,
                "answer_parts": [
                    {
                        "sub_query": part.sub_query,
                        "answer": part.answer,
                        "citation_chunk_ids": part.citation_chunk_ids,
                    }
                    for part in state.answer_parts
                ],
                "sources": state.sources,
            },
        )
        if execution is None or execution.status != "succeeded":
            if state.coverage == 1.0:
                state.status = "degraded"
                state.reason = "report_generation_failed"
            return execution
        state.report_path = execution.output["report_path"]
        return execution

    @classmethod
    def answer_parts_from_output(
        cls,
        state: WorkflowState,
        tool_name: str,
        output: Dict,
    ) -> List[AnswerPart]:
        if tool_name == "summarize_paper":
            return cls._summary_answer_parts(state, output)
        if tool_name == "extract_metrics":
            return cls._metric_answer_parts(state, output)
        return []

    def _execute(self, state: WorkflowState, stage: str, payload: Dict):
        if self.registry is None:
            call_id = uuid4().hex
            state.tool_calls.append(
                {
                    "call_id": call_id,
                    "tool_name": state.selected_tool,
                    "stage": stage,
                    "status": "failed",
                    "latency_ms": 0.0,
                    "error_code": "tool_registry_unavailable",
                }
            )
            state.tool_results.append(
                {
                    "call_id": call_id,
                    "tool_name": state.selected_tool,
                    "status": "failed",
                    "output": None,
                    "error_code": "tool_registry_unavailable",
                }
            )
            return None
        execution = self.registry.execute(state.selected_tool, payload, stage)
        state.tool_calls.append(execution.call_record())
        state.tool_results.append(execution.result_record())
        return execution

    @staticmethod
    def _summary_answer_parts(state: WorkflowState, output: Dict):
        sections = output["sections"]
        if not isinstance(sections, list):
            raise ValueError("sections must be a list")
        lines = []
        citations = []
        for section in sections:
            name = str(section["name"]).strip()
            content = str(section["content"]).strip()
            section_citations = section.get("citation_chunk_ids", [])
            if not name or not content or not isinstance(section_citations, list):
                continue
            lines.append(f"{name}: {content}")
            citations.extend(str(item) for item in section_citations)
        if not lines:
            return []
        return [
            AnswerPart(
                sub_query=ToolExecutionNode._single_sub_query(state),
                answer="\n".join(lines),
                citation_chunk_ids=list(dict.fromkeys(citations)),
            )
        ]

    @staticmethod
    def _metric_answer_parts(state: WorkflowState, output: Dict):
        metrics = output["metrics"]
        if not isinstance(metrics, list):
            raise ValueError("metrics must be a list")
        lines = []
        citations = []
        for metric in metrics:
            name = str(metric.get("name") or "").strip()
            if not name:
                continue
            value = metric.get("value")
            dataset = metric.get("dataset")
            baseline = metric.get("baseline")
            metric_citations = metric.get("citation_chunk_ids", [])
            if not isinstance(metric_citations, list):
                continue
            lines.append(
                f"{name}: value={value}; dataset={dataset}; baseline={baseline}"
            )
            citations.extend(str(item) for item in metric_citations)
        if not lines:
            return []
        return [
            AnswerPart(
                sub_query=ToolExecutionNode._single_sub_query(state),
                answer="\n".join(lines),
                citation_chunk_ids=list(dict.fromkeys(citations)),
            )
        ]

    @staticmethod
    def _single_sub_query(state: WorkflowState) -> str:
        if len(state.sub_queries) != 1:
            raise ValueError("tool tasks require exactly one sub-query")
        return state.sub_queries[0]

    @staticmethod
    def _mark_invalid_output(state: WorkflowState, call_id: str) -> None:
        for record in state.tool_calls:
            if record["call_id"] == call_id:
                record["status"] = "failed"
                record["error_code"] = "invalid_tool_output"
        for record in state.tool_results:
            if record["call_id"] == call_id:
                record["status"] = "failed"
                record["output"] = None
                record["error_code"] = "invalid_tool_output"


class GenerationError(RuntimeError):
    pass


class GenerateNode:
    def __init__(self, llm_client, max_attempts: int = 2):
        self.llm_client = llm_client
        self.max_attempts = max_attempts

    def run(self, state: WorkflowState) -> None:
        supported = [
            result for result in state.subquery_results if result.sources
        ]
        if not supported:
            return

        last_error = None
        for _ in range(self.max_attempts):
            try:
                state.answer_parts = self._generate(state, supported)
                return
            except Exception as exc:
                last_error = exc
        raise GenerationError("structured answer generation failed") from last_error

    def _generate(
        self,
        state: WorkflowState,
        supported: List[SubqueryResult],
    ) -> List[AnswerPart]:
        if hasattr(self.llm_client, "generate_answer_parts"):
            raw_parts = self.llm_client.generate_answer_parts(
                question=state.question,
                subquery_results=supported,
            )
            return self._normalize_parts(raw_parts)

        parts = []
        for result in supported:
            context = self._build_context(result.sources)
            answer = self.llm_client.generate_answer(
                question=result.sub_query,
                context=context,
            )
            parts.append(
                AnswerPart(
                    sub_query=result.sub_query,
                    answer=answer,
                    citation_chunk_ids=[
                        source["chunk_id"] for source in result.sources
                    ],
                )
            )
        return parts

    @staticmethod
    def _normalize_parts(raw_parts) -> List[AnswerPart]:
        if isinstance(raw_parts, str):
            raw_parts = json.loads(raw_parts)
        if isinstance(raw_parts, dict):
            raw_parts = raw_parts.get("answer_parts", [])
        if not isinstance(raw_parts, list):
            raise ValueError("answer_parts must be a list")

        parts = []
        for raw_part in raw_parts:
            if isinstance(raw_part, AnswerPart):
                parts.append(raw_part)
                continue
            parts.append(
                AnswerPart(
                    sub_query=str(raw_part["sub_query"]).strip(),
                    answer=str(raw_part["answer"]).strip(),
                    citation_chunk_ids=[
                        str(chunk_id)
                        for chunk_id in raw_part.get("citation_chunk_ids", [])
                    ],
                )
            )
        if not parts:
            raise ValueError("answer_parts cannot be empty")
        return parts

    @staticmethod
    def _build_context(sources: List[Dict]) -> str:
        return "\n\n".join(
            f"[{source['chunk_id']}] Page {source.get('page_number')}: "
            f"{source.get('text', '')}"
            for source in sources
        )


class VerifyNode:
    def run(self, state: WorkflowState) -> None:
        allowed_ids = {
            result.sub_query: {
                source["chunk_id"] for source in result.sources
            }
            for result in state.subquery_results
        }
        valid_parts = []
        answered_subqueries = set()
        for part in state.answer_parts:
            if part.sub_query not in allowed_ids or not part.answer:
                continue
            valid_citations = list(
                dict.fromkeys(
                    chunk_id
                    for chunk_id in part.citation_chunk_ids
                    if chunk_id in allowed_ids[part.sub_query]
                )
            )
            if not valid_citations or part.sub_query in answered_subqueries:
                continue
            valid_parts.append(
                AnswerPart(
                    sub_query=part.sub_query,
                    answer=part.answer,
                    citation_chunk_ids=valid_citations,
                )
            )
            answered_subqueries.add(part.sub_query)

        state.answer_parts = valid_parts
        state.missing_sub_questions = [
            sub_query
            for sub_query in state.sub_queries
            if sub_query not in answered_subqueries
        ]
        state.coverage = (
            len(answered_subqueries) / len(state.sub_queries)
            if state.sub_queries
            else 0.0
        )
        confidences = [
            result.confidence
            for result in state.subquery_results
            if result.sub_query in answered_subqueries
            and result.confidence is not None
        ]
        if confidences:
            state.confidence = min(confidences)
        else:
            attempted_confidences = [
                result.confidence
                for result in state.subquery_results
                if result.confidence is not None
            ]
            state.confidence = (
                max(attempted_confidences) if attempted_confidences else None
            )

        if state.coverage == 0:
            state.status = "refused"
            reasons = [
                result.reason
                for result in state.subquery_results
                if result.reason
            ]
            state.reason = (
                reasons[0]
                if reasons and len(set(reasons)) == 1
                else "no_supported_answers"
            )
        elif state.coverage < 1:
            state.status = "partial"
            state.reason = "partial_evidence"
        elif any(
            result.status == "degraded" for result in state.subquery_results
        ):
            state.status = "degraded"
            state.reason = "reranker_unavailable"
        else:
            state.status = "answered"
            state.reason = None


class FormatNode:
    def run(self, state: WorkflowState) -> None:
        if not state.answer_parts:
            state.answer = REFUSAL_ANSWER
            state.sources = []
            return

        if len(state.sub_queries) == 1 and len(state.answer_parts) == 1:
            state.answer = state.answer_parts[0].answer
        else:
            sections = []
            for index, part in enumerate(state.answer_parts, start=1):
                citations = ", ".join(part.citation_chunk_ids)
                sections.append(
                    f"{index}. {part.sub_query}\n{part.answer}\n"
                    f"来源: {citations}"
                )
            if state.missing_sub_questions:
                missing = "；".join(state.missing_sub_questions)
                sections.append(f"未回答：{missing}。当前论文证据不足。")
            state.answer = "\n\n".join(sections)

        cited_ids = {
            chunk_id
            for part in state.answer_parts
            for chunk_id in part.citation_chunk_ids
        }
        state.sources = [
            source for source in state.sources if source["chunk_id"] in cited_ids
        ]


class PaperQAWorkflow:
    def __init__(
        self,
        retriever,
        llm_client,
        relevance_threshold: float,
        analyzer=None,
        tool_registry=None,
        agent_planner=None,
        agent_max_tool_calls: int = 3,
        agent_max_planner_rounds: int = 5,
        agent_deadline_seconds: float = 20.0,
    ):
        self.query_analyzer = QueryAnalyzerNode(analyzer=analyzer)
        self.tool_router = ToolRouterNode()
        self.retrieve_node = RetrieveNode(retriever, relevance_threshold)
        self.merge_node = MergeNode()
        self.tool_executor = ToolExecutionNode(tool_registry)
        self.agent_node = (
            BoundedPaperAgentNode(
                planner=agent_planner,
                registry=tool_registry,
                max_tool_calls=agent_max_tool_calls,
                max_planner_rounds=agent_max_planner_rounds,
                deadline_seconds=agent_deadline_seconds,
            )
            if agent_planner is not None
            else None
        )
        self.generate_node = GenerateNode(llm_client)
        self.verify_node = VerifyNode()
        self.format_node = FormatNode()

    def run(self, question: str, top_k: int = 3) -> WorkflowState:
        state = WorkflowState(
            request_id=uuid4().hex,
            question=question,
            top_k=top_k,
        )
        self._run_traced(
            state,
            "QueryAnalyzer",
            lambda: self.query_analyzer.run(state),
            input_count=1,
            output_count=lambda: len(state.sub_queries),
            details=lambda _result: {
                "status": (
                    "degraded"
                    if state.reason == "analyzer_fallback"
                    else "succeeded"
                ),
                "fallback": state.reason == "analyzer_fallback",
                "error_code": (
                    "analyzer_fallback"
                    if state.reason == "analyzer_fallback"
                    else None
                ),
            },
        )
        self._run_traced(
            state,
            "ToolRouter",
            lambda: self.tool_router.run(state),
            input_count=1,
            output_count=lambda: 1 if state.selected_tool else 0,
        )
        self._run_traced(
            state,
            "Retrieve",
            lambda: self.retrieve_node.run(state),
            input_count=len(state.sub_queries),
            output_count=lambda: sum(
                len(result.sources) for result in state.subquery_results
            ),
            details=lambda _result: self._retrieval_trace_details(state),
        )
        self._run_traced(
            state,
            "Merge",
            lambda: self.merge_node.run(state),
            input_count=sum(
                len(result.sources) for result in state.subquery_results
            ),
            output_count=lambda: len(state.sources),
        )
        agent_mode = (
            state.task_type == "agent_research_report"
            and self.agent_node is not None
        )
        pre_tool_status = None
        if agent_mode:
            self._run_traced(
                state,
                "BoundedAgent",
                lambda: self.agent_node.run(state),
                input_count=len(state.sources),
                output_count=lambda: len(state.agent_observations),
                details=lambda _result: {
                    "status": state.agent_status or "failed",
                    "fallback": state.agent_status == "degraded",
                    "error_code": (
                        state.reason
                        if state.agent_status in {"degraded", "refused"}
                        else None
                    ),
                },
            )
            self._apply_agent_outputs(state)
        else:
            pre_tool_status = self._run_traced(
                state,
                "PreVerifyTool",
                lambda: self.tool_executor.run_pre_verify(state),
                input_count=len(state.sources),
                output_count=lambda: len(state.answer_parts),
                details=lambda result: {
                    "status": "failed" if result is False else "succeeded",
                    "fallback": result is False,
                    "error_code": (
                        f"{state.selected_tool}_unavailable"
                        if result is False
                        else None
                    ),
                },
            )
        agent_reason = state.reason if agent_mode else None

        should_generate = (
            pre_tool_status is not True
            if not agent_mode
            else not state.answer_parts and state.agent_status != "refused"
        )
        if should_generate:
            try:
                self._run_traced(
                    state,
                    "Generate",
                    lambda: self.generate_node.run(state),
                    input_count=sum(
                        1 for result in state.subquery_results if result.sources
                    ),
                    output_count=lambda: len(state.answer_parts),
                )
            except GenerationError:
                state.answer_parts = []
                state.reason = "generation_invalid"
        self._run_traced(
            state,
            "Verify",
            lambda: self.verify_node.run(state),
            input_count=len(state.answer_parts),
            output_count=lambda: len(state.answer_parts),
            details=lambda _result: {
                "status": state.status,
                "fallback": state.status == "degraded",
                "error_code": state.reason if state.status != "answered" else None,
            },
        )
        if pre_tool_status is False and state.answer_parts:
            state.status = "degraded"
            state.reason = f"{state.selected_tool}_unavailable"
        if not state.answer_parts and state.reason == "no_supported_answers":
            generation_failed = any(
                result.sources for result in state.subquery_results
            )
            if generation_failed:
                state.reason = "generation_invalid"
        if agent_mode and state.answer_parts and state.agent_status == "degraded":
            if state.status == "answered":
                state.status = "degraded"
            state.reason = agent_reason or state.reason or "agent_degraded"
        post_execution = self._run_traced(
            state,
            "PostVerifyTool",
            lambda: self.tool_executor.run_post_verify(state),
            input_count=len(state.answer_parts),
            output_count=lambda: 1 if state.report_path else 0,
            details=lambda execution: {
                "status": (
                    execution.status if execution is not None else "skipped"
                ),
                "fallback": (
                    execution is not None and execution.status != "succeeded"
                ),
                "error_code": (
                    execution.error_code if execution is not None else None
                ),
            },
        )
        if agent_mode:
            self.agent_node.record_post_verify(state, post_execution)
        self._run_traced(
            state,
            "Format",
            lambda: self.format_node.run(state),
            input_count=len(state.answer_parts),
            output_count=lambda: len(state.sources),
            details=lambda _result: {
                "status": state.status,
                "fallback": state.status == "degraded",
                "error_code": state.reason if state.status != "answered" else None,
            },
        )
        return state

    @staticmethod
    def _run_traced(
        state: WorkflowState,
        node: str,
        operation,
        input_count: int,
        output_count,
        details=None,
    ):
        started = time.perf_counter()
        try:
            result = operation()
        except Exception as exc:
            state.trace.append(
                {
                    "request_id": state.request_id,
                    "node": node,
                    "status": "failed",
                    "latency_ms": round(
                        (time.perf_counter() - started) * 1000,
                        3,
                    ),
                    "input_count": input_count,
                    "output_count": 0,
                    "fallback": False,
                    "error_code": exc.__class__.__name__.lower(),
                }
            )
            raise
        trace_details = details(result) if details else {}
        state.trace.append(
            {
                "request_id": state.request_id,
                "node": node,
                "status": trace_details.get("status", "succeeded"),
                "latency_ms": round(
                    (time.perf_counter() - started) * 1000,
                    3,
                ),
                "input_count": input_count,
                "output_count": output_count(),
                "fallback": bool(trace_details.get("fallback", False)),
                "error_code": trace_details.get("error_code"),
            }
        )
        return result

    @staticmethod
    def _retrieval_trace_details(state: WorkflowState) -> Dict:
        if not any(result.sources for result in state.subquery_results):
            reasons = [
                result.reason for result in state.subquery_results if result.reason
            ]
            return {
                "status": "refused",
                "fallback": False,
                "error_code": reasons[0] if reasons else "no_candidates",
            }
        degraded = any(
            result.status == "degraded" for result in state.subquery_results
        )
        return {
            "status": "degraded" if degraded else "succeeded",
            "fallback": degraded,
            "error_code": "reranker_unavailable" if degraded else None,
        }

    def _apply_agent_outputs(self, state: WorkflowState) -> None:
        parts = []
        for item in state.agent_tool_outputs:
            try:
                parts.extend(
                    self.tool_executor.answer_parts_from_output(
                        state,
                        item["tool_name"],
                        item["output"],
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        if not parts:
            return
        state.answer_parts = [
            AnswerPart(
                sub_query=parts[0].sub_query,
                answer="\n".join(part.answer for part in parts),
                citation_chunk_ids=list(
                    dict.fromkeys(
                        chunk_id
                        for part in parts
                        for chunk_id in part.citation_chunk_ids
                    )
                ),
            )
        ]
