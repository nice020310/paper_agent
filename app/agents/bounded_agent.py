import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional


PLANNER_EXECUTOR = ThreadPoolExecutor(
    max_workers=4,
    thread_name_prefix="paper-agent-planner",
)


@dataclass(frozen=True)
class AgentAction:
    action: str
    tool_name: Optional[str] = None
    reason: str = ""

    @classmethod
    def from_raw(cls, raw) -> "AgentAction":
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, str):
            raw = json.loads(raw)
        if not isinstance(raw, dict):
            raise ValueError("agent action must be an object")
        allowed_keys = {"action", "tool_name", "reason"}
        if set(raw) - allowed_keys:
            raise ValueError("agent action contains unsupported fields")
        action = str(raw.get("action") or "").strip()
        if action not in {"tool", "finish"}:
            raise ValueError("unsupported agent action")
        tool_name = raw.get("tool_name")
        if action == "tool" and not isinstance(tool_name, str):
            raise ValueError("tool action requires tool_name")
        if action == "finish":
            tool_name = None
        return cls(
            action=action,
            tool_name=tool_name.strip() if tool_name else None,
            reason=str(raw.get("reason") or "").strip(),
        )


@dataclass
class AgentStep:
    round: int
    action: str
    tool_name: Optional[str]
    status: str
    latency_ms: float
    reason: str = ""
    error_code: Optional[str] = None

    def record(self) -> Dict:
        return asdict(self)


class LLMAgentPlanner:
    def __init__(self, llm_client):
        self.llm_client = llm_client

    def plan(
        self,
        goal: str,
        allowed_tools: List[str],
        observations: List[Dict],
        round_number: int,
    ):
        return self.llm_client.plan_agent_action(
            goal=goal,
            allowed_tools=allowed_tools,
            observations=observations,
            round_number=round_number,
        )


class BoundedPaperAgentNode:
    ALLOWED_TOOLS = {
        "summarize_paper",
        "extract_metrics",
        "generate_report",
    }

    def __init__(
        self,
        planner,
        registry,
        max_tool_calls: int = 3,
        max_planner_rounds: int = 5,
        deadline_seconds: float = 20.0,
        clock=None,
        planner_executor=None,
    ):
        if max_tool_calls <= 0 or max_planner_rounds <= 0:
            raise ValueError("agent budgets must be positive")
        if deadline_seconds <= 0:
            raise ValueError("agent deadline must be positive")
        self.planner = planner
        self.registry = registry
        self.max_tool_calls = max_tool_calls
        self.max_planner_rounds = max_planner_rounds
        self.deadline_seconds = deadline_seconds
        self.clock = clock or time.monotonic
        self.planner_executor = planner_executor or PLANNER_EXECUTOR

    def run(self, state) -> str:
        state.agent_goal = state.question
        state.agent_deadline = self.clock() + self.deadline_seconds
        if not state.sources:
            state.agent_status = "refused"
            state.reason = "no_candidates"
            return "refused"
        if self.planner is None or self.registry is None:
            return self._planner_fallback(state)

        allowed_tools = [
            name
            for name in self.registry.allowed_names()
            if name in self.ALLOWED_TOOLS
        ]
        used_signatures = {}
        invalid_plans = 0

        for round_number in range(1, self.max_planner_rounds + 1):
            state.agent_round = round_number
            if self._deadline_reached(state):
                return self._budget_exhausted(state)
            try:
                action, latency_ms = self._next_action(
                    state,
                    allowed_tools,
                    round_number,
                )
            except Exception:
                invalid_plans += 1
                self._append_step(
                    state,
                    AgentStep(
                        round=round_number,
                        action="plan",
                        tool_name=None,
                        status="failed",
                        latency_ms=0.0,
                        error_code="invalid_agent_action",
                    ),
                )
                state.agent_observations.append(
                    {
                        "status": "failed",
                        "error_code": "invalid_agent_action",
                    }
                )
                if invalid_plans >= 2:
                    return self._planner_fallback(state)
                continue

            if action.action == "finish":
                self._append_step(
                    state,
                    AgentStep(
                        round=round_number,
                        action="finish",
                        tool_name=None,
                        status="succeeded",
                        latency_ms=latency_ms,
                        reason=action.reason,
                    ),
                )
                if state.agent_tool_outputs or state.pending_post_verify_tool:
                    state.agent_status = "completed"
                    return "completed"
                state.agent_status = "degraded"
                state.reason = "agent_no_result"
                return "fallback"

            tool_name = action.tool_name
            if tool_name not in allowed_tools:
                invalid_plans += 1
                self._record_rejected_action(
                    state,
                    action,
                    round_number,
                    latency_ms,
                    "tool_not_allowed",
                )
                if invalid_plans >= 2:
                    return self._planner_fallback(state)
                continue

            if tool_name == "generate_report":
                if state.agent_tool_call_count >= self.max_tool_calls:
                    return self._budget_exhausted(state)
                state.pending_post_verify_tool = tool_name
                state.selected_tool = tool_name
                self._append_step(
                    state,
                    AgentStep(
                        round=round_number,
                        action="tool",
                        tool_name=tool_name,
                        status="pending",
                        latency_ms=latency_ms,
                        reason=action.reason,
                    ),
                )
                state.agent_status = "completed"
                return "completed"

            payload = self._build_pre_verify_payload(state)
            signature = self._signature(tool_name, payload)
            if signature in used_signatures:
                previous = used_signatures[signature]
                duplicate_status = (
                    "reused" if previous["status"] == "succeeded" else "blocked"
                )
                error_code = (
                    None
                    if duplicate_status == "reused"
                    else "duplicate_failed_action"
                )
                self._append_step(
                    state,
                    AgentStep(
                        round=round_number,
                        action="tool",
                        tool_name=tool_name,
                        status=duplicate_status,
                        latency_ms=latency_ms,
                        reason=action.reason,
                        error_code=error_code,
                    ),
                )
                state.agent_observations.append(
                    {
                        "tool_name": tool_name,
                        "status": duplicate_status,
                        "error_code": error_code,
                        "reused_observation": previous.get("observation"),
                    }
                )
                continue

            if state.agent_tool_call_count >= self.max_tool_calls:
                return self._budget_exhausted(state)

            execution = self.registry.execute(tool_name, payload, "pre_verify")
            state.agent_tool_call_count += 1
            call_record = execution.call_record()
            result_record = execution.result_record()
            observation = self._observation(execution)

            if execution.status == "succeeded" and not self._citations_are_valid(
                execution.output,
                state.sources,
            ):
                call_record["status"] = "failed"
                call_record["error_code"] = "invalid_tool_citations"
                result_record["status"] = "failed"
                result_record["output"] = None
                result_record["error_code"] = "invalid_tool_citations"
                observation = {
                    "tool_name": tool_name,
                    "status": "failed",
                    "error_code": "invalid_tool_citations",
                }

            state.tool_calls.append(call_record)
            state.tool_results.append(result_record)
            state.agent_observations.append(observation)
            used_signatures[signature] = {
                "status": observation["status"],
                "observation": observation,
            }
            self._append_step(
                state,
                AgentStep(
                    round=round_number,
                    action="tool",
                    tool_name=tool_name,
                    status=observation["status"],
                    latency_ms=execution.latency_ms,
                    reason=action.reason,
                    error_code=observation.get("error_code"),
                ),
            )
            if observation["status"] == "succeeded":
                state.agent_tool_outputs.append(
                    {"tool_name": tool_name, "output": execution.output}
                )

            if self._deadline_reached(state):
                return self._budget_exhausted(state)

        return self._budget_exhausted(state)

    def record_post_verify(self, state, execution) -> None:
        if state.pending_post_verify_tool != "generate_report":
            return
        recorded_call = next(
            (
                record
                for record in reversed(state.tool_calls)
                if record.get("tool_name") == "generate_report"
                and record.get("stage") == "post_verify"
            ),
            None,
        )
        if execution is None and recorded_call is None:
            status = "blocked"
            error_code = "verification_failed"
            latency_ms = 0.0
        else:
            state.agent_tool_call_count += 1
            status = (
                execution.status
                if execution is not None
                else recorded_call["status"]
            )
            error_code = (
                execution.error_code
                if execution is not None
                else recorded_call.get("error_code")
            )
            latency_ms = (
                execution.latency_ms
                if execution is not None
                else recorded_call.get("latency_ms", 0.0)
            )
        self._append_step(
            state,
            AgentStep(
                round=state.agent_round,
                action="tool",
                tool_name="generate_report",
                status=status,
                latency_ms=latency_ms,
                error_code=error_code,
            ),
        )
        state.agent_observations.append(
            {
                "tool_name": "generate_report",
                "status": status,
                "error_code": error_code,
            }
        )
        if status != "succeeded":
            state.agent_status = "degraded"

    def _next_action(self, state, allowed_tools, round_number):
        remaining = state.agent_deadline - self.clock()
        if remaining <= 0:
            raise TimeoutError("agent deadline reached")
        started = self.clock()
        future = self.planner_executor.submit(
            self.planner.plan,
            state.agent_goal,
            allowed_tools,
            list(state.agent_observations),
            round_number,
        )
        try:
            raw_action = future.result(timeout=remaining)
        except FutureTimeoutError as exc:
            future.cancel()
            raise TimeoutError("planner deadline reached") from exc
        latency_ms = round((self.clock() - started) * 1000, 3)
        return AgentAction.from_raw(raw_action), latency_ms

    @staticmethod
    def _build_pre_verify_payload(state) -> Dict:
        return {"question": state.question, "sources": state.sources}

    @staticmethod
    def _signature(tool_name: str, payload: Dict) -> str:
        canonical = json.dumps(
            {
                "tool_name": tool_name,
                "question": payload["question"],
                "source_ids": [
                    source.get("chunk_id") for source in payload["sources"]
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def _citations_are_valid(cls, output: Dict, sources: List[Dict]) -> bool:
        allowed_ids = {source.get("chunk_id") for source in sources}
        citation_ids = []
        for section in output.get("sections", []):
            citation_ids.extend(section.get("citation_chunk_ids", []))
        for metric in output.get("metrics", []):
            citation_ids.extend(metric.get("citation_chunk_ids", []))
        return bool(citation_ids) and all(item in allowed_ids for item in citation_ids)

    @staticmethod
    def _observation(execution) -> Dict:
        if execution.status != "succeeded":
            return {
                "tool_name": execution.tool_name,
                "status": "failed",
                "error_code": execution.error_code,
            }
        output = execution.output or {}
        citation_ids = []
        result_summary = []
        for section in output.get("sections", []):
            result_summary.append(str(section.get("name") or "section"))
            citation_ids.extend(section.get("citation_chunk_ids", []))
        for metric in output.get("metrics", []):
            result_summary.append(str(metric.get("name") or "metric"))
            citation_ids.extend(metric.get("citation_chunk_ids", []))
        return {
            "tool_name": execution.tool_name,
            "status": "succeeded",
            "result_summary": result_summary,
            "citation_chunk_ids": list(dict.fromkeys(citation_ids)),
        }

    def _record_rejected_action(
        self,
        state,
        action: AgentAction,
        round_number: int,
        latency_ms: float,
        error_code: str,
    ) -> None:
        self._append_step(
            state,
            AgentStep(
                round=round_number,
                action=action.action,
                tool_name=action.tool_name,
                status="failed",
                latency_ms=latency_ms,
                reason=action.reason,
                error_code=error_code,
            ),
        )
        state.agent_observations.append(
            {
                "tool_name": action.tool_name,
                "status": "failed",
                "error_code": error_code,
            }
        )

    @staticmethod
    def _append_step(state, step: AgentStep) -> None:
        state.agent_steps.append(step.record())

    def _deadline_reached(self, state) -> bool:
        return self.clock() >= state.agent_deadline

    @staticmethod
    def _has_valid_result(state) -> bool:
        return bool(state.agent_tool_outputs or state.pending_post_verify_tool)

    def _budget_exhausted(self, state) -> str:
        state.reason = "agent_budget_exhausted"
        if self._has_valid_result(state):
            state.agent_status = "degraded"
            return "degraded"
        state.agent_status = "refused"
        return "refused"

    @staticmethod
    def _planner_fallback(state) -> str:
        state.agent_status = "degraded"
        state.reason = "agent_planner_unavailable"
        return "fallback"
