import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple
from uuid import uuid4

from app.tools.report_writer import write_markdown_report


TOOL_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="paper-tool")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: Dict[str, type]
    output_schema: Dict[str, type]
    handler: Callable[[Dict], Dict]
    allowed_stages: Tuple[str, ...]
    timeout_seconds: float = 15.0
    idempotency_boundary: str = "none"
    sensitive_data_policy: str = "do_not_log_payload"


@dataclass
class ToolExecution:
    call_id: str
    tool_name: str
    stage: str
    status: str
    latency_ms: float
    output: Optional[Dict] = None
    error_code: Optional[str] = None

    def call_record(self) -> Dict:
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "stage": self.stage,
            "status": self.status,
            "latency_ms": self.latency_ms,
            "error_code": self.error_code,
        }

    def result_record(self) -> Dict:
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "status": self.status,
            "output": self.output,
            "error_code": self.error_code,
        }


class ToolRegistry:
    def __init__(self, executor=None):
        self._specs: Dict[str, ToolSpec] = {}
        self._executor = executor or TOOL_EXECUTOR

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"tool already registered: {spec.name}")
        if spec.timeout_seconds <= 0:
            raise ValueError("tool timeout_seconds must be positive")
        self._specs[spec.name] = spec

    def allowed_names(self):
        return tuple(sorted(self._specs))

    def execute(self, tool_name: str, payload: Dict, stage: str) -> ToolExecution:
        call_id = uuid4().hex
        started = time.perf_counter()
        spec = self._specs.get(tool_name)
        if spec is None:
            return self._failure(
                call_id,
                tool_name,
                stage,
                started,
                "tool_not_allowed",
            )
        if stage not in spec.allowed_stages:
            return self._failure(
                call_id,
                tool_name,
                stage,
                started,
                "invalid_tool_stage",
            )
        if not self._matches_schema(payload, spec.input_schema):
            return self._failure(
                call_id,
                tool_name,
                stage,
                started,
                "invalid_tool_input",
            )

        future = self._executor.submit(spec.handler, payload)
        try:
            output = future.result(timeout=spec.timeout_seconds)
        except FutureTimeoutError:
            future.cancel()
            return self._failure(
                call_id,
                tool_name,
                stage,
                started,
                "tool_timeout",
            )
        except Exception:
            return self._failure(
                call_id,
                tool_name,
                stage,
                started,
                "tool_execution_error",
            )

        if not self._matches_schema(output, spec.output_schema):
            return self._failure(
                call_id,
                tool_name,
                stage,
                started,
                "invalid_tool_output",
            )
        return ToolExecution(
            call_id=call_id,
            tool_name=tool_name,
            stage=stage,
            status="succeeded",
            latency_ms=self._elapsed_ms(started),
            output=output,
        )

    @staticmethod
    def _matches_schema(value, schema: Dict[str, type]) -> bool:
        if not isinstance(value, dict):
            return False
        return all(
            key in value and isinstance(value[key], expected_type)
            for key, expected_type in schema.items()
        )

    @classmethod
    def _failure(
        cls,
        call_id: str,
        tool_name: str,
        stage: str,
        started: float,
        error_code: str,
    ) -> ToolExecution:
        return ToolExecution(
            call_id=call_id,
            tool_name=tool_name,
            stage=stage,
            status="failed",
            latency_ms=cls._elapsed_ms(started),
            error_code=error_code,
        )

    @staticmethod
    def _elapsed_ms(started: float) -> float:
        return round((time.perf_counter() - started) * 1000, 3)


def build_default_tool_registry(llm_client, report_dir: Path) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="summarize_paper",
            description="Create an evidence-scoped structured paper summary.",
            input_schema={"question": str, "sources": list},
            output_schema={"sections": list},
            handler=lambda payload: llm_client.summarize_paper(
                payload["question"],
                payload["sources"],
            ),
            allowed_stages=("pre_verify",),
            idempotency_boundary="pure for the same evidence and model version",
        )
    )
    registry.register(
        ToolSpec(
            name="extract_metrics",
            description="Extract grounded experiment metrics from paper evidence.",
            input_schema={"question": str, "sources": list},
            output_schema={"metrics": list},
            handler=lambda payload: llm_client.extract_metrics(
                payload["question"],
                payload["sources"],
            ),
            allowed_stages=("pre_verify",),
            idempotency_boundary="pure for the same evidence and model version",
        )
    )
    registry.register(
        ToolSpec(
            name="generate_report",
            description="Persist verified answer parts and citations as Markdown.",
            input_schema={
                "question": str,
                "answer_parts": list,
                "sources": list,
            },
            output_schema={
                "report_id": str,
                "report_path": str,
                "status": str,
                "summary": str,
            },
            handler=lambda payload: _generate_report(payload, report_dir),
            allowed_stages=("post_verify",),
            idempotency_boundary="verified content hash",
        )
    )
    return registry


def _generate_report(payload: Dict, report_dir: Path) -> Dict:
    canonical = json.dumps(
        {
            "question": payload["question"],
            "answer_parts": payload["answer_parts"],
            "source_ids": [
                source.get("chunk_id") for source in payload["sources"]
            ],
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    report_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
    output_path = Path(report_dir) / f"{report_id}.md"
    created = not output_path.exists()
    if created:
        write_markdown_report(
            _render_markdown_report(payload, report_id),
            output_path,
        )
    return {
        "report_id": report_id,
        "report_path": str(output_path),
        "status": "created" if created else "existing",
        "summary": f"Verified report with {len(payload['answer_parts'])} answer parts.",
    }


def _render_markdown_report(payload: Dict, report_id: str) -> str:
    source_by_id = {
        source.get("chunk_id"): source for source in payload["sources"]
    }
    lines = [
        "# Paper Research Report",
        "",
        f"Report ID: `{report_id}`",
        "",
        "## Question",
        "",
        payload["question"],
        "",
        "## Verified Findings",
        "",
    ]
    for index, part in enumerate(payload["answer_parts"], start=1):
        citations = part.get("citation_chunk_ids", [])
        lines.extend(
            [
                f"### {index}. {part.get('sub_query', 'Finding')}",
                "",
                part.get("answer", ""),
                "",
                "Citations: " + ", ".join(f"`{item}`" for item in citations),
                "",
            ]
        )
    lines.extend(["## Sources", ""])
    cited_ids = {
        chunk_id
        for part in payload["answer_parts"]
        for chunk_id in part.get("citation_chunk_ids", [])
    }
    for chunk_id in sorted(cited_ids):
        source = source_by_id.get(chunk_id, {})
        lines.append(
            f"- `{chunk_id}`: page {source.get('page_number', 'unknown')}"
        )
    lines.append("")
    return "\n".join(lines)
