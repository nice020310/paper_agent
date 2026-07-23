import json
import os
from typing import List

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


class DeepSeekClient:
    def __init__(self):
        self.client = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("DEEPSEEK_BASE_URL"),
        )
        self.model = os.getenv("DEEPSEEK_MODEL")

    def analyze_query(self, question: str):
        response = self._chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You analyze paper questions. Return one JSON object with "
                        "normalized_query, task_type, sub_queries, and filters. "
                        "Allowed task_type values are paper_qa, compound_paper_qa, "
                        "paper_summary, metric_extraction, report_generation, and "
                        "agent_research_report. Use agent_research_report only when "
                        "the user asks for a multi-step research task combining paper "
                        "analysis, metric extraction, and optionally a report. "
                        "Use compound_paper_qa only for multiple independently "
                        "answerable intents. Split only true compound questions, preserve the "
                        "original language, create at most five sub_queries, and "
                        "do not answer the question."
                    ),
                },
                {"role": "user", "content": question},
            ],
            json_mode=True,
        )
        return self._parse_json_object(response)

    def plan_agent_action(
        self,
        goal: str,
        allowed_tools: List[str],
        observations: List[dict],
        round_number: int,
    ):
        response = self._chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a bounded paper research planner. Return exactly one "
                        "JSON object. Allowed actions are tool and finish. For a tool "
                        "action return action, tool_name, and reason. For finish return "
                        "action and reason. Select only from allowed_tools. Do not emit "
                        "arguments, paths, code, or additional fields. Use observations "
                        "to avoid repeating completed or failed actions. Choose "
                        "generate_report only after the requested evidence tasks are done."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "goal": goal,
                            "allowed_tools": allowed_tools,
                            "round_number": round_number,
                            "observations": observations,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            json_mode=True,
        )
        return self._parse_json_object(response)

    def summarize_paper(self, question: str, sources: List):
        response = self._chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Create an evidence-scoped paper summary. Return one JSON "
                        "object with a sections array. Each section must contain "
                        "name, content, and citation_chunk_ids. Allowed names are "
                        "research_problem, method, contributions, conclusion, and "
                        "limitations. Use only supplied evidence, copy citation IDs "
                        "exactly, and omit unsupported sections. Do not claim full "
                        "paper coverage."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Request: {question}\n\nEvidence:\n"
                        + self._format_sources(sources)
                    ),
                },
            ],
            json_mode=True,
        )
        return self._parse_json_object(response)

    def extract_metrics(self, question: str, sources: List):
        response = self._chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract experiment metrics only from supplied paper evidence. "
                        "Return one JSON object with a metrics array. Each metric must "
                        "contain name, value, dataset, baseline, and citation_chunk_ids. "
                        "Use null when an optional field is absent, never invent values, "
                        "and copy citation IDs exactly."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Request: {question}\n\nEvidence:\n"
                        + self._format_sources(sources)
                    ),
                },
            ],
            json_mode=True,
        )
        return self._parse_json_object(response)

    def generate_answer(self, question: str, context: str) -> str:
        return self._chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是论文研读助手，只能根据提供的论文证据回答。"
                        "证据不足时明确拒答，不得使用外部知识补全或编造实验数据。"
                        "优先使用中文回答，并保留来源页码。"
                    ),
                },
                {
                    "role": "user",
                    "content": f"用户问题：\n{question}\n\n论文证据：\n{context}",
                },
            ]
        )

    def generate_answer_parts(self, question: str, subquery_results: List):
        evidence_blocks = []
        for result in subquery_results:
            evidence = "\n".join(
                f"[{source['chunk_id']}] Page {source.get('page_number')}: "
                f"{source.get('text', '')}"
                for source in result.sources
            )
            evidence_blocks.append(
                f"Sub-query: {result.sub_query}\nEvidence:\n{evidence}"
            )

        response = self._chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a grounded paper QA generator. Return one JSON "
                        "object with an answer_parts array. Each item must contain "
                        "sub_query, answer, and citation_chunk_ids. Answer only "
                        "from the evidence under that sub-query. Citation IDs must "
                        "be copied exactly from the supplied evidence. Do not add "
                        "an answer part when evidence is insufficient."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Original question: {question}\n\n"
                        + "\n\n".join(evidence_blocks)
                    ),
                },
            ],
            json_mode=True,
        )
        return self._parse_json_object(response)

    def _chat(self, messages, json_mode: bool = False) -> str:
        kwargs = {
            "model": self.model,
            "messages": messages,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content

    @staticmethod
    def _format_sources(sources: List) -> str:
        return "\n\n".join(
            f"[{source['chunk_id']}] Page {source.get('page_number')}: "
            f"{source.get('text', '')}"
            for source in sources
        )

    @staticmethod
    def _parse_json_object(content: str):
        text = (content or "").strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(lines[1:-1]).strip()
        value = json.loads(text)
        if not isinstance(value, dict):
            raise ValueError("model output must be a JSON object")
        return value
