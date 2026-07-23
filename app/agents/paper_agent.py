import re
from typing import Dict, List


def analyze_paper(text: str) -> Dict[str, str]:
    """Return a lightweight structured analysis for a paper.

    This MVP uses keyword-based extraction. It does not call an LLM yet, but it
    gives the API and frontend a stable structure to build on.
    """
    normalized_text = _normalize_text(text)
    snippets = _split_into_snippets(normalized_text)

    return {
        "title": _guess_title(text),
        "research_problem": _find_relevant_snippets(
            snippets,
            ["problem", "challenge", "task", "aim", "objective", "detect", "detection"],
        ),
        "core_contributions": _find_relevant_snippets(
            snippets,
            ["contribution", "propose", "proposed", "novel", "approach", "framework"],
        ),
        "method_flow": _find_relevant_snippets(
            snippets,
            ["method", "model", "architecture", "algorithm", "autoencoder", "training"],
        ),
        "datasets": _find_relevant_snippets(
            snippets,
            ["dataset", "data set", "samples", "traffic", "images", "benchmark"],
        ),
        "metrics": _find_relevant_snippets(
            snippets,
            [
                "metric",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "auc",
                "psnr",
                "ssim",
                "mse",
                "ber",
                "reconstruction error",
                "entropy",
                "uncertainty",
            ],
        ),
        "baselines": _find_relevant_snippets(
            snippets,
            ["baseline", "compare", "comparison", "state-of-the-art", "existing"],
        ),
        "conclusions": _find_relevant_snippets(
            snippets,
            ["conclusion", "results show", "experimental results", "outperform", "achieve"],
        ),
        "limitations": _find_relevant_snippets(
            snippets,
            ["limitation", "future work", "however", "although", "challenge"],
        ),
        "reproducibility_suggestions": (
            "1. Identify the datasets and preprocessing steps from the paper.\n"
            "2. Recreate the main method with the reported model or algorithm settings.\n"
            "3. Evaluate with the extracted metrics and compare against listed baselines.\n"
            "4. Record environment, data split, parameters, and failure cases."
        ),
    }


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _split_into_snippets(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.strip() for part in parts if len(part.strip()) >= 40]


def _guess_title(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        lowered = line.lower()
        if lowered.startswith(("received", "digital object identifier", "doi", "volume")):
            continue
        if 8 <= len(line) <= 180:
            return line
    return "Unknown title"


def _find_relevant_snippets(
    snippets: List[str],
    keywords: List[str],
    limit: int = 3,
) -> str:
    matches = []
    lowered_keywords = [keyword.lower() for keyword in keywords]

    for snippet in snippets:
        lowered_snippet = snippet.lower()
        if any(keyword in lowered_snippet for keyword in lowered_keywords):
            matches.append(snippet)
        if len(matches) >= limit:
            break

    if not matches:
        return "Not found in the current extracted text."

    return "\n".join(f"- {match}" for match in matches)
