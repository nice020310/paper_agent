import json
import sys
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings
from app.rag.threshold_calibration import calibrate_threshold


def main():
    settings = get_settings()
    dataset_path = Path(__file__).with_name("day3_reranker_pairs.json")
    rows = json.loads(dataset_path.read_text(encoding="utf-8"))
    model = CrossEncoder(
        settings.reranker_model,
        max_length=settings.reranker_max_length,
        device="cpu",
        cache_dir=str(settings.hf_cache_dir),
    )
    scores = model.predict(
        [(row["query"], row["text"]) for row in rows],
        batch_size=settings.reranker_batch_size,
        activation_fct=torch.nn.Sigmoid(),
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    result = calibrate_threshold(scores, [row["label"] for row in rows])
    print(f"RERANKER_THRESHOLD={result.threshold:.6f}")
    print(
        f"precision={result.precision:.3f} recall={result.recall:.3f} "
        f"f1={result.f1:.3f} target_met={result.precision_target_met}"
    )


if __name__ == "__main__":
    main()
