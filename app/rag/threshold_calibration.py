from dataclasses import dataclass
from typing import Iterable, List


@dataclass(frozen=True)
class CalibrationResult:
    threshold: float
    precision: float
    recall: float
    f1: float
    precision_target_met: bool


def calibrate_threshold(
    scores: Iterable[float],
    labels: Iterable[int],
    minimum_precision: float = 0.90,
) -> CalibrationResult:
    score_list = [float(score) for score in scores]
    label_list = [int(label) for label in labels]
    if not score_list or len(score_list) != len(label_list):
        raise ValueError("scores and labels must be non-empty and have equal length")
    if any(label not in (0, 1) for label in label_list):
        raise ValueError("labels must contain only 0 or 1")
    if not any(label_list):
        raise ValueError("at least one positive label is required")

    results: List[CalibrationResult] = []
    for threshold in sorted(set(score_list), reverse=True):
        predictions = [score >= threshold for score in score_list]
        predicted_positive = sum(predictions)
        true_positive = sum(
            prediction and label == 1
            for prediction, label in zip(predictions, label_list)
        )
        precision = true_positive / predicted_positive if predicted_positive else 0.0
        recall = true_positive / sum(label_list)
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        results.append(
            CalibrationResult(
                threshold=threshold,
                precision=precision,
                recall=recall,
                f1=f1,
                precision_target_met=precision >= minimum_precision,
            )
        )

    eligible = [result for result in results if result.precision_target_met]
    if eligible:
        return max(eligible, key=lambda result: (result.recall, result.threshold))
    return max(results, key=lambda result: (result.f1, result.threshold))
