import pytest

from app.rag.threshold_calibration import calibrate_threshold


def test_calibration_maximizes_recall_under_precision_target():
    result = calibrate_threshold(
        scores=[0.95, 0.85, 0.75, 0.70, 0.20],
        labels=[1, 1, 1, 0, 0],
        minimum_precision=0.90,
    )

    assert result.threshold == 0.75
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.precision_target_met is True


def test_calibration_falls_back_to_best_f1_when_target_is_unmet():
    result = calibrate_threshold(
        scores=[0.9, 0.8, 0.7],
        labels=[0, 1, 1],
        minimum_precision=0.90,
    )

    assert result.threshold == 0.7
    assert result.precision == pytest.approx(2 / 3)
    assert result.recall == 1.0
    assert result.precision_target_met is False


def test_calibration_rejects_invalid_input():
    with pytest.raises(ValueError):
        calibrate_threshold([], [])
