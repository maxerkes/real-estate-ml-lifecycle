import numpy as np
import pytest

from src.evaluation.metrics import calculate_metrics


def test_perfect_predictions():

    y_true = np.array([100000, 200000, 300000])
    y_pred = np.array([100000, 200000, 300000])

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["mape"] == pytest.approx(0.0)
    assert metrics["r2"] == pytest.approx(1.0)


def test_metrics_known_values():

    y_true = np.array([100000, 200000, 300000])
    y_pred = np.array([110000, 190000, 310000])

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["mae"] == pytest.approx(10000.0)
    assert metrics["rmse"] == pytest.approx(10000.0)
    assert metrics["mape"] == pytest.approx(6.111111)
    assert metrics["r2"] == pytest.approx(0.985)


def test_metrics_are_finite():

    y_true = np.array([100000, 200000, 300000])
    y_pred = np.array([120000, 180000, 290000])

    metrics = calculate_metrics(y_true, y_pred)

    for value in metrics.values():
        assert np.isfinite(value)
