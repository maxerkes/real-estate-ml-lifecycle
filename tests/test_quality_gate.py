import pytest

from src.evaluation.validate import check_quality


@pytest.fixture
def valid_report():

    return {
        "model_name": "madrid-price-predictor",
        "model_version": "1",
        "run_id": "test-run",
        "test_rows": 100,
        "metrics": {
            "mae": 49000.0,
            "rmse": 105000.0,
            "mape": 12.8,
            "r2": 0.94,
        },
        "invalid_predictions": 0,
    }


@pytest.fixture(autouse=True)
def disable_strict_mode(monkeypatch):

    monkeypatch.setenv("STRICT_QUALITY_GATE", "0")


def test_quality_gate_passes(valid_report):

    result = check_quality(valid_report)

    assert result["passed"] is True


@pytest.mark.parametrize(
    "metric, invalid_value",
    [
        ("mae", 70000.0),
        ("rmse", 150000.0),
        ("mape", 20.0),
        ("r2", 0.85),
    ],
)
def test_quality_gate_rejects_bad_metrics(
    valid_report,
    metric,
    invalid_value,
):

    valid_report["metrics"][metric] = invalid_value

    result = check_quality(valid_report)

    assert result["passed"] is False


def test_quality_gate_rejects_invalid_predictions(
    valid_report,
):

    valid_report["invalid_predictions"] = 1

    result = check_quality(valid_report)

    assert result["passed"] is False


def test_quality_gate_rejects_nan(valid_report):

    valid_report["metrics"]["mae"] = float("nan")

    result = check_quality(valid_report)

    assert result["passed"] is False


def test_strict_quality_gate(
    valid_report,
    monkeypatch,
):

    monkeypatch.setenv("STRICT_QUALITY_GATE", "1")

    result = check_quality(valid_report)

    assert result["passed"] is False
