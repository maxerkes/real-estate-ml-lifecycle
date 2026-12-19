import os
import json
import math

import mlflow

from mlflow import MlflowClient

from src.config import (
    ARTIFACTS_DIR,
    QUALITY_THRESHOLDS,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
)


def check_quality(report: dict) -> dict:
    thresholds = QUALITY_THRESHOLDS.copy()

    if os.getenv("STRICT_QUALITY_GATE", "0") == "1":
        thresholds["mae"] = 1000

        print("Strict quality gate demonstration mode enabled")
    
    metrics = report["metrics"]

    checks = {
        "finite_metrics": all(
            math.isfinite(value)
            for value in metrics.values()
        ),

        "mae": (
            metrics["mae"]
            <= thresholds["mae"]
        ),

        "rmse": (
            metrics["rmse"]
            <= thresholds["rmse"]
        ),

        "mape": (
            metrics["mape"]
            <= thresholds["mape"]
        ),

        "r2": (
            metrics["r2"]
            >= thresholds["r2"]
        ),

        "valid_predictions": (
            report["invalid_predictions"] == 0
        ),
    }

    return {
        "model_name": report["model_name"],
        "model_version": report["model_version"],
        "run_id": report["run_id"],
        "thresholds": thresholds,
        "metrics": metrics,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main():

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    client = MlflowClient()

    report_path = ARTIFACTS_DIR / "test_metrics.json"

    with open(report_path, encoding="utf-8") as file:
        report = json.load(file)

    candidate = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "candidate"
    )

    if (
        report["model_name"] != REGISTERED_MODEL_NAME
        or report["model_version"] != str(candidate.version)
    ):
        raise RuntimeError(
            "Evaluation report does not match candidate"
        )

    result = check_quality(report)

    output_path = ARTIFACTS_DIR / "quality_gate.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    status = "passed" if result["passed"] else "failed"

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        candidate.version,
        "validation_status",
        status
    )

    if candidate.run_id:
        client.log_artifact(
            candidate.run_id,
            str(output_path)
        )

    print(json.dumps(result, indent=4))

    if not result["passed"]:
        raise RuntimeError("Quality Gate FAILED")

    print("\nQuality Gate PASSED")


if __name__ == "__main__":
    main()
