
import json
import time

import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np

from mlflow import MlflowClient

from src.config import (
    TEST_PATH,
    TARGET,
    GROUP,
    ARTIFACTS_DIR,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
)

from src.evaluation.metrics import calculate_metrics


def main():

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    client = MlflowClient()

    candidate = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "candidate"
    )

    version = candidate.version

    model_uri = (
        f"models:/{REGISTERED_MODEL_NAME}/{version}"
    )

    print("Evaluating model:", model_uri)

    model = mlflow.sklearn.load_model(model_uri)

    test = pd.read_parquet(TEST_PATH)

    features = list(model.feature_names_in_)

    X_test = test[features].astype("float64")
    y_test = test[TARGET]

    start = time.perf_counter()

    predictions = model.predict(X_test)

    inference_time = time.perf_counter() - start

    metrics = calculate_metrics(
        y_test,
        predictions
    )

    report = {
        "model_name": REGISTERED_MODEL_NAME,
        "model_version": str(version),
        "run_id": candidate.run_id,
        "test_rows": len(test),
        "metrics": metrics,
        "inference_time_sec": inference_time,
        "inference_time_per_row_ms": (
            inference_time / len(test) * 1000
        ),
        "invalid_predictions": int(
            (
                ~np.isfinite(predictions)
                | (predictions <= 0)
            ).sum()
        ),
    }

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = ARTIFACTS_DIR / "test_metrics.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    if candidate.run_id:

        for key, value in metrics.items():
            client.log_metric(
                candidate.run_id,
                f"test_{key}",
                value
            )

        client.log_artifact(
            candidate.run_id,
            str(report_path)
        )

    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
