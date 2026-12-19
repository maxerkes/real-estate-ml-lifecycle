
import json

import mlflow

from mlflow import MlflowClient

from src.config import (
    ARTIFACTS_DIR,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    QUALITY_THRESHOLDS,
)


def main():

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    client = MlflowClient()

    with open(
        ARTIFACTS_DIR / "quality_gate.json",
        encoding="utf-8"
    ) as file:
        result = json.load(file)

    candidate = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "candidate"
    )

    if not result["passed"]:
        raise RuntimeError(
            "Cannot publish: Quality Gate FAILED"
        )

    if (
        result["model_name"] != REGISTERED_MODEL_NAME
        or result["model_version"] != str(candidate.version)
        or result["thresholds"] != QUALITY_THRESHOLDS
        or candidate.tags.get("validation_status") != "passed"
    ):
        raise RuntimeError(
            "Candidate validation is missing or outdated"
        )

    registered_model = client.get_registered_model(
        REGISTERED_MODEL_NAME
    )

    current_champion = registered_model.aliases.get(
        "champion"
    )

    if (
        current_champion is not None
        and str(current_champion) != str(candidate.version)
    ):
        client.set_registered_model_alias(
            REGISTERED_MODEL_NAME,
            "previous_champion",
            current_champion
        )

    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        "champion",
        candidate.version
    )

    print("Model published successfully")
    print("Model:", REGISTERED_MODEL_NAME)
    print("Version:", candidate.version)
    print("Alias: champion")


if __name__ == "__main__":
    main()
