
import pandas as pd
import mlflow

from mlflow import MlflowClient

from src.config import (
    ARTIFACTS_DIR,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    PRIMARY_METRIC,
)


def main():

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    client = MlflowClient()

    results = pd.read_csv(
        ARTIFACTS_DIR / "model_comparison.csv"
    )

    best = results.loc[
        results[PRIMARY_METRIC].idxmin()
    ] # type: ignore

    print("Best model:", best["model"])
    print("Validation MAE:", best["mae"])
    print("Run ID:", best["run_id"])
    print("Model URI:", best["model_uri"])

    existing_versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
        )

    matching_versions = [
        version
        for version in existing_versions
        if version.run_id == str(best["run_id"])
        ]

    if matching_versions:
        model_version = max(
            matching_versions,
            key=lambda version: int(version.version)
        )

        print(
            f"Model already registered: "
            f"version {model_version.version}"
        )

    else:
        model_version = mlflow.register_model(
            model_uri=best["model_uri"],
            name=REGISTERED_MODEL_NAME,
        )

        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=model_version.version,
            key="validation_status",
            value="pending",
        )

    version = model_version.version

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        version,
        "model_type",
        best["model"]
    )

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        version,
        "validation_status",
        "pending"
    )

    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        "candidate",
        version
    )

    print("\nModel registered successfully")
    print("Name:", REGISTERED_MODEL_NAME)
    print("Version:", version)
    print("Alias: candidate")


if __name__ == "__main__":
    main()
