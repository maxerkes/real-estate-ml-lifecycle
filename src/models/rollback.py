import argparse
import json

from datetime import datetime, timezone

import mlflow

from mlflow.tracking import MlflowClient

from src.config import (
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    ARTIFACTS_DIR,
)


def rollback(target_version=None):

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    client = MlflowClient()

    model_name = REGISTERED_MODEL_NAME

    champion = client.get_model_version_by_alias(
        model_name,
        "champion",
    )

    if target_version is None:

        target = client.get_model_version_by_alias(
            model_name,
            "previous_champion",
        )

    else:

        target = client.get_model_version(
            model_name,
            str(target_version),
        )

    old_version = str(champion.version)
    new_version = str(target.version)

    if old_version == new_version:
        raise RuntimeError(
            "Target version is already champion"
        )

    if target.tags.get("validation_status") != "passed":
        raise RuntimeError(
            f"Version {new_version} has not passed "
            "the Quality Gate"
        )

    print(f"Current champion: {old_version}")
    print(f"Target version: {new_version}")

    client.set_registered_model_alias(
        model_name,
        "champion",
        new_version,
    )

    client.set_registered_model_alias(
        model_name,
        "previous_champion",
        old_version,
    )

    report = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "event": "model_rollback",
        "model_name": model_name,
        "from_version": old_version,
        "to_version": new_version,
        "from_run_id": champion.run_id,
        "to_run_id": target.run_id,
        "validation_status": "passed",
        "status": "registry_updated",
        "restart_required": True,
    }

    output_dir = ARTIFACTS_DIR / "monitoring"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / f"rollback_v{old_version}_to_v{new_version}.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(report, file, indent=4)

    print(json.dumps(report, indent=4))

    print(
        "\nRegistry updated. "
        "Restart the API to load the selected model."
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        type=int,
        default=None,
        help="Target model version",
    )

    args = parser.parse_args()

    rollback(args.version)


if __name__ == "__main__":
    main()
