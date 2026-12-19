import math
import os

import requests

from tests.sample_data import SAMPLE_PAYLOAD


BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

TIMEOUT = 30


def main():

    health = requests.get(
        f"{BASE_URL}/health",
        timeout=TIMEOUT,
    )

    health.raise_for_status()

    assert health.json()["model_loaded"] is True

    print("[PASS] Health check")

    version = requests.get(
        f"{BASE_URL}/version",
        timeout=TIMEOUT,
    )

    version.raise_for_status()

    version_data = version.json()

    assert version_data["n_features"] == 36

    print("[PASS] Version check")
    print("Model version:", version_data["model_version"])

    prediction = requests.post(
        f"{BASE_URL}/predict",
        json=SAMPLE_PAYLOAD,
        timeout=TIMEOUT,
    )

    prediction.raise_for_status()

    result = prediction.json()

    assert math.isfinite(result["prediction"])
    assert result["prediction"] > 0
    assert result["currency"] == "EUR"

    assert (
        result["model_version"]
        == version_data["model_version"]
    )

    assert result["request_id"]

    print("[PASS] Prediction check")
    print(f"Prediction: {result['prediction']:,.2f} EUR")

    invalid_payload = SAMPLE_PAYLOAD.copy()
    invalid_payload["CONSTRUCTEDAREA"] = -100

    invalid = requests.post(
        f"{BASE_URL}/predict",
        json=invalid_payload,
        timeout=TIMEOUT,
    )

    assert invalid.status_code == 422

    print("[PASS] Input validation check")

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
