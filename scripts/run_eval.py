import json

import requests

from src.config import ROOT_DIR, ARTIFACTS_DIR


API_URL = "http://127.0.0.1:8000"

EVAL_PATH = (
    ROOT_DIR / "eval" / "madrid_eval_v1.jsonl"
)

REPORT_PATH = (
    ARTIFACTS_DIR / "eval_report.json"
)


def main():

    with open(EVAL_PATH, encoding="utf-8") as file:

        cases = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    results = []

    for case in cases:

        response = requests.post(
            f"{API_URL}/predict",
            json=case["input"],
            timeout=30,
        )

        expected = case["expected"]

        passed = (
            response.status_code
            == expected["status_code"]
        )

        result = {
            "case_id": case["case_id"],
            "category": case["category"],
            "expected_status": expected["status_code"],
            "actual_status": response.status_code,
        }

        if response.status_code == 200:

            body = response.json()

            prediction = body["prediction"]

            result["prediction"] = prediction
            result["model_version"] = body["model_version"]
            result["request_id"] = body["request_id"]

            if expected.get("prediction_positive"):

                passed = passed and prediction > 0

            if "reference_price" in expected:

                price = expected["reference_price"]

                result["reference_price"] = price

                result["absolute_error"] = abs(
                    prediction - price
                )

                result["relative_error_pct"] = (
                    abs(prediction - price)
                    / price * 100
                )

        result["passed"] = passed

        results.append(result)

        status = "PASS" if passed else "FAIL"

        print(f"{case['case_id']}: {status}")

    n_passed = sum(
        result["passed"]
        for result in results
    )

    report = {
        "eval_version": "madrid-eval-v1",
        "total_cases": len(results),
        "passed_cases": n_passed,
        "failed_cases": len(results) - n_passed,
        "results": results,
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(report, file, indent=4)

    print(
        f"\nPassed: {n_passed}/{len(results)}"
    )

    if n_passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
