import json

from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]

LOG_DIR = ROOT_DIR / "artifacts" / "monitoring"

LOG_PATH = LOG_DIR / "api_logs.txt"


def load_logs():

    records = []

    with open(
        LOG_PATH,
        encoding="utf-8-sig",
    ) as file:

        for line in file:

            line = line.strip()

            try:
                record = json.loads(line)

            except json.JSONDecodeError:
                continue

            if (
                isinstance(record, dict)
                and record.get("event") == "http_request"
            ):
                records.append(record)

    return pd.DataFrame(records)


def main():

    logs = load_logs()

    if logs.empty:
        raise RuntimeError(
            "No structured request logs found"
        )

    predictions = logs[
        logs["path"] == "/predict"
    ].copy()

    successful = predictions[
        predictions["status_code"] == 200
    ]

    n_requests = len(predictions)

    if n_requests == 0:
        raise RuntimeError(
            "No prediction requests found"
        )

    client_errors = predictions[
        predictions["status_code"].between(400, 499)
    ]

    server_errors = predictions[
        predictions["status_code"].between(500, 599)
    ]

    report = {
        "total_http_requests": len(logs),
        "prediction_requests": n_requests,
        "successful_predictions": len(successful),
        "client_errors": len(client_errors),
        "server_errors": len(server_errors),
        "client_error_rate_pct": round(
            len(client_errors) / n_requests * 100, 3
        ),
        "server_error_rate_pct": round(
            len(server_errors) / n_requests * 100, 3
        ),
        "status_codes": {
            str(code): int(count)
            for code, count in
            predictions["status_code"]
            .value_counts().items()
        },
        "model_versions": {
            str(version): int(count)
            for version, count in
            predictions["model_version"]
            .value_counts().items()
        },
    }

    if not successful.empty:

        latency = successful["latency_ms"]

        report["server_latency_ms"] = {
            "mean": round(float(latency.mean()), 3),
            "p50": round(float(latency.quantile(0.50)), 3),
            "p95": round(float(latency.quantile(0.95)), 3),
            "p99": round(float(latency.quantile(0.99)), 3),
            "max": round(float(latency.max()), 3),
        }

    output_path = LOG_DIR / "monitoring_report.json"

    with open(
        output_path, "w", encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print(json.dumps(report, indent=4))

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
