
import json
import math

from pathlib import Path

from src.config import MONITORING_THRESHOLDS


ROOT_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT_DIR / "artifacts" / "monitoring"


def check_metric(value, thresholds):

    if not math.isfinite(value):
        return "critical"

    if value > thresholds["critical"]:
        return "critical"

    if value > thresholds["warning"]:
        return "warning"

    return "ok"


def check_monitoring(report):

    latency = report.get("server_latency_ms", {})

    values = {
        "p95_latency_ms": latency.get("p95"),
        "p99_latency_ms": latency.get("p99"),
        "server_error_rate_pct": (
            report["server_error_rate_pct"]
        ),
        "client_error_rate_pct": (
            report["client_error_rate_pct"]
        ),
    }

    checks = {}

    for name, value in values.items():

        thresholds = MONITORING_THRESHOLDS[name]

        status = (
            check_metric(value, thresholds)
            if value is not None
            else "unknown"
        )

        checks[name] = {
            "value": value,
            "thresholds": thresholds,
            "status": status,
        }

    statuses = [
        check["status"]
        for check in checks.values()
    ]

    if "critical" in statuses:
        overall_status = "critical"

    elif "warning" in statuses:
        overall_status = "warning"

    elif "unknown" in statuses:
        overall_status = "unknown"

    else:
        overall_status = "ok"

    return {
        "overall_status": overall_status,
        "checks": checks,
    }


def main():

    with open(
        REPORT_DIR / "monitoring_report.json",
        encoding="utf-8",
    ) as file:

        report = json.load(file)

    result = check_monitoring(report)

    output_path = REPORT_DIR / "monitoring_status.json"

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(result, file, indent=4)

    print(json.dumps(result, indent=4))

    if result["overall_status"] in {
        "critical", "unknown"
    }:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
