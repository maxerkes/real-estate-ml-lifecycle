import argparse
import json
import time

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

from tests.sample_data import SAMPLE_PAYLOAD


BASE_URL = "http://127.0.0.1:8000"
TIMEOUT = 30

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "artifacts" / "monitoring"


def send_request():

    start = time.perf_counter()

    try:

        response = requests.post(
            f"{BASE_URL}/predict",
            json=SAMPLE_PAYLOAD,
            timeout=TIMEOUT,
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        return {
            "status_code": response.status_code,
            "latency_ms": latency_ms,
            "success": response.status_code == 200,
        }

    except requests.RequestException:

        return {
            "status_code": None,
            "latency_ms": (
                time.perf_counter() - start
            ) * 1000,
            "success": False,
        }


def benchmark(n_requests, concurrency):

    start = time.perf_counter()

    with ThreadPoolExecutor(
        max_workers=concurrency
    ) as executor:

        results = list(
            executor.map(
                lambda _: send_request(),
                range(n_requests),
            )
        )

    duration = time.perf_counter() - start

    successful = [
        result
        for result in results
        if result["success"]
    ]

    latencies = np.array([
        result["latency_ms"]
        for result in successful
    ])

    n_success = len(successful)
    n_errors = n_requests - n_success

    report = {
        "n_requests": n_requests,
        "concurrency": concurrency,
        "successful_requests": n_success,
        "failed_requests": n_errors,
        "error_rate_pct": round(
            n_errors / n_requests * 100, 3
        ),
        "duration_sec": round(duration, 3),
        "throughput_rps": round(
            n_requests / duration, 3
        ),
        "successful_rps": round(
            n_success / duration, 3
        ),
    }

    if n_success > 0:

        report["latency_ms"] = {
            "mean": round(
                float(np.mean(latencies)), 3
            ),
            "min": round(
                float(np.min(latencies)), 3
            ),
            "p50": round(
                float(np.percentile(latencies, 50)), 3
            ),
            "p95": round(
                float(np.percentile(latencies, 95)), 3
            ),
            "p99": round(
                float(np.percentile(latencies, 99)), 3
            ),
            "max": round(
                float(np.max(latencies)), 3
            ),
        }

    else:
        report["latency_ms"] = None

    return report


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--requests", type=int, default=200
    )

    parser.add_argument(
        "--concurrency", type=int, default=1
    )

    args = parser.parse_args()

    if args.requests <= 0 or args.concurrency <= 0:
        parser.error(
            "Requests and concurrency must be positive"
        )

    health = requests.get(
        f"{BASE_URL}/health",
        timeout=TIMEOUT,
    )

    health.raise_for_status()

    version = requests.get(
        f"{BASE_URL}/version",
        timeout=TIMEOUT,
    )

    version.raise_for_status()

    # Warm-up
    print("Warming up the service...")

    for _ in range(10):

        if not send_request()["success"]:
            raise RuntimeError("Warm-up request failed")

    print("Running benchmark...")

    report = benchmark(
        n_requests=args.requests,
        concurrency=args.concurrency,
    )

    report["model_version"] = (
        version.json()["model_version"]
    )

    report["service_version"] = (
        version.json()["service_version"]
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / f"benchmark_c{args.concurrency}.json"
    )

    with open(
        output_path, "w", encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print(json.dumps(report, indent=4))
    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
