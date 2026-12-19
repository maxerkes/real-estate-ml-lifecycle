import json

import numpy as np
import pandas as pd

from src.config import (
    TRAIN_PATH,
    TEST_PATH,
    TARGET,
    GROUP,
    ARTIFACTS_DIR,
)


OUTPUT_DIR = ARTIFACTS_DIR / "monitoring"

EPSILON = 1e-6

N_BINS = 10


def calculate_psi(reference, current):

    reference = pd.Series(reference)
    current = pd.Series(current)

    reference_valid = reference.dropna()
    current_valid = current.dropna()

    if reference_valid.empty:
        raise ValueError("Empty reference feature")

    # Discrete and categorical features
    if reference_valid.nunique() <= 20:

        categories = reference_valid.unique()

        ref_counts = [
            (reference_valid == category).sum()
            for category in categories
        ]

        cur_counts = [
            (current_valid == category).sum()
            for category in categories
        ]

        # Previously unseen categories
        ref_counts.append(0)

        cur_counts.append(
            (~current_valid.isin(categories)).sum()
        )

    # Continuous features
    else:

        quantiles = np.linspace(
            0, 1, N_BINS + 1
        )

        bins = np.unique(
            reference_valid.quantile(quantiles)
        ).astype(float)

        bins[0] = -np.inf
        bins[-1] = np.inf

        ref_counts = np.histogram(
            reference_valid,
            bins=bins,
        )[0].tolist()

        cur_counts = np.histogram(
            current_valid,
            bins=bins,
        )[0].tolist()

    # Missing values as a separate category
    ref_counts.append(reference.isna().sum())
    cur_counts.append(current.isna().sum())

    ref_counts = np.array(
        ref_counts, dtype=float
    )

    cur_counts = np.array(
        cur_counts, dtype=float
    )

    ref_dist = ref_counts / ref_counts.sum()
    cur_dist = cur_counts / cur_counts.sum()

    ref_dist = np.maximum(ref_dist, EPSILON)
    cur_dist = np.maximum(cur_dist, EPSILON)

    ref_dist /= ref_dist.sum()
    cur_dist /= cur_dist.sum()

    psi = np.sum(
        (cur_dist - ref_dist)
        * np.log(cur_dist / ref_dist)
    )

    return float(psi)


def get_drift_status(psi):

    if psi >= 0.25:
        return "critical"

    if psi >= 0.1:
        return "warning"

    return "ok"


def evaluate_drift(reference, current):

    records = []

    for feature in reference.columns:

        psi = calculate_psi(
            reference[feature],
            current[feature],
        )

        records.append({
            "feature": feature,
            "psi": psi,
            "status": get_drift_status(psi),
            "reference_missing_pct": (
                reference[feature].isna().mean() * 100
            ),
            "current_missing_pct": (
                current[feature].isna().mean() * 100
            ),
        })

    return (
        pd.DataFrame(records)
        .sort_values("psi", ascending=False)
        .reset_index(drop=True)
    )


def save_report(results, scenario):

    results.to_csv(
        OUTPUT_DIR / f"drift_{scenario}.csv",
        index=False,
    )

    summary = {
        "scenario": scenario,
        "n_features": len(results),
        "ok_features": int(
            (results["status"] == "ok").sum()
        ),
        "warning_features": int(
            (results["status"] == "warning").sum()
        ),
        "critical_features": int(
            (results["status"] == "critical").sum()
        ),
        "drifted_features": (
            results[results["status"] != "ok"]
            .to_dict(orient="records")
        ),
    }

    with open(
        OUTPUT_DIR / f"drift_{scenario}.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(summary, file, indent=4)

    print(f"\nScenario: {scenario}")

    print(
        results[["feature", "psi", "status"]]
        .head(10)
        .to_string(index=False)
    )

    print(json.dumps(summary, indent=4))


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train = pd.read_parquet(TRAIN_PATH)
    test = pd.read_parquet(TEST_PATH)

    reference = train.drop(
        columns=[TARGET, GROUP]
    )

    current = test.drop(
        columns=[TARGET, GROUP]
    )

    # Baseline scenario
    baseline_results = evaluate_drift(
        reference,
        current,
    )

    save_report(
        baseline_results,
        "baseline",
    )

    # Artificial drift scenario
    shifted = current.copy()

    shifted["CONSTRUCTEDAREA"] = (
        shifted["CONSTRUCTEDAREA"] * 1.5
    )

    shifted["ROOMNUMBER"] = (
        shifted["ROOMNUMBER"] + 2
    )

    shifted["DISTANCE_TO_CITY_CENTER"] = (
        shifted["DISTANCE_TO_CITY_CENTER"] * 1.5
    )

    shifted_results = evaluate_drift(
        reference,
        shifted,
    )

    save_report(
        shifted_results,
        "simulated",
    )


if __name__ == "__main__":
    main()
