
import json

import pandas as pd

from sklearn.model_selection import GroupShuffleSplit

from src.config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    RANDOM_STATE,
    TARGET,
    GROUP,
    EXCLUDED_COLUMNS,
    TRAIN_SIZE,
    VAL_SIZE,
    TEST_SIZE,
    GEO_BOUNDS,
)


def load_data() -> pd.DataFrame:

    df = pd.read_csv(
        RAW_DATA_PATH,
        index_col=False
    )

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:

    df = df.drop_duplicates().copy()

    valid_mask = (
        (df[TARGET] > 0)
        & (df["CONSTRUCTEDAREA"] > 0)
        & (df["ROOMNUMBER"] >= 0)
        & (df["BATHNUMBER"] >= 0)
        & df[GROUP].notna()
        & df["LATITUDE"].between(
            GEO_BOUNDS["latitude_min"],
            GEO_BOUNDS["latitude_max"]
        )
        & df["LONGITUDE"].between(
            GEO_BOUNDS["longitude_min"],
            GEO_BOUNDS["longitude_max"]
        )
    )

    df = df.loc[valid_mask].copy()

    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame) -> dict:

    splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=TRAIN_SIZE,
        random_state=RANDOM_STATE
    )

    train_idx, temp_idx = next(
        splitter.split(df, groups=df[GROUP])
    )

    train = df.iloc[train_idx].copy()
    temp = df.iloc[temp_idx].copy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=VAL_SIZE / (VAL_SIZE + TEST_SIZE),
        random_state=RANDOM_STATE
    )

    val_idx, test_idx = next(
        splitter.split(temp, groups=temp[GROUP])
    )

    val = temp.iloc[val_idx].copy()
    test = temp.iloc[test_idx].copy()

    return {
        "train": train,
        "val": val,
        "test": test,
    }


def validate_splits(splits: dict, total_rows: int):

    train_groups = set(splits["train"][GROUP])
    val_groups = set(splits["val"][GROUP])
    test_groups = set(splits["test"][GROUP])

    if (
        train_groups & val_groups
        or train_groups & test_groups
        or val_groups & test_groups
    ):
        raise RuntimeError("Data leakage detected")

    if sum(map(len, splits.values())) != total_rows:
        raise RuntimeError("Incorrect split sizes")

    if any(data.empty for data in splits.values()):
        raise RuntimeError("Empty data split")

    print("All split checks passed")


def main():

    df = load_data()

    raw_rows = len(df)

    print("Raw rows:", raw_rows)

    df = clean_data(df)

    print("Clean rows:", len(df))
    print("Removed rows:", raw_rows - len(df))

    features = [
        col for col in df.columns
        if col not in EXCLUDED_COLUMNS
    ]

    splits = split_data(df)

    validate_splits(splits, len(df))

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "raw_rows": raw_rows,
        "clean_rows": len(df),
        "removed_rows": raw_rows - len(df),
        "n_features": len(features),
        "features": features,
        "random_state": RANDOM_STATE,
        "split_strategy": "group_shuffle_split",
        "splits": {},
    }

    for name, data in splits.items():

        data[features + [TARGET, GROUP]].to_parquet(
            PROCESSED_DATA_DIR / f"{name}.parquet",
            index=False
        )

        report["splits"][name] = {
            "rows": len(data),
            "unique_assets": data[GROUP].nunique(),
            "mean_price": float(data[TARGET].mean()),
            "median_price": float(data[TARGET].median()),
        }

    with open(
        ARTIFACTS_DIR / "data_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
