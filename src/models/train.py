
import time

import joblib
import pandas as pd
import numpy as np

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

from catboost import CatBoostRegressor

import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from src.config import (
    TRAIN_PATH,
    VAL_PATH,
    TARGET,
    GROUP,
    RANDOM_STATE,
    ARTIFACTS_DIR,
    MODELS_DIR,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
)

from src.features.preprocessing import build_preprocessor
from src.evaluation.metrics import calculate_metrics



def get_models() -> dict:

    return {
        "dummy": DummyRegressor(
            strategy="median"
        ),

        "ridge": Ridge(
            alpha=1.0
        ),

        "random_forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "catboost": CatBoostRegressor(
            iterations=500,
            depth=6,
            learning_rate=0.1,
            loss_function="RMSE",
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False
        ),

        "random_forest_log": TransformedTargetRegressor(
            regressor=RandomForestRegressor(
                n_estimators=100,
                max_depth=20,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ),
            func=np.log1p,
            inverse_func=np.expm1
        ),

        "catboost_log": TransformedTargetRegressor(
            regressor=CatBoostRegressor(
                iterations=500,
                depth=6,
                learning_rate=0.1,
                loss_function="RMSE",
                random_seed=RANDOM_STATE,
                verbose=False,
                allow_writing_files=False
            ),
            func=np.log1p,
            inverse_func=np.expm1
        ),
    }




def main():

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    train = pd.read_parquet(TRAIN_PATH)
    val = pd.read_parquet(VAL_PATH)

    features = [
        col for col in train.columns
        if col not in [TARGET, GROUP]
    ]

    X_train = train[features].astype("float64")
    y_train = train[TARGET]

    X_val = val[features].astype("float64")
    y_val = val[TARGET]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for name, model in get_models().items():

        print(f"\nTraining model: {name}")

        with mlflow.start_run(run_name=name) as run:

            pipeline = Pipeline([
                ("preprocessor", build_preprocessor(features)),
                ("model", model),
            ])

            # Log experiment parameters
            mlflow.log_params({
                "model_name": name,
                "random_state": RANDOM_STATE,
                "n_features": len(features),
                "train_rows": len(train),
                "val_rows": len(val),
                "target": TARGET,
                "split_strategy": "group_shuffle_split",
                "log_target": name.endswith("_log"),
            })

            # Log model hyperparameters
            mlflow.log_params({
                f"model__{key}": str(value)
                for key, value in model.get_params().items()
            })

            # Train model
            start = time.perf_counter()

            pipeline.fit(X_train, y_train)

            training_time = time.perf_counter() - start

            # Generate predictions
            start = time.perf_counter()

            predictions = pipeline.predict(X_val)

            inference_time = time.perf_counter() - start

            # Calculate metrics
            metrics = calculate_metrics(y_val, predictions)

            mlflow.log_metrics({
                f"val_{key}": value
                for key, value in metrics.items()
            })

            mlflow.log_metrics({
                "training_time_sec": training_time,
                "inference_time_sec": inference_time,
            })

            # Model input/output schema
            input_example = X_train.head(5)

            signature = infer_signature(
                X_train,
                predictions
                )

            # Save model to MLflow
            model_info = mlflow.sklearn.log_model( # type: ignore
                sk_model=pipeline,
                name="model",
                signature=signature,
                input_example=input_example,
                serialization_format="cloudpickle",
                )

            # Save feature metadata
            mlflow.log_dict(
                {
                    "features": features,
                    "target": TARGET,
                    "group": GROUP,
                },
                "feature_schema.json"
            )

            # Save local model
            model_path = MODELS_DIR / f"{name}.joblib"

            joblib.dump(pipeline, model_path)

            mlflow.log_metric(
                "model_size_mb",
                model_path.stat().st_size / 1024**2
            )

            result = {
                "model": name,
                **metrics,
                "training_time_sec": training_time,
                "inference_time_sec": inference_time,
                "run_id": run.info.run_id,
                "model_uri": model_info.model_uri,
            }

            results.append(result)

            print(pd.Series(result))

    results_df = (
        pd.DataFrame(results)
        .sort_values("mae")
        .reset_index(drop=True)
    )

    results_df.to_csv(
        ARTIFACTS_DIR / "model_comparison.csv",
        index=False
    )

    print("\nModel comparison:")
    print(results_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()