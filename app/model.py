import math

import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow import MlflowClient

from src.config import (
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
)

from app.schemas import PredictRequest


class ModelService:

    def __init__(self):
        self.model = None
        self.model_name = REGISTERED_MODEL_NAME
        self.model_version = None
        self.run_id = None
        self.features = []

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self):

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

        client = MlflowClient()

        version = client.get_model_version_by_alias(
            name=self.model_name,
            alias="champion",
        )

        model_version = str(version.version)

        model_uri = (
            f"models:/{self.model_name}/{model_version}"
        )

        print(f"Loading model: {model_uri}")

        model = mlflow.sklearn.load_model(model_uri)

        features = list(model.feature_names_in_)

        expected_features = set(
            PredictRequest.model_fields.keys()
        )

        if set(features) != expected_features:
            raise RuntimeError(
                "API schema does not match model features"
            )

        self.model = model
        self.model_version = model_version
        self.run_id = version.run_id
        self.features = features

        print(
            f"Model loaded successfully: "
            f"{self.model_name}, "
            f"version {self.model_version}"
        )

    def predict(self, data: dict) -> float:

        if not self.is_loaded:
            raise RuntimeError("Model is not loaded")

        X = pd.DataFrame(
            [data],
            columns=self.features,
        ).astype("float64")

        prediction = float(self.model.predict(X)[0])

        if not math.isfinite(prediction) or prediction <= 0:
            raise RuntimeError("Invalid model prediction")

        return round(prediction, 2)
