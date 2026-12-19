from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"

TRAIN_PATH = PROCESSED_DATA_DIR / "train.parquet"
VAL_PATH = PROCESSED_DATA_DIR / "val.parquet"
TEST_PATH = PROCESSED_DATA_DIR / "test.parquet"

RANDOM_STATE = 42

TARGET = "PRICE"
GROUP = "ASSETID"

CATEGORICAL_FEATURES = [
    "AMENITYID",
    "FLATLOCATIONID",
    "CADASTRALQUALITYID",
]

PRIMARY_METRIC = "mae"

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

MLFLOW_EXPERIMENT_NAME = "madrid-real-estate"

REGISTERED_MODEL_NAME = "madrid-price-predictor"

QUALITY_THRESHOLDS = {
    "mae": 60_000,
    "rmse": 140_000,
    "mape": 18.0,
    "r2": 0.90,
}

RAW_DATA_PATH = RAW_DATA_DIR / "madrid_sale.csv"

EXCLUDED_COLUMNS = [
    "PRICE",
    "UNITPRICE",
    "ASSETID",
    "PERIOD",
    "geometry",
    "CONSTRUCTIONYEAR",
]

TRAIN_SIZE = 0.7
VAL_SIZE = 0.15
TEST_SIZE = 0.15

GEO_BOUNDS = {
    "latitude_min": 40.2,
    "latitude_max": 40.7,
    "longitude_min": -4.0,
    "longitude_max": -3.4,
}