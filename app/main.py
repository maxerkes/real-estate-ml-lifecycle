
import logging

from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException

from app.model import ModelService

from app.schemas import (
    PredictRequest,
    PredictResponse,
    HealthResponse,
    VersionResponse,
)


SERVICE_VERSION = "1.0.0"

logger = logging.getLogger(__name__)

model_service = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):

    model_service.load()

    yield

    model_service.model = None


app = FastAPI(
    title="Madrid Real Estate Price Predictor",
    description=(
        "ML service for predicting historical residential "
        "real estate asking prices in Madrid, Spain."
    ),
    version=SERVICE_VERSION,
    lifespan=lifespan,
)


@app.get(
    "/health",
    response_model=HealthResponse,
)
def health():

    if not model_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded",
        )

    return HealthResponse(
        status="ok",
        model_loaded=True,
    )


@app.get(
    "/version",
    response_model=VersionResponse,
)
def version():

    if not model_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded",
        )

    return VersionResponse(
        service_version=SERVICE_VERSION,
        model_name=model_service.model_name,
        model_version=model_service.model_version,
        run_id=model_service.run_id,
        n_features=len(model_service.features),
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
)
def predict(request: PredictRequest):

    request_id = str(uuid4())

    if not model_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded",
        )

    try:
        prediction = model_service.predict(
            request.model_dump()
        )

    except Exception:
        logger.exception(
            "Prediction failed. request_id=%s",
            request_id,
        )

        raise HTTPException(
            status_code=500,
            detail={
                "message": "Prediction failed",
                "request_id": request_id,
            },
        )

    return PredictResponse(
        prediction=prediction,
        model_version=model_service.model_version,
        request_id=request_id,
    )
