
import logging

from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request

from app.middleware import register_middleware

from app.model import ModelService

from app.schemas import (
    PredictRequest,
    PredictResponse,
    HealthResponse,
    VersionResponse,
)


SERVICE_VERSION = "1.1.0"

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)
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
register_middleware(app, model_service)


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
        model_version=model_service.model_version, # type: ignore
        run_id=model_service.run_id, # type: ignore
        n_features=len(model_service.features),
    )



@app.post(
    "/predict",
    response_model=PredictResponse,
)
def predict(
    request: PredictRequest,
    http_request: Request,
):

    request_id = http_request.state.request_id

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
        model_version=model_service.model_version, # type: ignore
        request_id=request_id,
    )
