import json
import logging
import time

from datetime import datetime, timezone
from uuid import uuid4

from fastapi import Request


logger = logging.getLogger("ml_service.requests")


def register_middleware(app, model_service):

    @app.middleware("http")
    async def log_requests(request: Request, call_next):

        request_id = str(uuid4())

        request.state.request_id = request_id

        start_time = time.perf_counter()

        status_code = 500

        try:

            response = await call_next(request)

            status_code = response.status_code

            response.headers["X-Request-ID"] = request_id

            return response

        finally:

            latency_ms = (
                time.perf_counter() - start_time
            ) * 1000

            log_record = {
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "event": "http_request",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "latency_ms": round(latency_ms, 3),
                "model_version": model_service.model_version,
            }

            logger.info(json.dumps(log_record))
