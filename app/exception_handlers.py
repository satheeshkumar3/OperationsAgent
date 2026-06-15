import logging
import traceback

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.exceptions import BackendServiceError

logger = logging.getLogger(__name__)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(BackendServiceError)
    async def handle_backend_service_error(request: Request, exc: BackendServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={
                "errorCode": "BACKEND_UNAVAILABLE",
                "message": exc.message,
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "errorCode": "VALIDATION_ERROR",
                "message": "Request validation failed.",
                "details": exc.errors(),
            },
        )

    @app.exception_handler(Exception)
    async def handle_unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        tb = traceback.format_exc()
        logger.error("Unhandled error on %s %s:\n%s", request.method, request.url.path, tb)
        return JSONResponse(
            status_code=500,
            content={
                "errorCode": "INTERNAL_ERROR",
                "message": "An unexpected error occurred. Please try again or contact support.",
            },
        )
