from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.schemas.common import ErrorResponse
from app.utils.errors import OmniError
from app.utils.logging import request_id_ctx

logger = logging.getLogger(__name__)


def _json(request: Request, status: int, error: str, message: str, details: dict | None = None) -> JSONResponse:
    # The generic Exception handler runs outside the middleware, where the contextvar is already
    # reset, so prefer the id stored on request.state.
    rid = getattr(request.state, "request_id", None) or request_id_ctx.get()
    body = ErrorResponse(error=error, message=message, request_id=rid, details=details or {})
    return JSONResponse(status_code=status, content=body.model_dump(), headers={"X-Request-ID": rid})


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(OmniError)
    async def _omni(request: Request, exc: OmniError):
        return _json(request, exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        errs = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return _json(request, 422, "validation_error", "Request validation failed.", {"errors": errs})

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        logger.exception("Unhandled error")
        return _json(request, 500, "internal_error", "An unexpected error occurred.")
