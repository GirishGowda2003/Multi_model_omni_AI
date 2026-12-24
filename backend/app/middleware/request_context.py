from __future__ import annotations

import logging
import re
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from app.utils.logging import request_id_ctx

logger = logging.getLogger("omni.access")
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns a request id (honouring a well-formed inbound X-Request-ID) and logs each request."""

    async def dispatch(self, request: Request, call_next):
        inbound = request.headers.get("x-request-id", "")
        rid = inbound if _SAFE_ID.match(inbound) else uuid.uuid4().hex
        token = request_id_ctx.set(rid)
        request.state.request_id = rid
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            ms = (time.perf_counter() - start) * 1000
            logger.info("%s %s %.1fms", request.method, request.url.path, ms)
            request_id_ctx.reset(token)
        response.headers["X-Request-ID"] = rid
        return response
