"""In-memory sliding-window rate limiter (per client IP and per API key).

Single-process only: with several workers/replicas each keeps its own window, so the effective limit
is multiplied; use a shared store (Redis) for strict global limits. Behind a reverse proxy, configure
the proxy to pass the real client IP (e.g. uvicorn --proxy-headers).
"""
from __future__ import annotations

import hashlib
import time
from collections import defaultdict, deque

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.utils.logging import request_id_ctx

EXEMPT = {"/api/health"}


class SlidingWindow:
    def __init__(self, limit: int, window_s: float = 60.0, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window_s, clock
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> float | None:
        """Returns None if allowed, else seconds until the oldest hit expires."""
        now = self.clock()
        q = self.hits[key]
        while q and now - q[0] >= self.window:
            q.popleft()
        if len(q) >= self.limit:
            return max(0.1, self.window - (now - q[0]))
        q.append(now)
        if len(self.hits) > 10_000:  # bound memory: drop idle keys
            for k in [k for k, v in self.hits.items() if not v or now - v[-1] >= self.window]:
                self.hits.pop(k, None)
        return None


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, limit_per_minute: int):
        super().__init__(app)
        self.window = SlidingWindow(limit_per_minute)

    async def dispatch(self, request: Request, call_next):
        if request.url.path in EXEMPT or request.method == "OPTIONS":
            return await call_next(request)
        ip = request.client.host if request.client else "unknown"
        keys = [f"ip:{ip}"]
        if api_key := request.headers.get("x-api-key"):
            keys.append("key:" + hashlib.sha256(api_key.encode()).hexdigest()[:16])
        for k in keys:
            retry = self.window.check(k)
            if retry is not None:
                rid = getattr(request.state, "request_id", None) or request_id_ctx.get()
                return JSONResponse(
                    status_code=429, headers={"Retry-After": str(int(retry) + 1), "X-Request-ID": rid},
                    content={"error": "rate_limited", "message": "Too many requests. Slow down.",
                             "request_id": rid, "details": {"retry_after_s": round(retry, 1)}})
        return await call_next(request)
