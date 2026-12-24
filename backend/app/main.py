from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.language_models.chat_models import BaseChatModel

from app.api import chat, documents, files, generate, memory, modalities, system
from app.config import Settings, get_settings
from app.container import build_container
from app.middleware.error_handlers import register_error_handlers
from app.middleware.rate_limit import RateLimitMiddleware
from app.middleware.request_context import RequestContextMiddleware
from app.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, **overrides) -> FastAPI:
    """App factory. `overrides` (answer_llm, router_llm, vision_llm, stt, tts, embedder, extra_tools)
    let tests inject fakes."""
    settings = settings or get_settings()
    setup_logging(settings.log_level)
    settings.validate_for_runtime()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container = await build_container(settings, **overrides)
        yield
        app.state.container.engine.dispose()

    app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
    app.dependency_overrides[get_settings] = lambda: settings
    # middleware order: last added = outermost. Request context must wrap rate limiting so 429s carry a request id.
    if settings.rate_limit_per_minute > 0:
        app.add_middleware(RateLimitMiddleware, limit_per_minute=settings.rate_limit_per_minute)
    app.add_middleware(
        CORSMiddleware, allow_origins=settings.cors_origin_list, allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"], expose_headers=["X-Request-ID"])
    app.add_middleware(RequestContextMiddleware)
    register_error_handlers(app)
    for r in (system.router, chat.router, files.router, modalities.router, documents.router, memory.router, generate.router):
        app.include_router(r)
    return app
