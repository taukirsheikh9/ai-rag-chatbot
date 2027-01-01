"""FastAPI application entry point."""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status

from app import __version__
from app.api.dependencies import Services, build_services
from app.api.errors import error_response, register_exception_handlers
from app.api.router import api_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging

logger = logging.getLogger(__name__)

# Allowance for multipart boundaries and headers on top of the file itself.
_MULTIPART_OVERHEAD_BYTES = 64 * 1024


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    """Build and configure the FastAPI application.

    Args:
        settings: Optional settings override (useful in tests). Defaults to
            the cached settings loaded from the environment.
        services: Optional prebuilt services (useful in tests). By default
            they are built at startup when OpenAI is configured.
    """
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Application starting",
            extra={
                "app_name": settings.app_name,
                "environment": settings.environment,
                "version": __version__,
            },
        )
        if app.state.services is None:
            if settings.openai_configured:
                app.state.services = build_services(settings)
            else:
                logger.warning(
                    "OPENAI_API_KEY is not set; document ingestion and chat will be unavailable."
                )
        yield
        logger.info("Application shutting down")

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Retrieval-Augmented Generation API for chatting with PDF documents.",
        lifespan=lifespan,
    )
    app.state.services = services
    app.dependency_overrides[get_settings] = lambda: settings
    register_exception_handlers(app)

    max_request_bytes = settings.max_upload_size_bytes + _MULTIPART_OVERHEAD_BYTES

    @app.middleware("http")
    async def reject_oversized_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # Fail fast on a declared oversized body instead of buffering it first.
        # The upload endpoint enforces the exact limit on the bytes it reads.
        content_length = request.headers.get("content-length", "")
        if content_length.isdigit() and int(content_length) > max_request_bytes:
            return error_response(
                status.HTTP_413_CONTENT_TOO_LARGE,
                "file_too_large",
                f"The request exceeds the maximum upload size of {settings.max_upload_size_mb} MB.",
            )
        return await call_next(request)

    app.include_router(api_router, prefix=settings.api_prefix)
    return app


app = create_app()
