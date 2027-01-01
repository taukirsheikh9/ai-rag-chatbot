"""Health-check endpoint."""

from fastapi import APIRouter

from app import __version__
from app.api.dependencies import SettingsDep
from app.models.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
async def health(settings: SettingsDep) -> HealthResponse:
    """Report that the service is running and whether OpenAI is configured."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=__version__,
        environment=settings.environment,
        openai_configured=settings.openai_configured,
    )
