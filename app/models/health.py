"""Schemas for the health-check endpoint."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Service liveness and basic configuration status."""

    status: Literal["ok"]
    app_name: str
    version: str
    environment: str
    openai_configured: bool
