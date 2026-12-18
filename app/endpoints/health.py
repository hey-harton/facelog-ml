"""Healthcheck endpoint."""

from fastapi import APIRouter

from app.schemas import HealthResponse
from src.pipeline import API_CONFIG

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model=API_CONFIG["model"]["name"],
        embedding_dim=int(API_CONFIG["model"]["embedding_dim"]),
        threshold=float(API_CONFIG["verification"]["threshold"]),
    )
