"""API router exports."""

from app.endpoints.face import router as face_router
from app.endpoints.health import router as health_router
from app.endpoints.pages import router as pages_router

__all__ = ["health_router", "face_router", "pages_router"]
