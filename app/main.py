"""FastAPI entrypoint for Facelog APTIVA Production API."""

from __future__ import annotations

import logging.config
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.endpoints import face_router, health_router, pages_router
from src.pipeline import API_CONFIG

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
LOG_CONF = BASE_DIR / "config" / "logging.conf"

if LOG_CONF.exists():
    logging.config.fileConfig(LOG_CONF, disable_existing_loggers=False)


def parse_cors_origins(raw: str | None = None) -> list[str]:
    """Parse comma-separated CORS origins while rejecting wildcard '*'."""
    source = (
        raw
        if raw is not None
        else os.getenv("CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000")
    )
    origins = [o.strip() for o in source.split(",") if o.strip() and o.strip() != "*"]
    return origins or ["http://localhost:8000", "http://127.0.0.1:8000"]


app = FastAPI(
    title=API_CONFIG.get("app_name", "Facelog APTIVA Production API"),
    version=API_CONFIG.get("version", "1.0.0"),
    description="MobileFaceNet ArcFace ONNX Face Recognition Service for APTIVA Backend",
    docs_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(pages_router)
app.include_router(health_router)
app.include_router(face_router)
