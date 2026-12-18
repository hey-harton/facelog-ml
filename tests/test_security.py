"""Security and input validation tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app, parse_cors_origins
from src.pipeline import API_CONFIG

client = TestClient(app)


def test_parse_cors_origins_rejects_wildcard() -> None:
    origins = parse_cors_origins("*, https://aptiva.example.com")
    assert "*" not in origins
    assert origins == ["https://aptiva.example.com"]


def test_empty_upload_rejected_with_400() -> None:
    res = client.post("/embed", files={"photo": ("empty.jpg", b"", "image/jpeg")})
    assert res.status_code == 400
    assert res.json()["detail"] == "invalid_image"


def test_oversized_upload_rejected_with_413() -> None:
    max_bytes = int(API_CONFIG["server"]["max_file_size_mb"]) * 1024 * 1024
    oversized = b"x" * (max_bytes + 1)
    res = client.post("/embed", files={"photo": ("big.jpg", oversized, "image/jpeg")})
    assert res.status_code == 413
    assert res.json()["detail"] == "file_too_large"
