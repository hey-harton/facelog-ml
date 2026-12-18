"""API contract tests for /health, /embed, and /verify."""

from __future__ import annotations

import io
import json
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from src.detector import FaceDetectionError
from src.pipeline import get_pipeline

client = TestClient(app)


def _make_png_bytes(color: tuple[int, int, int] = (120, 140, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_root_testing_ui_returns_html() -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers.get("content-type", "")
    assert "Facelog APTIVA" in res.text

    docs_res = client.get("/docs")
    assert docs_res.status_code == 200
    assert "text/html" in docs_res.headers.get("content-type", "")
    assert "Facelog APTIVA" in docs_res.text

    css_res = client.get("/static/styles.css")
    assert css_res.status_code == 200
    js_res = client.get("/static/app.js")
    assert js_res.status_code == 200
    assert client.get("/favicon.ico").status_code == 200
    assert client.get("/static/assets/logo.svg").status_code == 200
    assert client.get("/static/assets/logo.png").status_code == 200


def test_health_endpoint() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["embedding_dim"] == 512


def test_embed_and_verify_match_and_reject() -> None:
    pipeline = get_pipeline()
    dummy_crop = np.full((112, 112, 3), 120, dtype=np.uint8)
    png_bytes = _make_png_bytes()

    with patch.object(pipeline.detector, "detect_and_crop", return_value=dummy_crop):
        embed_res = client.post(
            "/embed", files={"photo": ("face.png", png_bytes, "image/png")}
        )
        assert embed_res.status_code == 200
        emb = embed_res.json()["embedding"]
        assert len(emb) == 512

        verify_ok = client.post(
            "/verify",
            files={"photo": ("face.png", png_bytes, "image/png")},
            data={"embeddings": json.dumps([emb])},
        )
        assert verify_ok.status_code == 200
        assert verify_ok.json()["match"] is True
        assert verify_ok.json()["distance"] < 1e-4

        opposite = [-x for x in emb]
        verify_fail = client.post(
            "/verify",
            files={"photo": ("face.png", png_bytes, "image/png")},
            data={"embeddings": json.dumps([opposite])},
        )
        assert verify_fail.status_code == 200
        assert verify_fail.json()["match"] is False
        assert verify_fail.json()["distance"] > 1.5


def test_embed_error_codes_match_laravel_contract() -> None:
    pipeline = get_pipeline()
    png_bytes = _make_png_bytes()

    bad_res = client.post(
        "/embed", files={"photo": ("bad.png", b"not-an-image", "image/png")}
    )
    assert bad_res.status_code == 400
    assert bad_res.json()["detail"] == "invalid_image"

    with patch.object(
        pipeline.detector,
        "detect_and_crop",
        side_effect=FaceDetectionError("no_face"),
    ):
        no_face = client.post(
            "/embed", files={"photo": ("empty.png", png_bytes, "image/png")}
        )
        assert no_face.status_code == 422
        assert no_face.json()["detail"] == "no_face"

    with patch.object(
        pipeline.detector,
        "detect_and_crop",
        side_effect=FaceDetectionError("multiple_faces"),
    ):
        multi = client.post(
            "/embed", files={"photo": ("multi.png", png_bytes, "image/png")}
        )
        assert multi.status_code == 422
        assert multi.json()["detail"] == "multiple_faces"


def test_verify_invalid_embeddings_returns_400() -> None:
    png_bytes = _make_png_bytes()
    res = client.post(
        "/verify",
        files={"photo": ("face.png", png_bytes, "image/png")},
        data={"embeddings": "not-json"},
    )
    assert res.status_code == 400
    assert res.json()["detail"] == "invalid_embeddings"
