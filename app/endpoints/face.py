"""Face embedding and verification endpoints compatible with Laravel FaceVerifier."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.schemas import EmbedResponse, VerifyResponse
from src.detector import FaceDetectionError
from src.pipeline import API_CONFIG, get_pipeline

logger = logging.getLogger("facelog")
router = APIRouter(tags=["face"])


async def _read_validated_photo(photo: UploadFile) -> bytes:
    allowed_exts = {ext.lower() for ext in API_CONFIG.get("supported_extensions", [])}
    if photo.filename and allowed_exts:
        suffix = Path(photo.filename).suffix.lower()
        if suffix and suffix not in allowed_exts:
            raise HTTPException(status_code=400, detail="invalid_image")

    data = await photo.read()
    if not data:
        raise HTTPException(status_code=400, detail="invalid_image")

    max_bytes = int(API_CONFIG["server"].get("max_file_size_mb", 5)) * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail="file_too_large")
    return data


def _raise_detection_http_error(exc: FaceDetectionError) -> None:
    if exc.code == "invalid_image":
        raise HTTPException(status_code=400, detail="invalid_image") from exc
    if exc.code in {"no_face", "multiple_faces", "spoof"}:
        raise HTTPException(status_code=422, detail=exc.code) from exc
    raise HTTPException(status_code=422, detail="no_face") from exc


def _parse_embeddings(raw_embeddings: str) -> list[list[float]]:
    try:
        parsed: Any = json.loads(raw_embeddings)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="invalid_embeddings") from exc

    if not isinstance(parsed, list) or not parsed:
        raise HTTPException(status_code=400, detail="invalid_embeddings")

    vectors: list[list[float]] = []
    for item in parsed:
        if not isinstance(item, list) or not item:
            raise HTTPException(status_code=400, detail="invalid_embeddings")
        try:
            vectors.append([float(v) for v in item])
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="invalid_embeddings") from exc
    return vectors


@router.post("/embed", response_model=EmbedResponse)
async def embed(photo: UploadFile = File(...)) -> EmbedResponse:
    image_bytes = await _read_validated_photo(photo)
    pipeline = get_pipeline()
    try:
        embedding = pipeline.embed_bytes(image_bytes)
    except FaceDetectionError as exc:
        logger.info("Embed rejected: %s", exc.code)
        _raise_detection_http_error(exc)
    return EmbedResponse(embedding=embedding)


@router.post("/verify", response_model=VerifyResponse)
async def verify(
    photo: UploadFile = File(...),
    embeddings: str = Form(...),
) -> VerifyResponse:
    image_bytes = await _read_validated_photo(photo)
    ref_vectors = _parse_embeddings(embeddings)
    pipeline = get_pipeline()
    try:
        result = pipeline.verify_bytes(image_bytes, ref_vectors)
    except FaceDetectionError as exc:
        logger.info("Verify rejected: %s", exc.code)
        _raise_detection_http_error(exc)
    return VerifyResponse(**result)
