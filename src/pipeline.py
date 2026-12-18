"""Configuration loader and end-to-end face recognition pipeline."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.detector import FaceDetector
from src.embedder import FaceEmbedder, cosine_distance

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "api_config.json"

try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass


def load_api_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load config/api_config.json and apply environment variable overrides."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    if env_model := os.getenv("FACE_MODEL_PATH"):
        cfg["model"]["onnx_path"] = env_model
    if env_det := os.getenv("FACE_DETECTOR_PATH"):
        cfg["detector"]["onnx_path"] = env_det
    if env_thresh := os.getenv("FACE_THRESHOLD"):
        cfg["verification"]["threshold"] = float(env_thresh)
    if env_max_mb := os.getenv("FACE_MAX_FILE_SIZE_MB"):
        cfg["server"]["max_file_size_mb"] = int(env_max_mb)
    return cfg


API_CONFIG: dict[str, Any] = load_api_config()


class FacePipeline:
    """Orchestrates SCRFD face detection, 5-point alignment, ONNX embedding, and verification."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or API_CONFIG
        model_cfg = self.cfg["model"]
        det_cfg = self.cfg["detector"]
        ver_cfg = self.cfg["verification"]

        onnx_path = Path(model_cfg["onnx_path"])
        if not onnx_path.is_absolute():
            onnx_path = BASE_DIR / onnx_path

        det_onnx_path = Path(det_cfg["onnx_path"])
        if not det_onnx_path.is_absolute():
            det_onnx_path = BASE_DIR / det_onnx_path

        self.threshold = float(ver_cfg["threshold"])
        self.detector = FaceDetector(
            onnx_path=det_onnx_path,
            image_size=model_cfg["image_size"],
            det_size=det_cfg.get("det_size", 640),
            score_threshold=det_cfg.get("score_threshold", 0.5),
            nms_threshold=det_cfg.get("nms_threshold", 0.4),
            intra_op_threads=model_cfg.get("onnx_intra_op_threads", 2),
            inter_op_threads=model_cfg.get("onnx_inter_op_threads", 1),
        )
        self.embedder = FaceEmbedder(
            onnx_path=onnx_path,
            image_size=model_cfg["image_size"],
            norm_mean=model_cfg["norm_mean"],
            norm_std=model_cfg["norm_std"],
            intra_op_threads=model_cfg.get("onnx_intra_op_threads", 2),
            inter_op_threads=model_cfg.get("onnx_inter_op_threads", 1),
        )

    def embed_bytes(self, image_bytes: bytes) -> list[float]:
        """Extract a 512-D L2-normalized embedding vector from raw image bytes."""
        rgb = self.detector.decode_image(image_bytes)
        face_crop = self.detector.detect_and_crop(rgb)
        vec = self.embedder.embed(face_crop)
        return [float(x) for x in vec.tolist()]

    def verify_bytes(
        self,
        image_bytes: bytes,
        reference_embeddings: Sequence[Sequence[float]],
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Compare probe photo against reference embeddings using minimum cosine distance."""
        if not reference_embeddings:
            raise ValueError("reference_embeddings must not be empty.")

        probe = np.asarray(self.embed_bytes(image_bytes), dtype=np.float32)
        best_distance = min(
            cosine_distance(probe, np.asarray(ref, dtype=np.float32))
            for ref in reference_embeddings
        )
        active_threshold = self.threshold if threshold is None else float(threshold)
        return {
            "match": bool(best_distance <= active_threshold),
            "distance": float(best_distance),
            "threshold": active_threshold,
        }


_pipeline_lock = threading.Lock()
_pipeline_instance: FacePipeline | None = None


def get_pipeline() -> FacePipeline:
    """Thread-safe lazy singleton for FacePipeline."""
    global _pipeline_instance
    if _pipeline_instance is None:
        with _pipeline_lock:
            if _pipeline_instance is None:
                _pipeline_instance = FacePipeline(API_CONFIG)
    return _pipeline_instance
