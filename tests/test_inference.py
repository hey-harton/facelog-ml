"""Smoke test for ONNX model loading, embedding shape, L2 norm, and cosine distance."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.detector import FaceDetector  # noqa: E402
from src.embedder import FaceEmbedder, cosine_distance  # noqa: E402
from src.pipeline import API_CONFIG  # noqa: E402


def test_onnx_embedder_output_shape_and_l2_norm() -> None:
    onnx_path = BASE_DIR / API_CONFIG["model"]["onnx_path"]
    embedder = FaceEmbedder(
        onnx_path=onnx_path,
        image_size=API_CONFIG["model"]["image_size"],
        norm_mean=API_CONFIG["model"]["norm_mean"],
        norm_std=API_CONFIG["model"]["norm_std"],
    )
    dummy_face = np.full((112, 112, 3), 128, dtype=np.uint8)
    vec = embedder.embed(dummy_face)
    assert vec.shape == (512,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-4)


def test_cosine_distance_bounds() -> None:
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    v3 = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    assert np.isclose(cosine_distance(v1, v1), 0.0, atol=1e-6)
    assert np.isclose(cosine_distance(v1, v2), 1.0, atol=1e-6)
    assert np.isclose(cosine_distance(v1, v3), 2.0, atol=1e-6)


def test_scrfd_anchor_grid_layout() -> None:
    detector = FaceDetector.__new__(FaceDetector)
    detector._anchor_cache = {}
    anchors = detector._get_anchors(2, 3, 8)
    expected = np.array(
        [
            [0, 0], [0, 0],
            [8, 0], [8, 0],
            [16, 0], [16, 0],
            [0, 8], [0, 8],
            [8, 8], [8, 8],
            [16, 8], [16, 8],
        ],
        dtype=np.float32,
    )
    assert anchors.shape == (12, 2)
    assert np.array_equal(anchors, expected)


if __name__ == "__main__":
    test_onnx_embedder_output_shape_and_l2_norm()
    test_cosine_distance_bounds()
    test_scrfd_anchor_grid_layout()
    print("Smoke test inference ONNX berhasil (512-D L2-normalized).")
