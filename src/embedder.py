"""ONNX Runtime CPU face embedder and cosine distance calculation."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine distance (1 - cosine_similarity) clipped to [0.0, 2.0]."""
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-12:
        return 1.0
    sim = float(np.dot(va, vb) / denom)
    dist = 1.0 - sim
    return float(np.clip(dist, 0.0, 2.0))


class FaceEmbedder:
    """Loads an exported ArcFace/MobileFaceNet ONNX model and computes L2 embeddings."""

    def __init__(
        self,
        onnx_path: str | Path,
        image_size: int = 112,
        norm_mean: Sequence[float] = (0.5, 0.5, 0.5),
        norm_std: Sequence[float] = (0.5, 0.5, 0.5),
        intra_op_threads: int = 2,
        inter_op_threads: int = 1,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")

        self.image_size = int(image_size)
        self.mean = np.asarray(norm_mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(norm_std, dtype=np.float32).reshape(1, 1, 3)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(intra_op_threads)
        opts.inter_op_num_threads = int(inter_op_threads)

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, face_rgb: np.ndarray) -> np.ndarray:
        """Convert (H, W, 3) uint8 RGB face crop into (1, 3, H, W) float32 tensor."""
        if face_rgb.shape[:2] != (self.image_size, self.image_size):
            raise ValueError(
                f"Expected face shape ({self.image_size}, {self.image_size}, 3), got {face_rgb.shape}"
            )
        img = face_rgb.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        chw = np.transpose(img, (2, 0, 1))
        return np.expand_dims(chw, axis=0).astype(np.float32)

    def embed(self, face_rgb: np.ndarray) -> np.ndarray:
        """Run ONNX inference and return a 1-D L2-normalized float32 embedding."""
        tensor = self.preprocess(face_rgb)
        raw_out = self.session.run([self.output_name], {self.input_name: tensor})[0]
        vec = np.asarray(raw_out, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        return vec
