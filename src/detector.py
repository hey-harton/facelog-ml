"""Face detection and alignment/cropping helper using OpenCV Haar Cascade."""

from __future__ import annotations

import io
import os

import cv2
import numpy as np
from PIL import Image


class FaceDetectionError(Exception):
    """Domain error mapped to Laravel FaceVerifier HTTP status codes."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


class FaceDetector:
    """Detects exactly one face and crops it to 112x112 RGB."""

    def __init__(
        self,
        image_size: int = 112,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_face_size: int = 40,
        margin_ratio: float = 0.15,
    ) -> None:
        self.image_size = int(image_size)
        self.scale_factor = float(scale_factor)
        self.min_neighbors = int(min_neighbors)
        self.min_face_size = int(min_face_size)
        self.margin_ratio = float(margin_ratio)

        cascade_path = os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
        )
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade from: {cascade_path}")

    @staticmethod
    def decode_image(image_bytes: bytes) -> np.ndarray:
        """Decode raw image bytes into an RGB uint8 numpy array."""
        if not image_bytes:
            raise FaceDetectionError("invalid_image", "Empty image payload.")
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                rgb = img.convert("RGB")
                return np.asarray(rgb, dtype=np.uint8)
        except Exception as exc:
            raise FaceDetectionError("invalid_image", "Unable to decode image.") from exc

    def detect_and_crop(self, rgb_image: np.ndarray) -> np.ndarray:
        """Detect a single face, expand with margin, crop, and resize to image_size."""
        if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise FaceDetectionError("invalid_image", "Expected RGB image array.")

        h, w = rgb_image.shape[:2]
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_face_size, self.min_face_size),
        )

        if len(faces) == 0:
            raise FaceDetectionError("no_face", "No face detected in image.")
        if len(faces) > 1:
            raise FaceDetectionError(
                "multiple_faces", f"Detected {len(faces)} faces; expected exactly 1."
            )

        x, y, bw, bh = [int(v) for v in faces[0]]
        pad_x = int(round(bw * self.margin_ratio))
        pad_y = int(round(bh * self.margin_ratio))

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)

        crop = rgb_image[y1:y2, x1:x2]
        if crop.size == 0:
            raise FaceDetectionError("no_face", "Invalid face bounding box.")

        resized = cv2.resize(
            crop, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR
        )
        return np.asarray(resized, dtype=np.uint8)
