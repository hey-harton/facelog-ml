"""Face detection and 5-point ArcFace alignment using SCRFD det_500m.onnx."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

# Standard ArcFace 112x112 5-point facial landmark template (RGB)
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class FaceDetectionError(Exception):
    """Domain error mapped to Laravel FaceVerifier HTTP status codes."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, 0] + distance[:, i]
        py = points[:, 1] + distance[:, i + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1).reshape(-1, 5, 2)


def _nms(dets: np.ndarray, thresh: float) -> list[int]:
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-6)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


class FaceDetector:
    """Detects exactly one face with SCRFD det_500m.onnx and aligns it to 112x112 RGB."""

    _STRIDES = (8, 16, 32)
    _NUM_ANCHORS = 2

    def __init__(
        self,
        onnx_path: str | Path,
        image_size: int = 112,
        det_size: int = 640,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        intra_op_threads: int = 2,
        inter_op_threads: int = 1,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"Detector ONNX model not found: {self.onnx_path}")

        self.image_size = int(image_size)
        self.det_size = int(det_size)
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(intra_op_threads)
        opts.inter_op_num_threads = int(inter_op_threads)
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}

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

    def _get_anchors(self, feat_h: int, feat_w: int, stride: int) -> np.ndarray:
        key = (feat_h, feat_w, stride)
        if key not in self._anchor_cache:
            y, x = np.mgrid[:feat_h, :feat_w][:2]
            centers = np.stack([x, y], axis=-1).astype(np.float32) * float(stride)
            centers = np.stack([centers] * self._NUM_ANCHORS, axis=-2).reshape(-1, 2)
            self._anchor_cache[key] = centers
        return self._anchor_cache[key]

    def _detect(self, rgb_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = rgb_image.shape[:2]
        scale = min(self.det_size / float(w), self.det_size / float(h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        resized = cv2.resize(rgb_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.det_size, self.det_size, 3), dtype=np.uint8)
        canvas[:new_h, :new_w, :] = resized

        blob = (canvas.astype(np.float32) - 127.5) / 128.0
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

        outputs = self.session.run(None, {self.input_name: blob})
        fmc = len(self._STRIDES)

        scores_list: list[np.ndarray] = []
        bboxes_list: list[np.ndarray] = []
        kps_list: list[np.ndarray] = []

        for idx, stride in enumerate(self._STRIDES):
            scores = outputs[idx].reshape(-1)
            bbox_preds = outputs[idx + fmc] * float(stride)
            kps_preds = outputs[idx + fmc * 2] * float(stride)

            feat_h = self.det_size // stride
            feat_w = self.det_size // stride
            anchors = self._get_anchors(feat_h, feat_w, stride)

            pos_inds = np.where(scores >= self.score_threshold)[0]
            if pos_inds.size == 0:
                continue

            bboxes = _distance2bbox(anchors[pos_inds], bbox_preds[pos_inds]) / scale
            kps = _distance2kps(anchors[pos_inds], kps_preds[pos_inds]) / scale

            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes)
            kps_list.append(kps)

        if not scores_list:
            return np.empty((0, 5), dtype=np.float32), np.empty((0, 5, 2), dtype=np.float32)

        all_scores = np.concatenate(scores_list, axis=0)
        all_bboxes = np.concatenate(bboxes_list, axis=0)
        all_kps = np.concatenate(kps_list, axis=0)

        dets = np.hstack([all_bboxes, all_scores[:, np.newaxis]]).astype(np.float32)
        keep = _nms(dets, self.nms_threshold)
        return dets[keep], all_kps[keep]

    def _align_face(
        self, rgb_image: np.ndarray, bbox: np.ndarray, kps: np.ndarray
    ) -> np.ndarray:
        dst = ARCFACE_DST * (float(self.image_size) / 112.0)
        matrix, _ = cv2.estimateAffinePartial2D(
            kps.astype(np.float32), dst, method=cv2.LMEDS
        )
        if matrix is not None:
            aligned = cv2.warpAffine(
                rgb_image,
                matrix,
                (self.image_size, self.image_size),
                borderValue=0.0,
            )
            return np.asarray(aligned, dtype=np.uint8)

        h, w = rgb_image.shape[:2]
        x1 = max(0, int(round(float(bbox[0]))))
        y1 = max(0, int(round(float(bbox[1]))))
        x2 = min(w, int(round(float(bbox[2]))))
        y2 = min(h, int(round(float(bbox[3]))))
        crop = rgb_image[y1:y2, x1:x2]
        if crop.size == 0:
            raise FaceDetectionError("no_face", "Invalid face bounding box.")
        resized = cv2.resize(
            crop, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR
        )
        return np.asarray(resized, dtype=np.uint8)

    def detect_and_crop(self, rgb_image: np.ndarray) -> np.ndarray:
        """Detect a single face and align it using 5-point landmarks to image_size."""
        if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise FaceDetectionError("invalid_image", "Expected RGB image array.")

        dets, kps = self._detect(rgb_image)
        if len(dets) == 0:
            raise FaceDetectionError("no_face", "No face detected in image.")
        if len(dets) > 1:
            raise FaceDetectionError(
                "multiple_faces", f"Detected {len(dets)} faces; expected exactly 1."
            )

        return self._align_face(rgb_image, dets[0], kps[0])
