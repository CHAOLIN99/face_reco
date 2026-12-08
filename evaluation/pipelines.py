"""Embedding pipelines for dlib (model A) and HSFace300K (model B)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

# ArcFace 112×112 5-point template (YuNet landmark order).
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)
ALIGN_SIZE = 112
DEGENERATE_EPS = 1e-10

YUNET_SCORE_THRESHOLD = 0.9
YUNET_NMS_THRESHOLD = 0.3
# Fixed model input of the browser detector (web/src/detection/constants.ts).
YUNET_INPUT_SIZE = 640

# Per-image failure reasons (stored in the embedding cache and summary).
FAIL_NO_FACE = "no_face_detected"
FAIL_NOT_CENTRED = "centred_face_not_detected"
FAIL_ENCODING = "encoding_failed"


@dataclass(frozen=True)
class BoundingBox:
    x: float
    y: float
    width: float
    height: float

    @property
    def centre(self) -> tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)


@dataclass(frozen=True)
class DetectedFace:
    box: BoundingBox
    landmarks: np.ndarray | None  # (5, 2) or None for dlib HOG boxes
    score: float = 1.0


@dataclass(frozen=True)
class Letterbox:
    """Mirror of ``LetterboxInfo`` in ``web/src/detection/types.ts``."""

    original_width: int
    original_height: int
    scale: float
    content_width: int
    content_height: int


EmbedResult = tuple[np.ndarray | None, str | None]


class EmbeddingPipeline(Protocol):
    name: str
    higher_is_better: bool
    embedding_dim: int

    def embed_bgr(self, image_bgr: np.ndarray) -> EmbedResult:
        """Return ``(embedding, None)`` or ``(None, failure_reason)``."""


def compute_letterbox(
    original_width: int,
    original_height: int,
    target_width: int = YUNET_INPUT_SIZE,
    target_height: int = YUNET_INPUT_SIZE,
) -> Letterbox:
    """Port of ``computeLetterbox`` in ``web/src/detection/letterbox.ts``.

    Aspect-preserving scale; content drawn at top-left, padding bottom/right.
    ``Math.round`` rounds halves up, so use ``floor(x + 0.5)`` (not ``round``).
    """
    if original_width <= 0 or original_height <= 0:
        raise ValueError("Image dimensions must be positive")
    scale = min(target_width / original_width, target_height / original_height)
    return Letterbox(
        original_width=original_width,
        original_height=original_height,
        scale=scale,
        content_width=int(math.floor(original_width * scale + 0.5)),
        content_height=int(math.floor(original_height * scale + 0.5)),
    )


def letterbox_bgr(
    image_bgr: np.ndarray,
    target_width: int = YUNET_INPUT_SIZE,
    target_height: int = YUNET_INPUT_SIZE,
) -> tuple[np.ndarray, Letterbox]:
    """Draw the image into a black ``target`` canvas like ``preprocessImageBitmap``."""
    h, w = image_bgr.shape[:2]
    info = compute_letterbox(w, h, target_width, target_height)
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    canvas[: info.content_height, : info.content_width] = cv2.resize(
        image_bgr,
        (info.content_width, info.content_height),
        interpolation=cv2.INTER_LINEAR,
    )
    return canvas, info


def map_points_to_original(points: np.ndarray, info: Letterbox) -> np.ndarray:
    """Port of ``mapPointToOriginal``: divide by the drawn (rounded) content size."""
    pts = np.asarray(points, dtype=np.float64)
    sx = info.original_width / info.content_width
    sy = info.original_height / info.content_height
    return pts * np.array([sx, sy])


def choose_centre_closest_face(
    faces: list[DetectedFace],
    image_width: int,
    image_height: int,
) -> DetectedFace | None:
    """LFW labels the centred face: pick the box whose centre is closest to image centre.

    Returns None when there are no faces, or when that box does not contain the
    image centre (the centred face was missed; never fall back to a bystander).
    This rule is intentional and documented — never silently take the first detection.
    """
    if not faces:
        return None
    cx = image_width / 2.0
    cy = image_height / 2.0

    def dist2(face: DetectedFace) -> float:
        fx, fy = face.box.centre
        return (fx - cx) ** 2 + (fy - cy) ** 2

    chosen = min(faces, key=dist2)
    box = chosen.box
    if not (box.x <= cx <= box.x + box.width and box.y <= cy <= box.y + box.height):
        return None
    return chosen


def estimate_similarity_transform(
    src: np.ndarray,
    dst: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    """Umeyama least-squares similarity (rotation + uniform scale + translation).

    Mirrors ``web/src/recognition/align.ts`` ``estimateSimilarityTransform``.
    Reflections are rejected via the SVD sign correction.
    Returns ``(a, b, c, d, e, f)`` for ``x' = a·x + c·y + e``, ``y' = b·x + d·y + f``.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape:
        raise ValueError("Source and destination landmark counts must match")
    if src.ndim != 2 or src.shape[1] != 2:
        raise ValueError("Landmarks must have shape (N, 2)")
    n = src.shape[0]
    if n < 2:
        raise ValueError("Need at least two landmark pairs")

    mx, my = src.mean(axis=0)
    mxp, myp = dst.mean(axis=0)

    src_c = src - np.array([mx, my])
    dst_c = dst - np.array([mxp, myp])
    src_var = float(np.sum(src_c ** 2) / n)
    if src_var < DEGENERATE_EPS:
        raise ValueError("Degenerate landmarks: source variance too small")

    # Covariance of dst onto src (same layout as the TS port).
    c00 = float(np.sum(dst_c[:, 0] * src_c[:, 0]) / n)
    c01 = float(np.sum(dst_c[:, 0] * src_c[:, 1]) / n)
    c10 = float(np.sum(dst_c[:, 1] * src_c[:, 0]) / n)
    c11 = float(np.sum(dst_c[:, 1] * src_c[:, 1]) / n)

    u00, u01, u10, u11, s0, s1, v00, v01, v10, v11 = _svd2x2(c00, c01, c10, c11)
    det_u = u00 * u11 - u01 * u10
    det_v = v00 * v11 - v01 * v10
    det = det_u * det_v
    m1 = -1.0 if det < 0 else 1.0

    r00 = u00 * v00 + u01 * m1 * v01
    r01 = u00 * v10 + u01 * m1 * v11
    r10 = u10 * v00 + u11 * m1 * v01
    r11 = u10 * v10 + u11 * m1 * v11

    scale = (s0 + m1 * s1) / src_var
    if not np.isfinite(scale) or abs(scale) < DEGENERATE_EPS:
        raise ValueError("Degenerate landmarks: scale too small")

    e = mxp - scale * (r00 * mx + r01 * my)
    f = myp - scale * (r10 * mx + r11 * my)
    return (
        float(scale * r00),
        float(scale * r10),
        float(scale * r01),
        float(scale * r11),
        float(e),
        float(f),
    )


def transform_det(a: float, b: float, c: float, d: float) -> float:
    """Determinant of the linear part (should be > 0: no reflection)."""
    return a * d - b * c


def align_bgr_umeyama(
    image_bgr: np.ndarray,
    landmarks: np.ndarray,
) -> np.ndarray:
    """Warp BGR image to 112×112 with OpenCV (integer pixel-centre convention).

    ``cv2.warpAffine`` expects the forward map (src → dst) and inverts it
    internally unless ``WARP_INVERSE_MAP`` is set.
    """
    a, b, c, d, e, f = estimate_similarity_transform(landmarks, ARCFACE_TEMPLATE)
    # x' = a·x + c·y + e ; y' = b·x + d·y + f
    forward = np.array([[a, c, e], [b, d, f]], dtype=np.float64)
    return cv2.warpAffine(
        image_bgr,
        forward,
        (ALIGN_SIZE, ALIGN_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def bgr_aligned_to_tensor(aligned_bgr: np.ndarray) -> np.ndarray:
    """NCHW RGB float32 with (x/255 − 0.5)/0.5 normalisation."""
    if aligned_bgr.shape[0] != ALIGN_SIZE or aligned_bgr.shape[1] != ALIGN_SIZE:
        raise ValueError(f"Expected {ALIGN_SIZE}×{ALIGN_SIZE} aligned crop")
    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = (rgb / 255.0 - 0.5) / 0.5
    return np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        return v.astype(np.float32)
    return (v / n).astype(np.float32)


def decode_jpeg_bgr(jpeg_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode JPEG")
    return img


def _svd2x2(
    m00: float, m01: float, m10: float, m11: float
) -> tuple[float, float, float, float, float, float, float, float, float, float]:
    """Analytic SVD matching ``align.ts`` ``svd2x2``."""
    ata00 = m00 * m00 + m10 * m10
    ata01 = m00 * m01 + m10 * m11
    ata11 = m01 * m01 + m11 * m11

    trace = ata00 + ata11
    diff = ata00 - ata11
    disc = float(np.sqrt(max(diff * diff + 4 * ata01 * ata01, 0.0)))
    lambda0 = max((trace + disc) / 2.0, 0.0)
    lambda1 = max((trace - disc) / 2.0, 0.0)

    if abs(ata01) > DEGENERATE_EPS:
        v00 = lambda0 - ata11
        v10 = ata01
        n0 = float(np.hypot(v00, v10) or 1.0)
        v00 /= n0
        v10 /= n0
        v01 = lambda1 - ata11
        v11 = ata01
        n1 = float(np.hypot(v01, v11) or 1.0)
        v01 /= n1
        v11 /= n1
    elif ata00 >= ata11:
        v00, v10, v01, v11 = 1.0, 0.0, 0.0, 1.0
    else:
        v00, v10, v01, v11 = 0.0, 1.0, 1.0, 0.0

    if v00 * v11 - v01 * v10 < 0:
        v01 = -v01
        v11 = -v11

    s0 = float(np.sqrt(lambda0))
    s1 = float(np.sqrt(lambda1))

    if s0 > DEGENERATE_EPS:
        u00 = (m00 * v00 + m01 * v10) / s0
        u10 = (m10 * v00 + m11 * v10) / s0
    else:
        u00, u10 = 1.0, 0.0
    if s1 > DEGENERATE_EPS:
        u01 = (m00 * v01 + m01 * v11) / s1
        u11 = (m10 * v01 + m11 * v11) / s1
    else:
        u01, u11 = -u10, u00

    u_norm0 = float(np.hypot(u00, u10) or 1.0)
    u00 /= u_norm0
    u10 /= u_norm0
    u_norm1 = float(np.hypot(u01, u11) or 1.0)
    u01 /= u_norm1
    u11 /= u_norm1
    return u00, u01, u10, u11, s0, s1, v00, v01, v10, v11


class DlibPipeline:
    """Model A: same HOG detection + 128-d encodings as ``face_rec.py``."""

    name = "dlib"
    higher_is_better = False  # L2 distance
    embedding_dim = 128

    def __init__(self) -> None:
        try:
            import face_recognition
        except ImportError as exc:
            raise ImportError(
                "face_recognition/dlib is required for model A. "
                "Install into the eval venv, e.g. "
                "`CMAKE=/opt/homebrew/bin/cmake pip install face_recognition dlib`"
            ) from exc
        self._fr = face_recognition

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        locations = self._fr.face_locations(rgb, model="hog")
        faces: list[DetectedFace] = []
        for top, right, bottom, left in locations:
            faces.append(
                DetectedFace(
                    box=BoundingBox(
                        x=float(left),
                        y=float(top),
                        width=float(right - left),
                        height=float(bottom - top),
                    ),
                    landmarks=None,
                )
            )
        return faces

    def embed_bgr(self, image_bgr: np.ndarray) -> EmbedResult:
        h, w = image_bgr.shape[:2]
        faces = self.detect(image_bgr)
        if not faces:
            return None, FAIL_NO_FACE
        chosen = choose_centre_closest_face(faces, w, h)
        if chosen is None:
            return None, FAIL_NOT_CENTRED
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        top = int(round(chosen.box.y))
        left = int(round(chosen.box.x))
        bottom = int(round(chosen.box.y + chosen.box.height))
        right = int(round(chosen.box.x + chosen.box.width))
        encodings = self._fr.face_encodings(
            rgb, known_face_locations=[(top, right, bottom, left)]
        )
        if not encodings:
            return None, FAIL_ENCODING
        return np.asarray(encodings[0], dtype=np.float32), None


def embedder_io_dims(
    input_shape: list, output_shape: list, default: int = 512
) -> int:
    """Validate an embedder's 112×112 input and return its embedding dim."""
    if (
        len(input_shape) >= 2
        and all(isinstance(d, int) for d in input_shape[-2:])
        and list(input_shape[-2:]) != [ALIGN_SIZE, ALIGN_SIZE]
    ):
        raise ValueError(
            f"Embedder input must be {ALIGN_SIZE}×{ALIGN_SIZE}, got {input_shape}"
        )
    out_dim = output_shape[-1] if output_shape else None
    return out_dim if isinstance(out_dim, int) and out_dim > 0 else default


class HsFacePipeline:
    """Model B: YuNet detect → Umeyama align → HSFace300K ONNX embed (cosine)."""

    name = "hsface"
    higher_is_better = True
    embedding_dim = 512

    def __init__(
        self,
        yunet_path: Path,
        embedder_path: Path,
        score_threshold: float = YUNET_SCORE_THRESHOLD,
        nms_threshold: float = YUNET_NMS_THRESHOLD,
    ) -> None:
        import onnxruntime as ort

        self.yunet_path = Path(yunet_path)
        self.embedder_path = Path(embedder_path)
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self._detector = cv2.FaceDetectorYN.create(
            str(self.yunet_path),
            "",
            (YUNET_INPUT_SIZE, YUNET_INPUT_SIZE),
            score_threshold=float(score_threshold),
            nms_threshold=float(nms_threshold),
        )
        self._session = ort.InferenceSession(
            str(self.embedder_path),
            providers=["CPUExecutionProvider"],
        )
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if not inputs or not outputs:
            raise RuntimeError("HSFace ONNX model missing inputs/outputs")
        self._input_name = inputs[0].name
        self._output_name = outputs[0].name
        self.embedding_dim = embedder_io_dims(inputs[0].shape, outputs[0].shape)

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        """Detect on the 640×640 letterbox (as the browser does); return original coords."""
        canvas, info = letterbox_bgr(image_bgr)
        _retval, faces_mat = self._detector.detect(canvas)
        if faces_mat is None or len(faces_mat) == 0:
            return []
        out: list[DetectedFace] = []
        for row in faces_mat:
            x, y = map_points_to_original(np.array([row[0], row[1]]), info)
            bw, bh = map_points_to_original(np.array([row[2], row[3]]), info)
            landmarks = map_points_to_original(
                np.asarray(row[4:14], dtype=np.float64).reshape(5, 2), info
            )
            score = float(row[14]) if len(row) > 14 else 1.0
            out.append(
                DetectedFace(
                    box=BoundingBox(
                        x=float(x), y=float(y), width=float(bw), height=float(bh)
                    ),
                    landmarks=landmarks,
                    score=score,
                )
            )
        return out

    def embed_bgr(self, image_bgr: np.ndarray) -> EmbedResult:
        h, w = image_bgr.shape[:2]
        faces = self.detect(image_bgr)
        if not faces:
            return None, FAIL_NO_FACE
        chosen = choose_centre_closest_face(faces, w, h)
        if chosen is None:
            return None, FAIL_NOT_CENTRED
        if chosen.landmarks is None:
            return None, FAIL_ENCODING
        try:
            aligned = align_bgr_umeyama(image_bgr, chosen.landmarks)
        except ValueError:
            return None, FAIL_ENCODING
        tensor = bgr_aligned_to_tensor(aligned)
        outputs = self._session.run(
            [self._output_name], {self._input_name: tensor}
        )
        emb = np.asarray(outputs[0]).reshape(-1)
        return l2_normalize(emb), None


def default_model_paths(repo_root: Path) -> tuple[Path, Path]:
    models = repo_root / "web" / "public" / "models"
    return (
        models / "face_detection_yunet_2023mar.onnx",
        models / "face_embedding_r18_hsface20k_distill_int8.onnx",
    )
