#!/usr/bin/env python3
"""Export Vec2Face HSFace300K (IResNet-50) to ONNX and shrink it for ORT-web.

Downloads stay under ~/face_reco_models/ (never the repo). The shipped model is
copied into web/public/models/ when acceptance passes.

Acceptance (held-out aligned crops): mean cosine(fp32, candidate) ≥ 0.99,
min ≥ 0.98, file size < 50 MB, and the model must load/run under onnxruntime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from onnx import helper, numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from iresnet import iresnet

REPO_ID = "BooBooWu/Vec2Face"
WEIGHTS_REPO_PATH = "fr_weights/hsface300k.pth"
ASSET_REPO_PATH = "asset/random-id.png"
EXPECTED_PTH_SHA256 = (
    "3c66ec70848cdc9a5d75a9fc4476cecc5789ce295c875f36a28300b742ddead7"
)
EXPECTED_ASSET_SHA256 = (
    "77b71b6778c192f66310d9397d86e1a9495574b96e89cb7252b1e0c137b7f285"
)

ARCFACE_5POINT = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

DEFAULT_MODELS_DIR = Path.home() / "face_reco_models" / "vec2face"
DEFAULT_CROPS_DIR = Path.home() / "face_reco_models" / "crops"
YUNET_REL = Path("web/public/models/face_detection_yunet_2023mar.onnx")
ACCEPT_MEAN = 0.99
ACCEPT_MIN = 0.98
MAX_SHIP_BYTES = 50_000_000
FLIP_RETRIEVAL_MIN = 0.95


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_sha256(path: Path, expected: str, label: str) -> str:
    got = sha256_file(path)
    if got != expected:
        raise RuntimeError(
            f"SHA-256 mismatch for {label} at {path}: got {got}, expected {expected}"
        )
    return got


def lookup_repo_revision(repo_id: str) -> str:
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo_id)
    sha = getattr(info, "sha", None)
    if not sha or not isinstance(sha, str):
        raise RuntimeError(f"Could not resolve commit SHA for Hugging Face repo {repo_id}")
    return sha


def download_assets(models_dir: Path, revision: str) -> tuple[Path, Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    weights = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=WEIGHTS_REPO_PATH,
            local_dir=str(models_dir),
            revision=revision,
        )
    )
    asset = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=ASSET_REPO_PATH,
            local_dir=str(models_dir),
            revision=revision,
        )
    )
    return weights, asset


def inspect_and_load_state(weights_path: Path) -> tuple[dict[str, torch.Tensor], dict]:
    raw = torch.load(weights_path, map_location="cpu", weights_only=True)
    meta: dict = {"raw_type": type(raw).__name__}

    if isinstance(raw, dict):
        for key in ("state_dict", "model", "net", "backbone", "ema"):
            if key in raw and isinstance(raw[key], dict):
                meta["wrapper_key"] = key
                raw = raw[key]
                break
        else:
            tensor_vals = sum(1 for v in raw.values() if torch.is_tensor(v))
            meta["top_level_keys"] = sorted(str(k) for k in raw.keys())[:40]
            meta["tensor_value_count"] = tensor_vals
            if tensor_vals == 0:
                raise RuntimeError(
                    f"Unrecognised checkpoint layout; keys={list(raw.keys())[:30]}"
                )

    if not isinstance(raw, dict):
        raise RuntimeError(f"Expected dict state dict, got {type(raw)}")

    sample_keys = sorted(raw.keys())
    meta["num_keys"] = len(sample_keys)
    meta["sample_keys"] = sample_keys[:30]
    meta["has_module_prefix"] = any(k.startswith("module.") for k in sample_keys)
    meta["attn_keys"] = [k for k in sample_keys if ".attn." in k]

    cleaned: dict[str, torch.Tensor] = {}
    stripped_module = 0
    dropped: list[str] = []
    for k, v in raw.items():
        if not torch.is_tensor(v):
            dropped.append(f"{k} (non-tensor)")
            continue
        name = k[7:] if k.startswith("module.") else k
        if name != k:
            stripped_module += 1
        head_prefixes = (
            "fc_scale",
            "kernel",
            "weight_norm",
            "margin",
            "head.",
            "classifier",
            "loss",
        )
        if any(name.startswith(p) or name == p for p in head_prefixes):
            dropped.append(name)
            continue
        cleaned[name] = v

    meta["stripped_module_prefix_count"] = stripped_module
    meta["dropped_keys"] = dropped
    meta["cleaned_key_count"] = len(cleaned)
    meta["cleaned_sample_keys"] = sorted(cleaned.keys())[:30]
    return cleaned, meta


def build_model(state: dict[str, torch.Tensor]) -> torch.nn.Module:
    model = iresnet("50", dropout=0.4, num_features=512, fp16=False, mode="se")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def embed_torch(model: torch.nn.Module, crop_rgb: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(preprocess_rgb(crop_rgb))
    with torch.no_grad():
        emb = model(x).numpy()
    return l2_normalize(emb.reshape(1, -1).astype(np.float64))[0]


def flip_identity_sanity(
    embed_one, crop_paths: list[Path]
) -> dict[str, float]:
    """Flip-vs-other retrieval: same-crop horizontal flip should beat all others.

    ``embed_one`` takes an RGB uint8 HxWx3 array and returns an L2-normalised
    1-D embedding.
    """
    if len(crop_paths) < 2:
        raise RuntimeError("Need ≥2 crops for flip-identity sanity")

    rgbs: list[np.ndarray] = []
    for p in crop_paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read crop {p}")
        rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    embs = [embed_one(rgb) for rgb in rgbs]
    flip_embs = [embed_one(np.ascontiguousarray(rgb[:, ::-1, :])) for rgb in rgbs]

    flip_sims: list[float] = []
    other_sims: list[float] = []
    flip_wins = 0
    n = len(rgbs)
    for i in range(n):
        flip_sim = float(np.dot(embs[i], flip_embs[i]))
        flip_sims.append(flip_sim)
        others = [float(np.dot(embs[i], embs[j])) for j in range(n) if j != i]
        other_sims.extend(others)
        if flip_sim > max(others):
            flip_wins += 1

    return {
        "n": float(n),
        "mean_flip_similarity": float(np.mean(flip_sims)),
        "mean_other_similarity": float(np.mean(other_sims)),
        "max_other_similarity": float(np.max(other_sims)),
        "flip_retrieval_fraction": flip_wins / n,
    }


def export_onnx(model: torch.nn.Module, out_path: Path, opset: int = 17) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 112, 112, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={
            "input": {0: "batch"},
            "embedding": {0: "batch"},
        },
    )
    onnx.checker.check_model(onnx.load(str(out_path)))


def torch_vs_ort_max_abs(
    model: torch.nn.Module, onnx_path: Path, n: int = 4, seed: int = 0
) -> float:
    rng = np.random.default_rng(seed)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_abs = 0.0
    model.eval()
    with torch.no_grad():
        for _ in range(n):
            arr = rng.standard_normal((1, 3, 112, 112), dtype=np.float32)
            arr = np.clip(arr * 0.5, -1.0, 1.0).astype(np.float32)
            t_out = model(torch.from_numpy(arr)).numpy()
            o_out = session.run(None, {"input": arr})[0]
            max_abs = max(max_abs, float(np.max(np.abs(t_out - o_out))))
    return max_abs


def detect_and_align(
    image_bgr: np.ndarray,
    yunet_path: Path,
    score_threshold: float = 0.9,
) -> tuple[list[np.ndarray], np.ndarray | None]:
    h, w = image_bgr.shape[:2]
    detector = cv2.FaceDetectorYN.create(
        str(yunet_path),
        "",
        (w, h),
        score_threshold=score_threshold,
        nms_threshold=0.3,
        top_k=5000,
    )
    _, faces = detector.detect(image_bgr)
    crops: list[np.ndarray] = []
    if faces is None:
        return crops, None

    for face in faces:
        lm = face[4:14].reshape(5, 2).astype(np.float32)
        # ArcFace template: image-left eye first (= subject's right = YuNet index 0)
        M, _ = cv2.estimateAffinePartial2D(lm, ARCFACE_5POINT, method=cv2.LMEDS)
        if M is None:
            continue
        warped = cv2.warpAffine(image_bgr, M, (112, 112), borderValue=0.0)
        rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
        crops.append(rgb)
    return crops, faces


def preprocess_rgb(crop_rgb: np.ndarray) -> np.ndarray:
    x = crop_rgb.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = np.transpose(x, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(x, dtype=np.float32)


def l2_normalize(v: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, eps)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a_n = l2_normalize(a.reshape(1, -1).astype(np.float64))[0]
    b_n = l2_normalize(b.reshape(1, -1).astype(np.float64))[0]
    return float(np.dot(a_n, b_n))


class CropCalibrationReader(CalibrationDataReader):
    def __init__(self, crop_paths: list[Path]):
        self._paths = crop_paths
        self._iter: Iterator[dict[str, np.ndarray]] | None = None

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._iter is None:
            self._iter = self._generator()
        return next(self._iter, None)

    def _generator(self) -> Iterator[dict[str, np.ndarray]]:
        for p in self._paths:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read crop {p}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            yield {"input": preprocess_rgb(rgb)}

    def rewind(self) -> None:
        self._iter = None


def run_embeddings(session: ort.InferenceSession, crop_paths: list[Path]) -> np.ndarray:
    outs = []
    for p in crop_paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read crop {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        emb = session.run(None, {"input": preprocess_rgb(rgb)})[0]
        outs.append(l2_normalize(emb.reshape(1, -1).astype(np.float64))[0])
    return np.stack(outs, axis=0)


def nearest_neighbour_agreement(fp32: np.ndarray, quant: np.ndarray) -> float:
    n = fp32.shape[0]
    if n < 2:
        return 1.0
    agree = 0
    for i in range(n):
        sims_f = fp32 @ fp32[i]
        sims_q = quant @ quant[i]
        sims_f = sims_f.copy()
        sims_q = sims_q.copy()
        sims_f[i] = -np.inf
        sims_q[i] = -np.inf
        if int(np.argmax(sims_f)) == int(np.argmax(sims_q)):
            agree += 1
    return agree / n


def evaluate_pair(
    fp32_session: ort.InferenceSession,
    other_session: ort.InferenceSession,
    heldout: list[Path],
) -> dict:
    e_fp = run_embeddings(fp32_session, heldout)
    e_ot = run_embeddings(other_session, heldout)
    cosines = [cosine_sim(e_fp[i], e_ot[i]) for i in range(len(heldout))]
    return {
        "n": len(heldout),
        "mean_cosine": float(np.mean(cosines)),
        "min_cosine": float(np.min(cosines)),
        "nn_agreement": nearest_neighbour_agreement(e_fp, e_ot),
        "cosines": cosines,
    }


def meets_acceptance(metrics: dict, size_bytes: int) -> bool:
    return (
        metrics["mean_cosine"] >= ACCEPT_MEAN
        and metrics["min_cosine"] >= ACCEPT_MIN
        and size_bytes < MAX_SHIP_BYTES
    )


def quantize_static_int8(
    fp32_path: Path, calib_crops: list[Path], out_path: Path
) -> Path:
    pre_path = out_path.with_name(out_path.stem + "_pre.onnx")
    quant_pre_process(str(fp32_path), str(pre_path), skip_optimization=False)
    reader = CropCalibrationReader(calib_crops)
    quantize_static(
        model_input=str(pre_path),
        model_output=str(out_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        calibrate_method=CalibrationMethod.Entropy,
    )
    pre_path.unlink(missing_ok=True)
    return out_path


def quantize_weight_only_int8(fp32_path: Path, out_path: Path) -> Path:
    """Per-channel INT8 weights + DequantizeLinear; activations stay fp32.

    Full static INT8 QDQ on this R50 falls below the cosine acceptance bar.
    Weight-only QDQ keeps size under 50 MB while matching fp32 embeddings.
    """
    model = onnx.load(str(fp32_path))
    inits = {init.name: init for init in model.graph.initializer}
    weight_names: set[str] = set()
    for node in model.graph.node:
        if node.op_type in ("Conv", "Gemm", "MatMul") and len(node.input) >= 2:
            w_name = node.input[1]
            if w_name in inits:
                weight_names.add(w_name)

    kept = [init for init in model.graph.initializer if init.name not in weight_names]
    new_inits: list = []
    rename: dict[str, str] = {}
    dq_nodes: list = []

    for name in sorted(weight_names):
        init = inits[name]
        arr = numpy_helper.to_array(init).astype(np.float32)
        channels = arr.shape[0]
        flat = arr.reshape(channels, -1)
        max_abs = np.maximum(np.max(np.abs(flat), axis=1), 1e-12).astype(np.float32)
        scale = (max_abs / 127.0).astype(np.float32)
        q = np.clip(np.round(flat / scale[:, None]), -128, 127).astype(np.int8)
        q = q.reshape(arr.shape)

        q_name = f"{name}_q"
        s_name = f"{name}_scale"
        z_name = f"{name}_zp"
        dq_out = f"{name}_dq"
        new_inits.extend(
            [
                numpy_helper.from_array(q, q_name),
                numpy_helper.from_array(scale, s_name),
                numpy_helper.from_array(np.zeros(channels, dtype=np.int8), z_name),
            ]
        )
        dq_nodes.append(
            helper.make_node(
                "DequantizeLinear",
                inputs=[q_name, s_name, z_name],
                outputs=[dq_out],
                name=f"{name}_DequantizeLinear",
                axis=0,
            )
        )
        rename[name] = dq_out

    for node in model.graph.node:
        node.input[:] = [rename.get(inp, inp) for inp in node.input]

    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    model.graph.initializer.extend(new_inits)
    for dq in reversed(dq_nodes):
        model.graph.node.insert(0, dq)

    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    return out_path


def try_fp16(fp32_path: Path, out_path: Path) -> Path:
    from onnxconverter_common import float16

    model = onnx.load(str(fp32_path))
    model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.save(model_fp16, str(out_path))
    return out_path


def session_runs(path: Path, sample_rgb: np.ndarray) -> bool:
    try:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"input": preprocess_rgb(sample_rgb)})[0]
        return out.shape[-1] == 512 and not np.isnan(out).any()
    except Exception as exc:  # noqa: BLE001 — candidate probe
        print(f"  run failed for {path.name}: {exc}")
        return False


def _count_faces(bgr: np.ndarray, yunet_path: Path, score: float = 0.9) -> int:
    hh, ww = bgr.shape[:2]
    detector = cv2.FaceDetectorYN.create(
        str(yunet_path), "", (ww, hh), score, 0.3, 5000
    )
    _, faces = detector.detect(bgr)
    return 0 if faces is None else len(faces)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x_a = max(ax, bx)
    y_a = max(ay, by)
    x_b = min(ax + aw, bx + bw)
    y_b = min(ay + ah, by + bh)
    inter = max(0.0, x_b - x_a) * max(0.0, y_b - y_a)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def save_fixtures(
    image_bgr: np.ndarray,
    faces: np.ndarray,
    crops_rgb: list[np.ndarray],
    fixtures_dir: Path,
    yunet_path: Path,
) -> dict:
    """Write ≤4 synthetic JPEGs (each ≤60 KB) with verified YuNet face counts."""
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    info: dict = {}
    if len(faces) < 3 or len(crops_rgb) < 2:
        raise RuntimeError("Need ≥3 detections and ≥2 aligned crops for fixtures")

    h, w = image_bgr.shape[:2]
    faces_sorted = faces[np.argsort(-faces[:, -1])]

    one_path = fixtures_dir / "synthetic_one_face.jpg"
    one_ok = False
    for face in faces_sorted:
        x, y, fw, fh = face[:4]
        for pad_ratio in (0.25, 0.35, 0.15, 0.5):
            pad = int(max(fw, fh) * pad_ratio)
            x0 = max(0, int(x) - pad)
            y0 = max(0, int(y) - pad)
            x1 = min(w, int(x + fw) + pad)
            y1 = min(h, int(y + fh) + pad)
            crop = image_bgr[y0:y1, x0:x1]
            _write_small(crop, one_path, max_side=320, quality=85)
            if (
                one_path.stat().st_size <= 60_000
                and _count_faces(cv2.imread(str(one_path)), yunet_path) == 1
            ):
                one_ok = True
                break
        if one_ok:
            break
    if not one_ok:
        raise RuntimeError("Could not build a 1-face fixture")
    info["one_face"] = one_path.name

    three_path = fixtures_dir / "synthetic_three_faces.jpg"
    three_ok = False
    centers = faces_sorted[:, :2] + faces_sorted[:, 2:4] / 2.0
    for seed in range(min(40, len(faces_sorted))):
        dists = np.linalg.norm(centers - centers[seed], axis=1)
        nn = np.argsort(dists)[:3]
        group = faces_sorted[nn]
        xs = group[:, 0]
        ys = group[:, 1]
        xe = group[:, 0] + group[:, 2]
        ye = group[:, 1] + group[:, 3]
        for pad in (12, 16, 20, 8):
            x0 = max(0, int(xs.min()) - pad)
            y0 = max(0, int(ys.min()) - pad)
            x1 = min(w, int(xe.max()) + pad)
            y1 = min(h, int(ye.max()) + pad)
            crop = image_bgr[y0:y1, x0:x1].copy()
            # Mask detections that are not the chosen three (dense synthetic grid).
            probe = cv2.FaceDetectorYN.create(
                str(yunet_path),
                "",
                (crop.shape[1], crop.shape[0]),
                0.85,
                0.3,
                5000,
            )
            _, detected = probe.detect(crop)
            if detected is not None:
                targets = [
                    np.array(
                        [g[0] - x0, g[1] - y0, g[2], g[3]], dtype=np.float32
                    )
                    for g in group
                ]
                for det in detected:
                    box = det[:4]
                    if max(_iou(box, t) for t in targets) < 0.3:
                        dx, dy, dw, dh = [int(v) for v in box]
                        dx = max(0, dx)
                        dy = max(0, dy)
                        crop[dy : dy + max(dh, 1), dx : dx + max(dw, 1)] = 128
            _write_small(crop, three_path, max_side=480, quality=85)
            if (
                three_path.stat().st_size <= 60_000
                and _count_faces(cv2.imread(str(three_path)), yunet_path) == 3
            ):
                three_ok = True
                break
        if three_ok:
            break
    if not three_ok:
        raise RuntimeError("Could not build a 3-face fixture")
    info["three_faces"] = three_path.name

    for label, crop, filename in (
        ("aligned_a", crops_rgb[0], "aligned_identity_a.jpg"),
        ("aligned_b", crops_rgb[1], "aligned_identity_b.jpg"),
    ):
        path = fixtures_dir / filename
        bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        _write_small(bgr, path, max_side=112, quality=90)
        info[label] = path.name

    for key in ("one_face", "three_faces", "aligned_a", "aligned_b"):
        size = (fixtures_dir / info[key]).stat().st_size
        if size > 60_000:
            raise RuntimeError(f"Fixture {info[key]} is {size} bytes (>60KB)")
        info[f"{key}_bytes"] = size
    return info


def _write_small(bgr: np.ndarray, path: Path, max_side: int, quality: int) -> None:
    h, w = bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        bgr = cv2.resize(
            bgr,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        cv2.imwrite(str(path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    else:
        cv2.imwrite(str(path), bgr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--crops-dir", type=Path, default=DEFAULT_CROPS_DIR)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--ship", action="store_true")
    parser.add_argument("--write-fixtures", action="store_true")
    args = parser.parse_args()

    report: dict = {}
    models_dir = args.models_dir
    crops_dir = args.crops_dir
    crops_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_download:
        weights = models_dir / WEIGHTS_REPO_PATH
        asset = models_dir / ASSET_REPO_PATH
        if not weights.is_file() or not asset.is_file():
            print("Missing downloaded assets; omit --skip-download", file=sys.stderr)
            return 1
        revision = None
        print("Skipping download; using local assets under", models_dir)
    else:
        print("Looking up Hugging Face revision for", REPO_ID, "…")
        revision = lookup_repo_revision(REPO_ID)
        print(f"Pinning downloads to revision {revision}")
        print("Downloading weights and synthetic asset from Hugging Face…")
        weights, asset = download_assets(models_dir, revision)

    report["hf_repo"] = REPO_ID
    report["hf_revision"] = revision
    # Assert expected digests before any torch.load / untrusted deserialize.
    pth_sha = assert_sha256(weights, EXPECTED_PTH_SHA256, WEIGHTS_REPO_PATH)
    asset_sha = assert_sha256(asset, EXPECTED_ASSET_SHA256, ASSET_REPO_PATH)
    report["pth_sha256"] = pth_sha
    report["random_id_sha256"] = asset_sha
    report["pth_bytes"] = weights.stat().st_size
    report["asset_bytes"] = asset.stat().st_size
    print(f"pth SHA-256: {pth_sha} ({report['pth_bytes']} bytes) OK")
    print(f"random-id.png SHA-256: {asset_sha} ({report['asset_bytes']} bytes) OK")

    state, meta = inspect_and_load_state(weights)
    report["checkpoint_meta"] = meta
    print("Checkpoint meta:", json.dumps(meta, indent=2))

    print("Loading IResNet-50 (mode=se; SE on shortcut of stage-0 blocks)…")
    model = build_model(state)

    yunet = args.repo_root / YUNET_REL
    if not yunet.is_file():
        print(f"YuNet model missing: {yunet}", file=sys.stderr)
        return 1

    print(f"Detecting/aligning faces in {asset}…")
    image_bgr = cv2.imread(str(asset), cv2.IMREAD_COLOR)
    if image_bgr is None:
        print("Failed to read random-id.png", file=sys.stderr)
        return 1

    h, w = image_bgr.shape[:2]
    detector = cv2.FaceDetectorYN.create(
        str(yunet), "", (w, h), score_threshold=0.9, nms_threshold=0.3, top_k=5000
    )
    _, faces_probe = detector.detect(image_bgr)
    if faces_probe is None or len(faces_probe) == 0:
        print("No faces detected in random-id.png", file=sys.stderr)
        return 1

    lm0 = faces_probe[0, 4:14].reshape(5, 2)
    landmark_ok = bool(lm0[0, 0] < lm0[1, 0])
    report["landmark_order"] = {
        "right_eye_xy": lm0[0].tolist(),
        "left_eye_xy": lm0[1].tolist(),
        "confirmed_landmark0_smaller_x": landmark_ok,
    }
    print(
        f"Landmark order: re_x={lm0[0, 0]:.1f} le_x={lm0[1, 0]:.1f} "
        f"confirmed_landmark0_smaller_x={landmark_ok}"
    )

    crops, faces = detect_and_align(image_bgr, yunet, score_threshold=0.9)
    report["num_faces_detected"] = len(crops)
    print(f"Aligned crops: {len(crops)}")
    if len(crops) < 8 or faces is None:
        print("Need at least 8 crops for calib/held-out split", file=sys.stderr)
        return 1

    crop_paths: list[Path] = []
    for i, crop in enumerate(crops):
        p = crops_dir / f"crop_{i:03d}.png"
        cv2.imwrite(str(p), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        crop_paths.append(p)

    sanity_crops = crop_paths

    print(f"Flip-identity sanity (mode=se) on {len(sanity_crops)} crops…")
    corrected_sanity = flip_identity_sanity(
        lambda rgb: embed_torch(model, rgb), sanity_crops
    )
    report["flip_sanity_corrected"] = corrected_sanity
    print(
        "corrected: "
        f"mean_flip={corrected_sanity['mean_flip_similarity']:.6f} "
        f"mean_other={corrected_sanity['mean_other_similarity']:.6f} "
        f"max_other={corrected_sanity['max_other_similarity']:.6f} "
        f"flip_retrieval={corrected_sanity['flip_retrieval_fraction']:.4f}"
    )

    if corrected_sanity["flip_retrieval_fraction"] < FLIP_RETRIEVAL_MIN:
        print(
            f"Corrected model flip-retrieval "
            f"{corrected_sanity['flip_retrieval_fraction']:.4f} "
            f"< {FLIP_RETRIEVAL_MIN}; refusing to export/ship.",
            file=sys.stderr,
        )
        report_path = models_dir / "export_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote report {report_path}")
        return 3

    fp32_path = models_dir / "hsface300k_r50_fp32.onnx"
    print(f"Exporting ONNX → {fp32_path}")
    export_onnx(model, fp32_path)
    max_abs = torch_vs_ort_max_abs(model, fp32_path)
    report["fp32_torch_ort_max_abs"] = max_abs
    report["fp32_onnx_bytes"] = fp32_path.stat().st_size
    print(f"fp32 torch↔ORT max abs diff: {max_abs:.8e}")
    print(f"fp32 ONNX size: {report['fp32_onnx_bytes']} bytes")

    calib = [p for i, p in enumerate(crop_paths) if i % 2 == 0]
    heldout = [p for i, p in enumerate(crop_paths) if i % 2 == 1]
    report["calib_n"] = len(calib)
    report["heldout_n"] = len(heldout)
    print(f"Split: calib={len(calib)} heldout={len(heldout)}")

    fp32_session = ort.InferenceSession(
        str(fp32_path), providers=["CPUExecutionProvider"]
    )

    candidates: list[tuple[str, Path, dict]] = []

    # 1) Static INT8 QDQ (activations + weights)
    static_path = models_dir / "face_embedding_hsface300k_r50_static_int8.onnx"
    print(f"Quantising static INT8 QDQ → {static_path}")
    quantize_static_int8(fp32_path, calib, static_path)
    if session_runs(static_path, crops[0]):
        static_session = ort.InferenceSession(
            str(static_path), providers=["CPUExecutionProvider"]
        )
        static_metrics = evaluate_pair(fp32_session, static_session, heldout)
        report["static_int8_bytes"] = static_path.stat().st_size
        report["static_int8_metrics"] = {
            k: v for k, v in static_metrics.items() if k != "cosines"
        }
        print(
            f"static INT8: size={static_path.stat().st_size} "
            f"mean={static_metrics['mean_cosine']:.6f} "
            f"min={static_metrics['min_cosine']:.6f} "
            f"nn={static_metrics['nn_agreement']:.4f}"
        )
        candidates.append(("static_int8", static_path, static_metrics))

    # 2) Weight-only INT8 QDQ (preferred when static fails acceptance)
    wo_path = models_dir / "face_embedding_hsface300k_r50_int8.onnx"
    print(f"Quantising weight-only INT8 QDQ → {wo_path}")
    quantize_weight_only_int8(fp32_path, wo_path)
    if session_runs(wo_path, crops[0]):
        wo_session = ort.InferenceSession(
            str(wo_path), providers=["CPUExecutionProvider"]
        )
        wo_metrics = evaluate_pair(fp32_session, wo_session, heldout)
        report["weight_only_int8_bytes"] = wo_path.stat().st_size
        report["weight_only_int8_metrics"] = {
            k: v for k, v in wo_metrics.items() if k != "cosines"
        }
        print(
            f"weight-only INT8: size={wo_path.stat().st_size} "
            f"mean={wo_metrics['mean_cosine']:.6f} "
            f"min={wo_metrics['min_cosine']:.6f} "
            f"nn={wo_metrics['nn_agreement']:.4f}"
        )
        candidates.append(("weight_only_int8", wo_path, wo_metrics))

    # 3) fp16 fallback (often too large)
    fp16_path = models_dir / "face_embedding_hsface300k_r50_fp16.onnx"
    print(f"Converting fp16 → {fp16_path}")
    try_fp16(fp32_path, fp16_path)
    if session_runs(fp16_path, crops[0]):
        fp16_session = ort.InferenceSession(
            str(fp16_path), providers=["CPUExecutionProvider"]
        )
        fp16_metrics = evaluate_pair(fp32_session, fp16_session, heldout)
        report["fp16_bytes"] = fp16_path.stat().st_size
        report["fp16_metrics"] = {
            k: v for k, v in fp16_metrics.items() if k != "cosines"
        }
        print(
            f"fp16: size={fp16_path.stat().st_size} "
            f"mean={fp16_metrics['mean_cosine']:.6f} "
            f"min={fp16_metrics['min_cosine']:.6f} "
            f"nn={fp16_metrics['nn_agreement']:.4f}"
        )
        candidates.append(("fp16", fp16_path, fp16_metrics))

    accepted: tuple[str, Path, dict] | None = None
    # Prefer weight-only int8 name for shipping; then static; then fp16
    preference = ("weight_only_int8", "static_int8", "fp16")
    by_kind = {kind: (kind, path, metrics) for kind, path, metrics in candidates}
    for kind in preference:
        if kind not in by_kind:
            continue
        kind, path, metrics = by_kind[kind]
        if meets_acceptance(metrics, path.stat().st_size):
            accepted = (kind, path, metrics)
            break
    if accepted is None:
        for kind, path, metrics in candidates:
            if meets_acceptance(metrics, path.stat().st_size):
                accepted = (kind, path, metrics)
                break

    if accepted is None:
        print(
            "No candidate met acceptance (mean≥0.99, min≥0.98, size<50MB). "
            "Not shipping a model.",
            file=sys.stderr,
        )
        report["accepted"] = None
        report_path = models_dir / "export_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote report {report_path}")
        return 2

    kind, accepted_path, accepted_metrics = accepted
    if kind == "weight_only_int8":
        ship_name = "face_embedding_hsface300k_r50_int8.onnx"
    elif kind == "static_int8":
        ship_name = "face_embedding_hsface300k_r50_int8.onnx"
    else:
        ship_name = "face_embedding_hsface300k_r50_fp16.onnx"

    # Ensure the accepted file lives under the ship name in models_dir
    ship_src = models_dir / ship_name
    if accepted_path.resolve() != ship_src.resolve():
        shutil.copy2(accepted_path, ship_src)
        accepted_path = ship_src

    ship_session = ort.InferenceSession(
        str(accepted_path), providers=["CPUExecutionProvider"]
    )

    def _embed_ort(rgb: np.ndarray) -> np.ndarray:
        emb = ship_session.run(None, {"input": preprocess_rgb(rgb)})[0]
        return l2_normalize(emb.reshape(1, -1).astype(np.float64))[0]

    print(f"Flip-identity sanity ({kind}) on {len(sanity_crops)} crops…")
    ship_sanity = flip_identity_sanity(_embed_ort, sanity_crops)
    report["flip_sanity_shipped"] = ship_sanity
    print(
        f"shipped: mean_flip={ship_sanity['mean_flip_similarity']:.6f} "
        f"mean_other={ship_sanity['mean_other_similarity']:.6f} "
        f"max_other={ship_sanity['max_other_similarity']:.6f} "
        f"flip_retrieval={ship_sanity['flip_retrieval_fraction']:.4f}"
    )
    if ship_sanity["flip_retrieval_fraction"] < FLIP_RETRIEVAL_MIN:
        print(
            f"Shipped-candidate flip-retrieval "
            f"{ship_sanity['flip_retrieval_fraction']:.4f} "
            f"< {FLIP_RETRIEVAL_MIN}; refusing to ship.",
            file=sys.stderr,
        )
        report["accepted"] = None
        report_path = models_dir / "export_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote report {report_path}")
        return 3

    report["accepted"] = kind
    report["shipped_name"] = ship_name
    report["shipped_sha256"] = sha256_file(accepted_path)
    report["shipped_bytes"] = accepted_path.stat().st_size
    report["shipped_metrics"] = {
        k: v for k, v in accepted_metrics.items() if k != "cosines"
    }
    print(
        f"Accepted {kind} as {ship_name}: "
        f"SHA-256={report['shipped_sha256']} size={report['shipped_bytes']}"
    )

    if args.ship:
        dest = args.repo_root / "web" / "public" / "models" / ship_name
        shutil.copy2(accepted_path, dest)
        report["shipped_repo_path"] = str(dest.relative_to(args.repo_root))
        print(f"Copied to {dest}")

    if args.write_fixtures:
        fixtures_dir = args.repo_root / "web" / "src" / "test" / "fixtures"
        mid = len(crops) // 2
        info = save_fixtures(
            image_bgr, faces, [crops[0], crops[mid]], fixtures_dir, yunet
        )
        report["fixtures"] = info
        print("Fixtures:", info)

    report_path = models_dir / "export_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote report {report_path}")
    summary = {
        k: report[k]
        for k in report
        if k
        not in {
            "checkpoint_meta",
        }
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
