#!/usr/bin/env python3
"""Export a distilled student checkpoint to ONNX (+ weight-only INT8).

Reuses export helpers from export_embedder.py. Does NOT ship to web/ unless
explicitly asked AND gates pass:
  (a) flip-identity retrieval ≥ 0.95 on local synthetic crops
  (b) a step-3 LFW evaluation report/JSON path exists (recorded, not re-run)

By default this script never copies into web/public/models/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parent
REPO_ROOT = TOOLS.parent
for p in (str(REPO_ROOT), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from export_embedder import (  # noqa: E402
    DEFAULT_CROPS_DIR,
    DEFAULT_MODELS_DIR,
    FLIP_RETRIEVAL_MIN,
    export_onnx,
    flip_identity_sanity,
    preprocess_rgb,
    quantize_weight_only_int8,
    torch_vs_ort_max_abs,
)
from training.models import build_student  # noqa: E402


def load_student_from_ckpt(ckpt_path: Path, student_name: str) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    name = student_name
    if not name and isinstance(ckpt.get("config"), dict):
        name = str(ckpt["config"].get("student", ""))
    if not name:
        raise RuntimeError("Pass --student or store student name in checkpoint config")
    model = build_student(name)
    state = ckpt["student"] if "student" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def embed_torch(model: torch.nn.Module, crop_rgb: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(preprocess_rgb(crop_rgb))
    with torch.no_grad():
        emb = model(x).numpy()
    n = np.linalg.norm(emb.reshape(1, -1), axis=1, keepdims=True)
    return (emb.reshape(1, -1) / np.maximum(n, 1e-12)).astype(np.float64)[0]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="best.pt from a run")
    p.add_argument("--student", type=str, default="", help="iresnet18 | mobilefacenet")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_MODELS_DIR / "students")
    p.add_argument("--crops-dir", type=Path, default=DEFAULT_CROPS_DIR)
    p.add_argument(
        "--lfw-report",
        type=Path,
        required=False,
        help="Path to step-3 LFW eval JSON/report (must exist to --ship)",
    )
    p.add_argument(
        "--ship",
        action="store_true",
        help="Copy into web/public/models/ only if gates pass (default: refuse)",
    )
    p.add_argument("--skip-quant", action="store_true")
    args = p.parse_args(argv)

    ckpt = args.checkpoint.expanduser()
    if not ckpt.is_file():
        print(f"Missing checkpoint: {ckpt}", file=sys.stderr)
        return 1

    model = load_student_from_ckpt(ckpt, args.student)
    student_name = args.student or "student"
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = out_dir / f"face_embedding_{student_name}_fp32.onnx"
    print(f"Exporting ONNX → {fp32_path}")
    export_onnx(model, fp32_path)
    max_abs = torch_vs_ort_max_abs(model, fp32_path)
    print(f"fp32 torch↔ORT max abs: {max_abs:.8e}")

    int8_path = out_dir / f"face_embedding_{student_name}_int8.onnx"
    if not args.skip_quant:
        print(f"Weight-only INT8 → {int8_path}")
        quantize_weight_only_int8(fp32_path, int8_path)

    report: dict = {
        "checkpoint": str(ckpt),
        "student": student_name,
        "fp32_onnx": str(fp32_path),
        "fp32_bytes": fp32_path.stat().st_size,
        "fp32_torch_ort_max_abs": max_abs,
        "shipped": False,
    }
    if int8_path.is_file():
        report["int8_onnx"] = str(int8_path)
        report["int8_bytes"] = int8_path.stat().st_size

    crops_dir = args.crops_dir.expanduser()
    crop_paths = sorted(crops_dir.glob("crop_*.png"))
    if len(crop_paths) < 2:
        print(
            f"Need ≥2 synthetic crops under {crops_dir} for flip-identity gate; "
            "export kept local, not shipping.",
            file=sys.stderr,
        )
        report["flip_sanity"] = None
        report["ship_blocked_reason"] = "missing_crops"
    else:
        sanity = flip_identity_sanity(lambda rgb: embed_torch(model, rgb), crop_paths)
        report["flip_sanity"] = sanity
        print(
            f"flip_retrieval={sanity['flip_retrieval_fraction']:.4f} "
            f"(min {FLIP_RETRIEVAL_MIN})"
        )
        if sanity["flip_retrieval_fraction"] < FLIP_RETRIEVAL_MIN:
            report["ship_blocked_reason"] = "flip_retrieval"
            print("Flip-identity gate failed; refusing to ship.", file=sys.stderr)

    lfw_ok = False
    if args.lfw_report is not None:
        lfw_path = args.lfw_report.expanduser()
        if lfw_path.is_file():
            lfw_ok = True
            report["lfw_report"] = str(lfw_path)
        else:
            report["ship_blocked_reason"] = "lfw_report_missing"
            print(f"LFW report missing: {lfw_path}", file=sys.stderr)
    else:
        report["lfw_report"] = None
        if args.ship:
            report["ship_blocked_reason"] = "lfw_report_required"
            print("--ship requires --lfw-report PATH", file=sys.stderr)

    gates_ok = (
        report.get("flip_sanity") is not None
        and report["flip_sanity"]["flip_retrieval_fraction"] >= FLIP_RETRIEVAL_MIN
        and lfw_ok
    )

    exit_code = 0
    if args.ship:
        if not gates_ok:
            print(
                "Refusing to ship student: need flip-retrieval ≥ 0.95 and an LFW report.",
                file=sys.stderr,
            )
            exit_code = 3
        else:
            # Roadmap step: gates may pass, but never copy into web/ yet.
            print(
                "Gates passed, but this roadmap step does not ship any student to web/. "
                "ONNX kept under out-dir only.",
                file=sys.stderr,
            )
            report["ship_blocked_reason"] = "roadmap_no_ship"
            exit_code = 4

    report_path = out_dir / f"export_student_{student_name}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    suffix = "" if args.ship else " (not shipped)"
    print(f"Wrote {report_path}{suffix}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
