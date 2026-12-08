"""CLI: run LFW verification for dlib or HSFace300K."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from evaluation.lfw import (
    LfwImageStore,
    load_pairs,
    sha256_file,
    verify_lfw_inputs,
)
from evaluation.metrics import (
    best_accuracy_threshold_all,
    calibrated_cosine_threshold,
    far_upper_bound,
    pair_scores_from_embeddings,
    roc_and_tar,
    ten_fold_accuracy,
    threshold_for_far,
)
from evaluation.pipelines import (
    FAIL_ENCODING,
    FAIL_NO_FACE,
    FAIL_NOT_CENTRED,
    DlibPipeline,
    HsFacePipeline,
    decode_jpeg_bgr,
    default_model_paths,
)

# Bump whenever detection, face choice, alignment or preprocessing changes so
# stale embedding caches are recomputed.
PIPELINE_VERSION = "2026-12-07.2-letterbox640-centred"

# Fixed thresholds reported as operating points (score space of each model).
OPERATING_POINTS = {"hsface": (0.30, 0.40), "dlib": (0.55,)}
WEB_THRESHOLD = 0.29  # only fixed operating point for --embedder runs
RESERVED_LABELS = ("hsface", "dlib")


def output_tag(model: str, label: str | None) -> str:
    """Filename tag for caches and summaries; reserved names stay the references'."""
    if label is None:
        return model
    if label in RESERVED_LABELS:
        raise ValueError(f"--label {label!r} is reserved for the reference runs")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
        raise ValueError("--label may only contain letters, digits, '_', '.', '-'")
    return label


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="LFW unrestricted verification for Face Studio models"
    )
    p.add_argument(
        "--model",
        choices=("dlib", "hsface"),
        required=True,
        help="Model pipeline to evaluate",
    )
    p.add_argument(
        "--embedder",
        type=Path,
        default=None,
        help="hsface only: evaluate this 112x112 ArcFace-style embedder ONNX "
        "(e.g. a student) through the same YuNet/Umeyama path; needs --label",
    )
    p.add_argument(
        "--label",
        default=None,
        help="Name for --embedder runs; used in cache and summary filenames",
    )
    p.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Directory containing lfw.tgz and pairs.txt (outside the repo)",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for caches and JSON summary (outside the repo)",
    )
    p.add_argument(
        "--skip-checksum",
        action="store_true",
        help="Skip SHA-256 verification (not recommended)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.embedder is None) != (args.label is None):
        parser.error("--embedder and --label must be given together")
    if args.embedder is not None and args.model != "hsface":
        parser.error("--embedder requires --model hsface")
    try:
        tag = output_tag(args.model, args.label)
    except ValueError as exc:
        parser.error(str(exc))
    data_dir = args.data.expanduser().resolve()
    out_dir = args.out.expanduser().resolve()

    # Refuse to write caches inside the repo (checked before creating anything).
    repo = _repo_root()
    if out_dir == repo or repo in out_dir.parents:
        print(
            f"ERROR: --out must be outside the repository ({repo})",
            file=sys.stderr,
        )
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_checksum:
        tgz_hash, pairs_hash = verify_lfw_inputs(data_dir)
        print(f"Verified lfw.tgz SHA-256: {tgz_hash}")
        print(f"Verified pairs.txt SHA-256: {pairs_hash}")
    else:
        tgz_hash = "unverified"
        pairs_hash = "unverified"
        print("WARNING: skipped checksum verification")

    pairs = load_pairs(data_dir / "pairs.txt")
    print(f"Loaded {len(pairs)} pairs")

    store = LfwImageStore(data_dir)
    print("Ensuring LFW images are available (extract if needed)...")
    extracted = store.ensure_extracted()
    print(f"Image root: {extracted}")

    pipeline, model_meta = _make_pipeline(args.model, repo, args.embedder)
    cache_path = out_dir / f"embeddings_{tag}.npz"
    fingerprint = _cache_fingerprint(args.model, model_meta, args.label)
    emb_map, fail_reasons = _load_or_compute_embeddings(
        store,
        pairs,
        pipeline,
        cache_path,
        dim=pipeline.embedding_dim,
        fingerprint=fingerprint,
    )

    scores = np.empty(len(pairs), dtype=np.float64)
    labels = np.empty(len(pairs), dtype=bool)
    folds = np.empty(len(pairs), dtype=int)
    image_fail: set[str] = set()
    for i, pair in enumerate(pairs):
        e1 = emb_map.get(pair.path1())
        e2 = emb_map.get(pair.path2())
        if e1 is None:
            image_fail.add(pair.path1())
        if e2 is None:
            image_fail.add(pair.path2())
        scores[i] = pair_scores_from_embeddings(
            e1, e2, higher_is_better=pipeline.higher_is_better
        )
        labels[i] = pair.matched
        folds[i] = pair.fold

    n_images = len(set(p for pair in pairs for p in (pair.path1(), pair.path2())))
    n_image_failures = len(image_fail)
    reason_counts = {
        reason: sum(1 for rel in image_fail if fail_reasons.get(rel) == reason)
        for reason in (FAIL_NO_FACE, FAIL_NOT_CENTRED, FAIL_ENCODING)
    }
    n_pair_failures = int(np.sum(~np.isfinite(scores)))

    cv_wrong = ten_fold_accuracy(
        scores,
        labels,
        folds,
        higher_is_better=pipeline.higher_is_better,
        failed_as_wrong=True,
    )
    cv_excl = ten_fold_accuracy(
        scores,
        labels,
        folds,
        higher_is_better=pipeline.higher_is_better,
        failed_as_wrong=False,
    )
    roc = roc_and_tar(
        scores, labels, higher_is_better=pipeline.higher_is_better
    )
    valid = np.isfinite(scores)
    sim = scores if pipeline.higher_is_better else -scores
    neg_sim = sim[valid & ~labels]
    pos_sim = sim[valid & labels]
    far_resolution = []
    for far_target in (1e-2, 1e-3):
        thr_sim = threshold_for_far(neg_sim, far_target)
        far_resolution.append(
            _far_entry(neg_sim, pos_sim, thr_sim, pipeline.higher_is_better)
            | {
                "far_target": far_target,
                "max_false_accepts_allowed": int(
                    np.floor(far_target * neg_sim.size + 1e-12)
                ),
            }
        )
    operating_points = [
        _far_entry(
            neg_sim,
            pos_sim,
            thr if pipeline.higher_is_better else -thr,
            pipeline.higher_is_better,
        )
        for thr in (
            (WEB_THRESHOLD,) if args.embedder is not None else OPERATING_POINTS[args.model]
        )
    ]

    summary: dict[str, object] = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "label": tag,
        "embedder_override": args.embedder is not None,
        "higher_is_better": pipeline.higher_is_better,
        "data_dir": str(data_dir),
        "lfw_tgz_sha256": tgz_hash,
        "pairs_sha256": pairs_hash,
        "n_pairs": len(pairs),
        "n_unique_images": n_images,
        "n_image_failures": n_image_failures,
        "n_image_no_face_detected": reason_counts[FAIL_NO_FACE],
        "n_image_centred_face_not_detected": reason_counts[FAIL_NOT_CENTRED],
        "n_image_encoding_failed": reason_counts[FAIL_ENCODING],
        "n_pair_failures": n_pair_failures,
        "face_choice_rule": (
            "Select the detected box whose centre is closest to the image centre "
            "(LFW labels the centred face). If that box does not contain the image "
            "centre, the image counts as a failure (centred face not detected); "
            "a bystander is never used."
        ),
        "ten_fold_failed_as_wrong": {
            "mean_accuracy": cv_wrong.mean_accuracy,
            "std_accuracy": cv_wrong.std_accuracy,
            "thresholds": cv_wrong.thresholds,
            "per_fold": [
                {
                    "fold": fr.fold,
                    "threshold": fr.threshold,
                    "accuracy": fr.accuracy,
                    "n_pairs": fr.n_pairs,
                }
                for fr in cv_wrong.fold_results
            ],
        },
        "ten_fold_failed_excluded": {
            "mean_accuracy": cv_excl.mean_accuracy,
            "std_accuracy": cv_excl.std_accuracy,
            "thresholds": cv_excl.thresholds,
            "n_failed_pairs": n_pair_failures,
            "per_fold": [
                {
                    "fold": fr.fold,
                    "threshold": fr.threshold,
                    "accuracy": fr.accuracy,
                    "n_pairs": fr.n_pairs,
                    "n_failed_excluded": fr.n_failed_excluded,
                }
                for fr in cv_excl.fold_results
            ],
        },
        "roc": {
            "auc": roc.auc,
            "tar_at_far_1e-2": roc.tar_at_far.get(1e-2),
            "tar_at_far_1e-3": roc.tar_at_far.get(1e-3),
            "n_positive": roc.n_positive,
            "n_negative": roc.n_negative,
            "n_failed_excluded": roc.n_failed_excluded,
            "far_resolution": far_resolution,
        },
        "operating_points": operating_points,
        "models": model_meta,
        "pipeline_version": PIPELINE_VERSION,
    }

    best_thr, best_acc = best_accuracy_threshold_all(
        scores, labels, higher_is_better=pipeline.higher_is_better
    )
    summary["best_accuracy_threshold"] = {
        "threshold": best_thr,
        "accuracy": best_acc,
    }

    if pipeline.higher_is_better:
        cal_thr, cal_tar, n_neg = calibrated_cosine_threshold(
            scores, labels, far_target=1e-3
        )
        summary["calibrated_far_1e-3"] = {
            "threshold": cal_thr,
            "tar": cal_tar,
            "n_negatives": n_neg,
            "far_target": 1e-3,
        }

    summary_path = out_dir / f"lfw_summary_{tag}.json"
    # Aggregate only — never write per-image or per-pair payloads into the repo;
    # this file lives under --out (outside the repo).
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _print_summary(summary)
    print(f"Wrote {summary_path}")
    store.close()
    return 0


def _make_pipeline(model: str, repo: Path, embedder_override: Path | None = None):
    if model == "dlib":
        pipe = DlibPipeline()
        meta = {
            "dlib_version": importlib.metadata.version("dlib"),
            "face_recognition_version": importlib.metadata.version("face_recognition"),
            "detector": "face_recognition HOG (dlib)",
            "embedder": "face_recognition 128-d",
            "metric": "L2 distance",
            "app_default_threshold": 0.55,
        }
        return pipe, meta

    yunet, embedder = default_model_paths(repo)
    if embedder_override is not None:
        embedder = embedder_override.expanduser().resolve()
    if not yunet.is_file() or not embedder.is_file():
        raise FileNotFoundError(
            f"Missing ONNX models under {yunet.parent}"
        )
    pipe = HsFacePipeline(yunet, embedder)
    meta = {
        "detector": str(yunet.relative_to(repo)),
        "detector_sha256": sha256_file(yunet),
        "embedder": (
            str(embedder)
            if embedder_override is not None
            else str(embedder.relative_to(repo))
        ),
        "embedder_sha256": sha256_file(embedder),
        "yunet_input": "640×640 letterbox (top-left, black pad), as in the browser",
        "yunet_score_threshold": 0.9,
        "yunet_nms_threshold": 0.3,
        "metric": "cosine similarity",
        "alignment": "Umeyama similarity (no reflection) to ArcFace 112 template",
    }
    return pipe, meta


def _cache_fingerprint(
    model: str, model_meta: dict[str, object], label: str | None = None
) -> str:
    """Identity of everything that determines an embedding; stored in the cache."""
    if model == "dlib":
        keys = ("dlib_version", "face_recognition_version")
    else:
        keys = ("detector_sha256", "embedder_sha256")
    fp = {"pipeline_version": PIPELINE_VERSION, "model": model}
    if label is not None:
        fp["label"] = label
    fp.update({k: model_meta[k] for k in keys})
    return json.dumps(fp, sort_keys=True)


def _far_entry(
    neg_sim: np.ndarray,
    pos_sim: np.ndarray,
    thr_sim: float,
    higher_is_better: bool,
) -> dict[str, object]:
    """FAR/TAR at a threshold given in higher-is-better space, with FAR upper bound."""
    false_accepts = int(np.sum(neg_sim >= thr_sim))
    n_neg = int(neg_sim.size)
    return {
        "threshold": float(thr_sim if higher_is_better else -thr_sim),
        "n_valid_negative_pairs": n_neg,
        "false_accepts": false_accepts,
        "far": false_accepts / n_neg if n_neg else float("nan"),
        "far_95_upper_clopper_pearson": far_upper_bound(false_accepts, n_neg),
        "tar": float(np.mean(pos_sim >= thr_sim)) if pos_sim.size else float("nan"),
    }


def _load_or_compute_embeddings(
    store: LfwImageStore,
    pairs,
    pipeline,
    cache_path: Path,
    *,
    dim: int,
    fingerprint: str,
) -> tuple[dict[str, np.ndarray | None], dict[str, str]]:
    relpaths = sorted(
        set(p for pair in pairs for p in (pair.path1(), pair.path2()))
    )
    emb_map: dict[str, np.ndarray | None] = {}
    fail_reasons: dict[str, str] = {}
    missing = relpaths
    if cache_path.is_file():
        data = np.load(cache_path, allow_pickle=False)
        cached_fp = str(data["fingerprint"]) if "fingerprint" in data else None
        if cached_fp != fingerprint or "reasons" not in data:
            print(f"Embedding cache {cache_path} is stale (fingerprint mismatch); recomputing")
        else:
            print(f"Loading embedding cache: {cache_path}")
            keys = [str(k) for k in data["keys"].tolist()]
            vectors = data["vectors"]
            valid = data["valid"].astype(bool)
            reasons = [str(r) for r in data["reasons"].tolist()]
            if vectors.shape[1] != dim:
                raise ValueError(
                    f"Cache dim {vectors.shape[1]} != pipeline dim {dim}"
                )
            for i, key in enumerate(keys):
                emb_map[key] = vectors[i] if valid[i] else None
                if not valid[i]:
                    fail_reasons[key] = reasons[i]
            missing = [r for r in relpaths if r not in emb_map]
            if not missing:
                return emb_map, fail_reasons
            print(f"Cache incomplete ({len(missing)} missing); recomputing those")

    t0 = time.perf_counter()
    failures = 0
    for i, rel in enumerate(missing):
        jpeg = store.read_jpeg_bytes(rel)
        image = decode_jpeg_bgr(jpeg)
        emb, reason = pipeline.embed_bgr(image)
        emb_map[rel] = emb
        if emb is None:
            fail_reasons[rel] = reason or FAIL_ENCODING
            failures += 1
        if (i + 1) % 200 == 0 or i + 1 == len(missing):
            elapsed = time.perf_counter() - t0
            print(
                f"  embedded {i + 1}/{len(missing)} "
                f"({failures} detection failures, {elapsed:.1f}s)"
            )

    keys = sorted(emb_map.keys())
    vectors = np.zeros((len(keys), dim), dtype=np.float32)
    valid = np.zeros(len(keys), dtype=np.bool_)
    for i, key in enumerate(keys):
        emb = emb_map[key]
        if emb is not None:
            vectors[i] = np.asarray(emb, dtype=np.float32).reshape(-1)
            valid[i] = True
    np.savez_compressed(
        cache_path,
        keys=np.array(keys),
        vectors=vectors,
        valid=valid,
        reasons=np.array([fail_reasons.get(k, "") for k in keys]),
        fingerprint=np.array(fingerprint),
    )
    print(f"Wrote embedding cache: {cache_path}")
    return emb_map, fail_reasons


def _print_summary(summary: dict[str, object]) -> None:
    print("\n=== LFW summary ===")
    print(f"model: {summary['model']} (label: {summary['label']})")
    print(
        f"image failures: {summary['n_image_failures']} / {summary['n_unique_images']} "
        f"(no face {summary['n_image_no_face_detected']}, "
        f"centred face not detected {summary['n_image_centred_face_not_detected']}, "
        f"encoding failed {summary['n_image_encoding_failed']})"
    )
    print(f"pair failures: {summary['n_pair_failures']} / {summary['n_pairs']}")
    tw = summary["ten_fold_failed_as_wrong"]
    te = summary["ten_fold_failed_excluded"]
    assert isinstance(tw, dict) and isinstance(te, dict)
    print(
        f"10-fold accuracy (failures as wrong): "
        f"{tw['mean_accuracy']:.6f} ± {tw['std_accuracy']:.6f}"
    )
    print(
        f"10-fold accuracy (failures excluded): "
        f"{te['mean_accuracy']:.6f} ± {te['std_accuracy']:.6f}"
    )
    roc = summary["roc"]
    assert isinstance(roc, dict)
    print(f"AUC: {roc['auc']:.6f}")
    print(f"TAR@FAR=1e-2: {roc['tar_at_far_1e-2']:.6f}")
    print(f"TAR@FAR=1e-3: {roc['tar_at_far_1e-3']:.6f}")
    for fr in roc["far_resolution"]:
        print(
            f"FAR≤{fr['far_target']:g}: thr {fr['threshold']:.6f}, "
            f"{fr['false_accepts']} false accepts of {fr['n_valid_negative_pairs']} "
            f"valid mismatch pairs (allowed {fr['max_false_accepts_allowed']}), "
            f"95% upper FAR {fr['far_95_upper_clopper_pearson']:.2e}, TAR {fr['tar']:.6f}"
        )
    for op in summary["operating_points"]:
        print(
            f"At threshold {op['threshold']:.2f}: FAR {op['far']:.2e} "
            f"({op['false_accepts']}/{op['n_valid_negative_pairs']}, "
            f"95% upper {op['far_95_upper_clopper_pearson']:.2e}), TAR {op['tar']:.6f}"
        )
    if "calibrated_far_1e-3" in summary:
        cal = summary["calibrated_far_1e-3"]
        assert isinstance(cal, dict)
        print(
            f"Calibrated cosine thr (FAR≤1e-3): {cal['threshold']:.6f} "
            f"(TAR={cal['tar']:.6f})"
        )
    best = summary["best_accuracy_threshold"]
    assert isinstance(best, dict)
    print(
        f"Best-accuracy threshold: {best['threshold']:.6f} "
        f"(acc={best['accuracy']:.6f})"
    )


if __name__ == "__main__":
    raise SystemExit(main())
