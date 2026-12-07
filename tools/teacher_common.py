"""Shared teacher weight download / load helpers for export and distillation.

Pinned to Hugging Face BooBooWu/Vec2Face revision
2f27572ba82be5e4df0e9bf84fbd124ba30cec8a (HSFace300K IResNet-50 SE).
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

REPO_ID = "BooBooWu/Vec2Face"
WEIGHTS_REPO_PATH = "fr_weights/hsface300k.pth"
ASSET_REPO_PATH = "asset/random-id.png"
PINNED_REVISION = "2f27572ba82be5e4df0e9bf84fbd124ba30cec8a"
EXPECTED_PTH_SHA256 = (
    "3c66ec70848cdc9a5d75a9fc4476cecc5789ce295c875f36a28300b742ddead7"
)
EXPECTED_ASSET_SHA256 = (
    "77b71b6778c192f66310d9397d86e1a9495574b96e89cb7252b1e0c137b7f285"
)

DEFAULT_MODELS_DIR = Path.home() / "face_reco_models" / "vec2face"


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


def download_teacher_weights(
    models_dir: Path,
    revision: str = PINNED_REVISION,
) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    weights = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=WEIGHTS_REPO_PATH,
            local_dir=str(models_dir),
            revision=revision,
        )
    )
    assert_sha256(weights, EXPECTED_PTH_SHA256, WEIGHTS_REPO_PATH)
    return weights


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


def _ensure_tools_on_path() -> None:
    tools_dir = Path(__file__).resolve().parent
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))


def build_teacher_model(state: dict[str, torch.Tensor]) -> torch.nn.Module:
    _ensure_tools_on_path()
    from iresnet import iresnet

    model = iresnet("50", dropout=0.4, num_features=512, fp16=False, mode="se")
    model.load_state_dict(state, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_teacher(weights_path: Path) -> tuple[torch.nn.Module, dict]:
    assert_sha256(weights_path, EXPECTED_PTH_SHA256, WEIGHTS_REPO_PATH)
    state, meta = inspect_and_load_state(weights_path)
    model = build_teacher_model(state)
    return model, meta
