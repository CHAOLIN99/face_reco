#!/usr/bin/env python3
"""Cosine-distillation training: frozen HSFace300K teacher → small student.

Config via YAML. Checkpoints are atomic; resumes from the highest-step readable
checkpoint in the run dir (``last.pt`` and ``checkpoint_step_*.pt``).
SIGUSR1 (Slurm walltime warning) saves a checkpoint and exits with code 99.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import pickle
import random
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Sampler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TOOLS = REPO_ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from training.data import build_train_val_datasets  # noqa: E402
from training.models import ArcFaceHead, build_student, report_model_size  # noqa: E402
from teacher_common import DEFAULT_MODELS_DIR, WEIGHTS_REPO_PATH, load_teacher  # noqa: E402

EXIT_REQUEUE = 99
_CHECKPOINT_REQUESTED = False

METRICS_FIELDS = [
    "step",
    "epoch",
    "loss",
    "lr",
    "images_per_sec",
    "data_wait_s",
    "compute_s",
    "val_mean_cosine",
    "val_top1_retrieval",
    "val_flip_retrieval",
    "val_n",
]

KEEP_STEP_CHECKPOINTS = 3


def _request_checkpoint(signum: int, frame: Any) -> None:  # noqa: ARG001
    global _CHECKPOINT_REQUESTED
    _CHECKPOINT_REQUESTED = True
    print(f"[signal] received {signum}; will checkpoint and exit {EXIT_REQUEUE}", flush=True)


def cosine_distill_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """1 − cosine similarity on L2-normalised embeddings (mean over batch)."""
    s = F.normalize(student, dim=1, eps=1e-12)
    t = F.normalize(teacher, dim=1, eps=1e-12)
    return (1.0 - (s * t).sum(dim=1)).mean()


def git_commit(repo: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise RuntimeError(f"Config must be a mapping: {path}")
    return cfg


def choose_precision(
    requested: str, device: torch.device
) -> tuple[str, torch.dtype | None]:
    """Pick autocast precision: bf16 only on capability >= 8.0, else fp16 on CUDA."""
    if device.type != "cuda" or requested == "fp32":
        return "fp32", None
    if requested == "fp16":
        return "fp16", torch.float16
    if requested == "bf16":
        return "bf16", torch.bfloat16
    capability = torch.cuda.get_device_capability(device)
    if torch.cuda.is_bf16_supported() and capability >= (8, 0):
        return "bf16", torch.bfloat16
    return "fp16", torch.float16


def resolve_num_workers(config_workers: int) -> int:
    """min(config, SLURM_CPUS_PER_TASK−1) when Slurm sets the CPU count."""
    workers = max(0, int(config_workers))
    raw = os.environ.get("SLURM_CPUS_PER_TASK")
    if raw:
        try:
            return min(workers, max(0, int(raw) - 1))
        except ValueError:
            pass
    return workers


def atomic_torch_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _checkpoint_step(path: Path) -> int | None:
    """Read stored ``step`` from a checkpoint; None if unreadable."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except (
        OSError,
        EOFError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        pickle.UnpicklingError,
    ) as exc:
        print(f"Warning: cannot read checkpoint {path}: {exc}", flush=True)
        return None
    if not isinstance(ckpt, dict) or "step" not in ckpt:
        print(f"Warning: checkpoint missing step: {path}", flush=True)
        return None
    try:
        return int(ckpt["step"])
    except (TypeError, ValueError):
        return None


def latest_checkpoint(run_dir: Path) -> Path | None:
    """Pick the readable checkpoint with the highest stored ``step``.

    Considers ``last.pt`` and ``checkpoint_step_*.pt``. Corrupt files are
    skipped so a Slurm requeue can fall back to the next-best candidate.
    """
    candidates: list[Path] = []
    last = run_dir / "last.pt"
    if last.is_file():
        candidates.append(last)
    candidates.extend(sorted(run_dir.glob("checkpoint_step_*.pt")))
    if not candidates:
        return None

    best_path: Path | None = None
    best_step = -1
    for path in candidates:
        step = _checkpoint_step(path)
        if step is None:
            continue
        if step > best_step or (step == best_step and path.name == "last.pt"):
            best_step = step
            best_path = path
    return best_path


def prune_step_checkpoints(run_dir: Path, keep: int = KEEP_STEP_CHECKPOINTS) -> None:
    """Keep the newest ``keep`` step checkpoints (by stored step); leave last/best."""
    scored: list[tuple[int, Path]] = []
    for path in run_dir.glob("checkpoint_step_*.pt"):
        step = _checkpoint_step(path)
        if step is None:
            continue
        scored.append((step, path))
    scored.sort(key=lambda t: t[0], reverse=True)
    for _, path in scored[keep:]:
        try:
            path.unlink()
        except OSError as exc:
            print(f"Warning: could not prune {path}: {exc}", flush=True)


def capture_rng() -> dict[str, Any]:
    """RNG snapshot using only tensors / ints / floats (weights_only-safe)."""
    py_version, py_tuple, py_gauss = random.getstate()
    # py_tuple is 625 ints (624 MT state + position).
    py_state = torch.tensor(list(py_tuple), dtype=torch.int64)
    np_state = np.random.get_state()
    # ('MT19937', ndarray[624], pos, has_gauss, cached_gaussian)
    np_keys = torch.from_numpy(np.asarray(np_state[1], dtype=np.uint32).astype(np.int64))
    payload: dict[str, Any] = {
        "python_version": int(py_version),
        "python_state": py_state,
        "python_gauss": float(py_gauss) if py_gauss is not None else None,
        "numpy_keys": np_keys,
        "numpy_pos": int(np_state[2]),
        "numpy_has_gauss": int(np_state[3]),
        "numpy_cached_gaussian": float(np_state[4]),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda"] = torch.cuda.get_rng_state_all()
    else:
        payload["cuda"] = None
    return payload


def restore_rng(rng: dict[str, Any]) -> None:
    py_state = rng["python_state"]
    if isinstance(py_state, torch.Tensor):
        py_tuple = tuple(int(x) for x in py_state.tolist())
    else:
        py_tuple = tuple(int(x) for x in py_state)
    gauss = rng.get("python_gauss")
    random.setstate((int(rng["python_version"]), py_tuple, gauss))
    np_keys = rng["numpy_keys"]
    if isinstance(np_keys, torch.Tensor):
        keys_arr = np_keys.cpu().numpy().astype(np.uint32)
    else:
        keys_arr = np.asarray(np_keys, dtype=np.uint32)
    np.random.set_state(
        (
            "MT19937",
            keys_arr,
            int(rng["numpy_pos"]),
            int(rng["numpy_has_gauss"]),
            float(rng["numpy_cached_gaussian"]),
        )
    )
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and rng.get("cuda") is not None:
        torch.cuda.set_rng_state_all(rng["cuda"])


def save_checkpoint(
    path: Path,
    *,
    student: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.cuda.amp.GradScaler | None,
    epoch: int,
    step: int,
    best_metric: float,
    config: dict,
    arcface: ArcFaceHead | None,
) -> None:
    payload = {
        "student": student.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "step": step,
        "best_metric": best_metric,
        "config": config,
        "git_commit": git_commit(REPO_ROOT),
        "rng": capture_rng(),
        "arcface": arcface.state_dict() if arcface is not None else None,
    }
    atomic_torch_save(payload, path)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict, steps_per_epoch: int):
    epochs = int(cfg.get("epochs", 20))
    warmup_epochs = float(cfg.get("warmup_epochs", 1.0))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(warmup_epochs * steps_per_epoch))
    base_lr = float(cfg.get("lr", 0.1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    # Override base lrs so LambdaLR multiplies correctly after resume.
    for g in optimizer.param_groups:
        g["initial_lr"] = base_lr
    return scheduler, total_steps


class EpochSeededSampler(Sampler[int]):
    """Deterministic shuffle per epoch from ``(seed, epoch)``; supports skip.

    ``usable`` is the drop_last prefix length (``(len // batch_size) * batch_size``).
    Skip is applied inside that prefix so resume sees the same remaining batches.
    """

    def __init__(
        self,
        length: int,
        seed: int,
        epoch: int = 0,
        skip: int = 0,
        usable: int | None = None,
    ):
        if length < 0:
            raise ValueError("length must be >= 0")
        self.length = int(length)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.usable = self.length if usable is None else max(0, min(int(usable), self.length))
        self.skip = max(0, min(int(skip), self.usable))

    def set_epoch(self, epoch: int, skip: int = 0) -> None:
        self.epoch = int(epoch)
        self.skip = max(0, min(int(skip), self.usable))

    def _order(self) -> list[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + 1_000_003 * self.epoch)
        return torch.randperm(self.length, generator=g).tolist()[: self.usable]

    def __iter__(self) -> Iterator[int]:
        order = self._order()
        if self.skip:
            order = order[self.skip :]
        return iter(order)

    def __len__(self) -> int:
        return max(0, self.usable - self.skip)


@torch.no_grad()
def _chunked_nn_metrics(
    emb: torch.Tensor,
    flip_emb: torch.Tensor,
    lab: torch.Tensor,
    chunk_size: int = 1024,
) -> tuple[float, float]:
    """Top-1 identity retrieval + flip retrieval without a full N×N materialisation twice."""
    n = emb.size(0)
    if n == 0:
        return 0.0, 0.0
    correct = 0
    flip_wins = 0
    flip_sims = (emb * flip_emb).sum(dim=1)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sims = emb[start:end] @ emb.t()
        for row, idx in enumerate(range(start, end)):
            sims[row, idx] = -1e9
        nn_idx = sims.argmax(dim=1)
        correct += int((lab[nn_idx] == lab[start:end]).sum().item())
        max_other, _ = sims.max(dim=1)
        flip_wins += int((flip_sims[start:end] > max_other).sum().item())
    return correct / float(n), flip_wins / float(n)


@torch.no_grad()
def validate(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    student.eval()
    cos_sums = 0.0
    n = 0
    embeds: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    flip_embeds: list[torch.Tensor] = []

    autocast = torch.amp.autocast if hasattr(torch, "amp") else torch.cuda.amp.autocast

    for images, labs in loader:
        images = images.to(device, non_blocking=True)
        labs = labs.to(device, non_blocking=True)
        flipped = torch.flip(images, dims=[3])
        with autocast(
            device_type=device.type,
            enabled=amp_dtype is not None,
            dtype=amp_dtype or torch.bfloat16,
        ):
            s = student(images)
            t = teacher(images)
            s_flip = student(flipped)
        s_n = F.normalize(s.float(), dim=1)
        t_n = F.normalize(t.float(), dim=1)
        cos_sums += float((s_n * t_n).sum(dim=1).sum().item())
        n += images.size(0)
        embeds.append(s_n.cpu())
        flip_embeds.append(F.normalize(s_flip.float(), dim=1).cpu())
        labels.append(labs.cpu())

    if n == 0:
        return {"mean_cosine": 0.0, "top1_retrieval": 0.0, "flip_retrieval": 0.0, "n": 0.0}

    emb = torch.cat(embeds, dim=0)
    flip_emb = torch.cat(flip_embeds, dim=0)
    lab = torch.cat(labels, dim=0)
    mean_cos = cos_sums / n
    top1, flip_ret = _chunked_nn_metrics(emb, flip_emb, lab)

    student.train()
    return {
        "mean_cosine": mean_cos,
        "top1_retrieval": top1,
        "flip_retrieval": flip_ret,
        "n": float(n),
    }


def _upgrade_csv_header(path: Path) -> None:
    """Rewrite a metrics.csv with an older header to METRICS_FIELDS, padding old rows."""
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or list(reader.fieldnames) == METRICS_FIELDS:
            return
        rows = list(reader)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for old in rows:
            writer.writerow({k: old.get(k) or "" for k in METRICS_FIELDS})
    os.replace(tmp, path)


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.is_file()
    if not write_header:
        _upgrade_csv_header(path)
    full = {k: row.get(k, "") for k in METRICS_FIELDS}
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(full)


def _run_validation(
    *,
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    global_step: int,
    best_metric: float,
    cfg: dict,
    arcface: ArcFaceHead | None,
    run_dir: Path,
    metrics_csv: Path,
) -> float:
    val_metrics = validate(student, teacher, val_loader, device, amp_dtype)
    print(f"step={global_step} epoch={epoch} val={val_metrics}", flush=True)
    append_csv(
        metrics_csv,
        {
            "step": global_step,
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "val_mean_cosine": val_metrics["mean_cosine"],
            "val_top1_retrieval": val_metrics["top1_retrieval"],
            "val_flip_retrieval": val_metrics["flip_retrieval"],
            "val_n": val_metrics["n"],
        },
    )
    if val_metrics["top1_retrieval"] >= best_metric:
        best_metric = val_metrics["top1_retrieval"]
        save_checkpoint(
            run_dir / "best.pt",
            student=student,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            step=global_step,
            best_metric=best_metric,
            config=cfg,
            arcface=arcface,
        )
        print(f"New best.pt top1_retrieval={best_metric:.4f}", flush=True)
    return best_metric


def run_training(cfg: dict, args: argparse.Namespace) -> int:
    global _CHECKPOINT_REQUESTED

    run_dir = Path(cfg["run_dir"]).expanduser()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    requested_precision = str(getattr(args, "precision", None) or cfg.get("precision", "auto"))
    if requested_precision == "auto" and not cfg.get("bf16", True):
        requested_precision = "fp32"
    precision, amp_dtype = choose_precision(requested_precision, device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        cap = torch.cuda.get_device_capability(device)
        print(
            f"GPU: {torch.cuda.get_device_name(device)} capability={cap[0]}.{cap[1]} "
            f"precision={precision} (requested={requested_precision})",
            flush=True,
        )
    else:
        print(f"Device: cpu precision={precision}", flush=True)

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    lmdb_path = Path(cfg["lmdb_path"]).expanduser()
    print(f"Building datasets from {lmdb_path} …", flush=True)
    max_val_images = cfg.get("max_val_images", 10_000)
    if max_val_images is not None:
        max_val_images = int(max_val_images)
    train_ds, val_ds, split_meta = build_train_val_datasets(
        lmdb_path,
        hold_out=int(cfg.get("val_hold_out", 500)),
        label_cache_dir=cfg.get("label_cache_dir"),
        max_val_images=max_val_images,
        val_sample_seed=seed,
    )
    print("Split:", split_meta, flush=True)

    workers = resolve_num_workers(int(cfg.get("num_workers", 8)))
    if args.dry_run:
        workers = 0
    batch_size = int(cfg.get("batch_size", 256))
    steps_per_epoch = max(1, len(train_ds) // batch_size)
    usable = steps_per_epoch * batch_size
    sampler = EpochSeededSampler(
        len(train_ds), seed=seed, epoch=0, skip=0, usable=usable
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        drop_last=False,  # sampler already truncates to usable drop_last prefix
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        **({"prefetch_factor": 4} if workers > 0 else {}),
    )
    val_workers = 0 if args.dry_run else min(4, workers)
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, 128),
        shuffle=False,
        drop_last=False,
        num_workers=val_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
    )

    teacher_path = Path(
        cfg.get("teacher_weights", DEFAULT_MODELS_DIR / WEIGHTS_REPO_PATH)
    ).expanduser()
    print(f"Loading teacher from {teacher_path} …", flush=True)
    teacher, teacher_meta = load_teacher(teacher_path)
    teacher.to(device)
    teacher.eval()
    print("Teacher meta keys:", teacher_meta.get("cleaned_key_count"), flush=True)

    student_name = str(cfg.get("student", "iresnet18"))
    student = build_student(student_name)
    student.to(device)
    size_info = report_model_size(student)
    print(f"Student {student_name}: {size_info}", flush=True)

    arcface_weight = float(cfg.get("arcface_weight", 0.0))
    arcface: ArcFaceHead | None = None
    if arcface_weight > 0:
        arcface = ArcFaceHead(
            512,
            num_classes=split_meta["train_identities"],
            s=float(cfg.get("arcface_s", 64.0)),
            m=float(cfg.get("arcface_m", 0.5)),
        ).to(device)

    params = list(student.parameters())
    if arcface is not None:
        params += list(arcface.parameters())
    optimizer = torch.optim.SGD(
        params,
        lr=float(cfg.get("lr", 0.1)),
        momentum=0.9,
        weight_decay=float(cfg.get("weight_decay", 5e-4)),
    )
    scheduler, total_steps = build_scheduler(optimizer, cfg, steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda") if amp_dtype is torch.float16 else None

    start_epoch = 0
    global_step = 0
    best_metric = -1.0

    ckpt_path = latest_checkpoint(run_dir)
    if ckpt_path is not None and not args.dry_run:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        student.load_state_dict(ckpt["student"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        if ckpt.get("arcface") is not None and arcface is not None:
            arcface.load_state_dict(ckpt["arcface"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("step", 0))
        best_metric = float(ckpt.get("best_metric", -1.0))
        if "rng" in ckpt:
            restore_rng(ckpt["rng"])
        print(
            f"Resuming from {ckpt_path} at step={global_step} "
            f"epoch={start_epoch} best_metric={best_metric}",
            flush=True,
        )

    metrics_csv = run_dir / "metrics.csv"
    log_every = int(cfg.get("log_every", 50))
    ckpt_every = int(cfg.get("checkpoint_every", 1000))
    max_steps = args.max_steps
    val_every_steps = getattr(args, "val_every_steps", None)
    if val_every_steps is None:
        val_every_steps = cfg.get("val_every_steps")
    if val_every_steps is not None:
        val_every_steps = int(val_every_steps)
    epochs = int(cfg.get("epochs", 20))
    effective_max = total_steps
    if max_steps is not None:
        effective_max = min(effective_max, int(max_steps))

    signal.signal(signal.SIGUSR1, _request_checkpoint)

    if args.dry_run:
        print("Dry-run: one forward batch only", flush=True)
        student.train()
        images, labels = next(iter(train_loader))
        images = images.to(device)
        labels = labels.to(device)
        with torch.no_grad():
            t_emb = teacher(images)
        s_emb = student(images)
        loss = cosine_distill_loss(s_emb, t_emb)
        print(f"dry-run loss={float(loss):.6f} shapes s={tuple(s_emb.shape)} t={tuple(t_emb.shape)}")
        return 0

    autocast = torch.amp.autocast if hasattr(torch, "amp") else torch.cuda.amp.autocast
    student.train()
    t0 = time.perf_counter()
    images_seen = 0
    stop_reason: str | None = None

    for epoch in range(start_epoch, epochs):
        if global_step >= effective_max:
            break

        batches_done = global_step - epoch * steps_per_epoch
        if batches_done < 0:
            batches_done = 0
        if batches_done >= steps_per_epoch:
            # Epoch already completed in a prior run; advance.
            continue
        index_skip = batches_done * batch_size
        sampler.set_epoch(epoch, skip=index_skip)

        data_t = time.perf_counter()
        for images, labels in train_loader:
            data_wait = time.perf_counter() - data_t
            if global_step >= effective_max:
                stop_reason = "max_steps"
                break
            if _CHECKPOINT_REQUESTED:
                save_checkpoint(
                    run_dir / "last.pt",
                    student=student,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    step=global_step,
                    best_metric=best_metric,
                    config=cfg,
                    arcface=arcface,
                )
                print(f"Saved last.pt at step={global_step}; exiting {EXIT_REQUEUE}", flush=True)
                return EXIT_REQUEUE

            will_log = (global_step + 1) % log_every == 0 or global_step == 0
            if will_log and device.type == "cuda":
                torch.cuda.synchronize()  # timing only, at log steps
            compute_t = time.perf_counter()

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            amp_kwargs = {
                "device_type": device.type,
                "enabled": amp_dtype is not None,
                "dtype": amp_dtype or torch.bfloat16,
            }
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                with autocast(**amp_kwargs):
                    t_emb = teacher(images)
            with autocast(**amp_kwargs):
                s_emb = student(images)
                loss = cosine_distill_loss(s_emb.float(), t_emb.float())
                if arcface is not None and arcface_weight > 0:
                    logits = arcface(s_emb.float(), labels)
                    loss = loss + arcface_weight * F.cross_entropy(logits, labels)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            scheduler.step()
            global_step += 1
            images_seen += images.size(0)

            if will_log:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                compute_s = time.perf_counter() - compute_t
                elapsed = time.perf_counter() - t0
                ips = images_seen / max(elapsed, 1e-6)
                lr = optimizer.param_groups[0]["lr"]
                row = {
                    "step": global_step,
                    "epoch": epoch,
                    "loss": float(loss.detach().cpu()),
                    "lr": lr,
                    "images_per_sec": ips,
                    "data_wait_s": data_wait,
                    "compute_s": compute_s,
                }
                print(
                    f"step={global_step} epoch={epoch} loss={row['loss']:.6f} "
                    f"lr={lr:.6g} ips={ips:.1f} "
                    f"data_wait_s={data_wait:.3f} compute_s={compute_s:.3f}",
                    flush=True,
                )
                append_csv(metrics_csv, row)

            if global_step % ckpt_every == 0:
                save_checkpoint(
                    run_dir / f"checkpoint_step_{global_step:08d}.pt",
                    student=student,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    step=global_step,
                    best_metric=best_metric,
                    config=cfg,
                    arcface=arcface,
                )
                save_checkpoint(
                    run_dir / "last.pt",
                    student=student,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    step=global_step,
                    best_metric=best_metric,
                    config=cfg,
                    arcface=arcface,
                )
                prune_step_checkpoints(run_dir)

            if (
                val_every_steps is not None
                and val_every_steps > 0
                and global_step % val_every_steps == 0
            ):
                best_metric = _run_validation(
                    student=student,
                    teacher=teacher,
                    val_loader=val_loader,
                    device=device,
                    amp_dtype=amp_dtype,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    global_step=global_step,
                    best_metric=best_metric,
                    cfg=cfg,
                    arcface=arcface,
                    run_dir=run_dir,
                    metrics_csv=metrics_csv,
                )
            data_t = time.perf_counter()

        if stop_reason == "max_steps" or global_step >= effective_max:
            break

        # End-of-epoch checkpoint + validation (when not stopping mid-epoch).
        save_checkpoint(
            run_dir / "last.pt",
            student=student,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch + 1,
            step=global_step,
            best_metric=best_metric,
            config=cfg,
            arcface=arcface,
        )
        best_metric = _run_validation(
            student=student,
            teacher=teacher,
            val_loader=val_loader,
            device=device,
            amp_dtype=amp_dtype,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch + 1,
            global_step=global_step,
            best_metric=best_metric,
            cfg=cfg,
            arcface=arcface,
            run_dir=run_dir,
            metrics_csv=metrics_csv,
        )

        if _CHECKPOINT_REQUESTED:
            print(f"Exiting {EXIT_REQUEUE} after epoch checkpoint", flush=True)
            return EXIT_REQUEUE

    # Epoch to resume into: incomplete epoch if we stopped mid-epoch, else next.
    resume_epoch = global_step // steps_per_epoch
    if global_step >= total_steps:
        resume_epoch = epochs

    # Validation when stopping on max_steps / total_steps (if not just validated).
    if global_step > 0:
        need_final_val = True
        if (
            val_every_steps is not None
            and val_every_steps > 0
            and global_step % val_every_steps == 0
        ):
            need_final_val = False
        if need_final_val and (max_steps is not None or global_step >= total_steps):
            best_metric = _run_validation(
                student=student,
                teacher=teacher,
                val_loader=val_loader,
                device=device,
                amp_dtype=amp_dtype,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=resume_epoch,
                global_step=global_step,
                best_metric=best_metric,
                cfg=cfg,
                arcface=arcface,
                run_dir=run_dir,
                metrics_csv=metrics_csv,
            )

    save_checkpoint(
        run_dir / "last.pt",
        student=student,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        epoch=resume_epoch,
        step=global_step,
        best_metric=best_metric,
        config=cfg,
        arcface=arcface,
    )
    if not (run_dir / "best.pt").is_file():
        save_checkpoint(
            run_dir / "best.pt",
            student=student,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epochs,
            step=global_step,
            best_metric=best_metric,
            config=cfg,
            arcface=arcface,
        )
    print(f"Done. steps={global_step} best_metric={best_metric}", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, help="YAML config path")
    p.add_argument("--run-dir", type=Path, help="Override run directory")
    p.add_argument("--lmdb-path", type=Path, help="Override LMDB path")
    p.add_argument("--teacher-weights", type=Path, help="Override teacher .pth path")
    p.add_argument("--student", type=str, help="iresnet18 | mobilefacenet")
    p.add_argument("--max-steps", type=int, default=None, help="Smoke: stop after N steps")
    p.add_argument(
        "--val-every-steps",
        type=int,
        default=None,
        help="Run validation every N steps (also runs when --max-steps is reached)",
    )
    p.add_argument("--dry-run", action="store_true", help="One forward pass then exit")
    p.add_argument("--cpu", action="store_true", help="Force CPU")
    p.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="Autocast precision (auto: bf16 on capability >= 8.0, else fp16)",
    )
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--val-hold-out",
        type=int,
        default=None,
        help="Override identity hold-out count (default from config / 500)",
    )
    p.add_argument(
        "--max-val-images",
        type=int,
        default=None,
        help="Cap validation images (default 10000; deterministic subsample)",
    )
    p.add_argument(
        "--label-cache-dir",
        type=Path,
        default=None,
        help="Shared dir for labels.npy cache (default: config / scratch cache)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.config is not None:
        cfg = load_config(args.config)
    else:
        cfg = {
            "student": "iresnet18",
            "lmdb_path": "",
            "teacher_weights": str(DEFAULT_MODELS_DIR / WEIGHTS_REPO_PATH),
            "run_dir": "./training/runs/default",
            "batch_size": 32,
            "epochs": 1,
            "lr": 0.1,
            "weight_decay": 5e-4,
            "warmup_epochs": 0.1,
            "bf16": True,
            "arcface_weight": 0.0,
            "seed": 42,
            "log_every": 10,
            "checkpoint_every": 100,
            "val_hold_out": 500,
            "max_val_images": 10_000,
        }

    if args.run_dir:
        cfg["run_dir"] = str(args.run_dir)
    if args.lmdb_path:
        cfg["lmdb_path"] = str(args.lmdb_path)
    if args.teacher_weights:
        cfg["teacher_weights"] = str(args.teacher_weights)
    if args.student:
        cfg["student"] = args.student
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.val_hold_out is not None:
        cfg["val_hold_out"] = args.val_hold_out
    if args.max_val_images is not None:
        cfg["max_val_images"] = args.max_val_images
    if args.label_cache_dir is not None:
        cfg["label_cache_dir"] = str(args.label_cache_dir)
    if args.val_every_steps is not None:
        cfg["val_every_steps"] = args.val_every_steps

    if not cfg.get("lmdb_path"):
        print("Need --config or --lmdb-path", file=sys.stderr)
        return 2

    return run_training(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
