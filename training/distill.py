#!/usr/bin/env python3
"""Cosine-distillation training: frozen HSFace300K teacher → small student.

Config via YAML. Checkpoints are atomic; resumes from the latest in the run dir.
SIGUSR1 (Slurm walltime warning) saves a checkpoint and exits with code 99.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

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


def num_workers_from_env(default: int = 4) -> int:
    raw = os.environ.get("SLURM_CPUS_PER_TASK")
    if raw:
        try:
            return max(0, int(raw) - 1)
        except ValueError:
            pass
    return default


def atomic_torch_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def latest_checkpoint(run_dir: Path) -> Path | None:
    cks = sorted(run_dir.glob("checkpoint_step_*.pt"))
    if cks:
        return cks[-1]
    last = run_dir / "last.pt"
    return last if last.is_file() else None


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
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "arcface": arcface.state_dict() if arcface is not None else None,
    }
    atomic_torch_save(payload, path)


def restore_rng(rng: dict) -> None:
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and rng.get("cuda") is not None:
        torch.cuda.set_rng_state_all(rng["cuda"])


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


@torch.no_grad()
def validate(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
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
        with autocast(device_type=device.type, enabled=use_bf16, dtype=torch.bfloat16):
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

    # Nearest-neighbour identity retrieval among held-out images (exclude self).
    sims = emb @ emb.t()
    sims.fill_diagonal_(-1e9)
    nn_idx = sims.argmax(dim=1)
    top1 = float((lab[nn_idx] == lab).float().mean().item())

    # Flip retrieval: same-image flip should beat other images.
    flip_sims = (emb * flip_emb).sum(dim=1)
    other = emb @ emb.t()
    other.fill_diagonal_(-1e9)
    max_other, _ = other.max(dim=1)
    flip_ret = float((flip_sims > max_other).float().mean().item())

    student.train()
    return {
        "mean_cosine": mean_cos,
        "top1_retrieval": top1,
        "flip_retrieval": flip_ret,
        "n": float(n),
    }


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.is_file()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_training(cfg: dict, args: argparse.Namespace) -> int:
    global _CHECKPOINT_REQUESTED

    run_dir = Path(cfg["run_dir"]).expanduser()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_bf16 = bool(cfg.get("bf16", True)) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    set_seed(int(cfg.get("seed", 42)))

    lmdb_path = Path(cfg["lmdb_path"]).expanduser()
    print(f"Building datasets from {lmdb_path} …", flush=True)
    train_ds, val_ds, split_meta = build_train_val_datasets(
        lmdb_path,
        hold_out=int(cfg.get("val_hold_out", 500)),
        label_cache_dir=cfg.get("label_cache_dir"),
    )
    print("Split:", split_meta, flush=True)

    workers = num_workers_from_env(int(cfg.get("num_workers", 4)))
    if args.dry_run:
        workers = 0
    batch_size = int(cfg.get("batch_size", 256))
    loader_common = dict(
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        **loader_common,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, 128),
        shuffle=False,
        drop_last=False,
        **loader_common,
    )
    steps_per_epoch = max(1, len(train_loader))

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
    scaler = None  # bf16 autocast on CUDA; GradScaler not used

    start_epoch = 0
    global_step = 0
    best_metric = -1.0

    ckpt_path = latest_checkpoint(run_dir)
    if ckpt_path is not None and not args.dry_run:
        print(f"Resuming from {ckpt_path}", flush=True)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        student.load_state_dict(ckpt["student"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        if ckpt.get("arcface") is not None and arcface is not None:
            arcface.load_state_dict(ckpt["arcface"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("step", 0))
        best_metric = float(ckpt.get("best_metric", -1.0))
        if "rng" in ckpt:
            restore_rng(ckpt["rng"])

    metrics_csv = run_dir / "metrics.csv"
    log_every = int(cfg.get("log_every", 50))
    ckpt_every = int(cfg.get("checkpoint_every", 1000))
    max_steps = args.max_steps
    epochs = int(cfg.get("epochs", 20))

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

    for epoch in range(start_epoch, epochs):
        for images, labels in train_loader:
            if max_steps is not None and global_step >= max_steps:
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

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                with autocast(device_type=device.type, enabled=use_bf16, dtype=torch.bfloat16):
                    t_emb = teacher(images)
            with autocast(device_type=device.type, enabled=use_bf16, dtype=torch.bfloat16):
                s_emb = student(images)
                loss = cosine_distill_loss(s_emb.float(), t_emb.float())
                if arcface is not None and arcface_weight > 0:
                    logits = arcface(s_emb.float(), labels)
                    loss = loss + arcface_weight * F.cross_entropy(logits, labels)

            loss.backward()
            optimizer.step()
            scheduler.step()
            global_step += 1
            images_seen += images.size(0)

            if global_step % log_every == 0 or global_step == 1:
                elapsed = time.perf_counter() - t0
                ips = images_seen / max(elapsed, 1e-6)
                lr = optimizer.param_groups[0]["lr"]
                row = {
                    "step": global_step,
                    "epoch": epoch,
                    "loss": float(loss.detach().cpu()),
                    "lr": lr,
                    "images_per_sec": ips,
                }
                print(
                    f"step={global_step} epoch={epoch} loss={row['loss']:.6f} "
                    f"lr={lr:.6g} ips={ips:.1f}",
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

        if max_steps is not None and global_step >= max_steps:
            break

        val_metrics = validate(student, teacher, val_loader, device, use_bf16)
        print(f"epoch={epoch} val={val_metrics}", flush=True)
        append_csv(
            metrics_csv,
            {
                "step": global_step,
                "epoch": epoch,
                "loss": "",
                "lr": optimizer.param_groups[0]["lr"],
                "images_per_sec": "",
                "val_mean_cosine": val_metrics["mean_cosine"],
                "val_top1_retrieval": val_metrics["top1_retrieval"],
                "val_flip_retrieval": val_metrics["flip_retrieval"],
            },
        )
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
        if val_metrics["top1_retrieval"] >= best_metric:
            best_metric = val_metrics["top1_retrieval"]
            save_checkpoint(
                run_dir / "best.pt",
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
            print(f"New best.pt top1_retrieval={best_metric:.4f}", flush=True)

        if _CHECKPOINT_REQUESTED:
            print(f"Exiting {EXIT_REQUEUE} after epoch checkpoint", flush=True)
            return EXIT_REQUEUE

    save_checkpoint(
        run_dir / "last.pt",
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
    p.add_argument("--dry-run", action="store_true", help="One forward pass then exit")
    p.add_argument("--cpu", action="store_true", help="Force CPU")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--val-hold-out",
        type=int,
        default=None,
        help="Override identity hold-out count (default from config / 500)",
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
    if args.label_cache_dir is not None:
        cfg["label_cache_dir"] = str(args.label_cache_dir)

    if not cfg.get("lmdb_path"):
        print("Need --config or --lmdb-path", file=sys.stderr)
        return 2

    return run_training(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
