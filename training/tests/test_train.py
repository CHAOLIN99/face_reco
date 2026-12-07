"""CPU smoke: short train loop, atomic checkpoint, resume, SIGUSR1."""

from __future__ import annotations

from pathlib import Path

import torch

import training.distill as distill
from training.distill import (
    EXIT_REQUEUE,
    _request_checkpoint,
    latest_checkpoint,
    run_training,
    save_checkpoint,
)
from training.models import build_student


def _tiny_cfg(lmdb_path: Path, run_dir: Path, student: str) -> dict:
    return {
        "student": student,
        "lmdb_path": str(lmdb_path),
        "teacher_weights": "",  # overridden: we monkeypatch load_teacher
        "run_dir": str(run_dir),
        "batch_size": 4,
        "epochs": 4,
        "lr": 0.05,
        "weight_decay": 5e-4,
        "warmup_epochs": 0.0,
        "bf16": False,
        "arcface_weight": 0.0,
        "seed": 123,
        "log_every": 1,
        "checkpoint_every": 100,
        "val_hold_out": 5,
        "num_workers": 0,
        "label_cache_dir": str(run_dir / "label_cache"),
        "max_val_images": 32,
    }


class _Args:
    dry_run = False
    max_steps = 3
    cpu = True
    val_every_steps = None


def _fake_teacher(monkeypatch) -> None:
    teacher = build_student("iresnet18")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    monkeypatch.setattr(distill, "load_teacher", lambda _p: (teacher, {"cleaned_key_count": 0}))


def test_latest_checkpoint_uses_stored_step_not_filename(tmp_path: Path) -> None:
    """Text sort puts checkpoint_step_10000 before checkpoint_step_2000."""
    student = build_student("mobilefacenet")
    opt = torch.optim.SGD(student.parameters(), lr=0.1)

    low = tmp_path / "checkpoint_step_2000.pt"
    high = tmp_path / "checkpoint_step_10000.pt"
    save_checkpoint(
        low,
        student=student,
        optimizer=opt,
        scheduler=None,
        scaler=None,
        epoch=0,
        step=2000,
        best_metric=0.9,
        config={},
        arcface=None,
    )
    save_checkpoint(
        high,
        student=student,
        optimizer=opt,
        scheduler=None,
        scaler=None,
        epoch=1,
        step=10000,
        best_metric=0.5,
        config={},
        arcface=None,
    )
    # Lexicographic glob sort ends with ...2000, which is stale.
    by_name = sorted(tmp_path.glob("checkpoint_step_*.pt"))
    assert by_name[-1] == low

    chosen = latest_checkpoint(tmp_path)
    assert chosen == high
    ckpt = torch.load(chosen, map_location="cpu", weights_only=True)
    assert ckpt["step"] == 10000
    assert ckpt["best_metric"] == 0.5


def test_latest_checkpoint_prefers_last_pt_when_newest(
    tmp_path: Path,
) -> None:
    student = build_student("mobilefacenet")
    opt = torch.optim.SGD(student.parameters(), lr=0.1)
    save_checkpoint(
        tmp_path / "checkpoint_step_00002000.pt",
        student=student,
        optimizer=opt,
        scheduler=None,
        scaler=None,
        epoch=0,
        step=2000,
        best_metric=0.1,
        config={},
        arcface=None,
    )
    save_checkpoint(
        tmp_path / "last.pt",
        student=student,
        optimizer=opt,
        scheduler=None,
        scaler=None,
        epoch=0,
        step=2500,
        best_metric=0.77,
        config={},
        arcface=None,
    )
    chosen = latest_checkpoint(tmp_path)
    assert chosen == tmp_path / "last.pt"
    ckpt = torch.load(chosen, map_location="cpu", weights_only=True)
    assert ckpt["step"] == 2500
    assert ckpt["best_metric"] == 0.77


def test_latest_checkpoint_skips_corrupt(tmp_path: Path) -> None:
    student = build_student("mobilefacenet")
    opt = torch.optim.SGD(student.parameters(), lr=0.1)
    good = tmp_path / "checkpoint_step_00001000.pt"
    save_checkpoint(
        good,
        student=student,
        optimizer=opt,
        scheduler=None,
        scaler=None,
        epoch=0,
        step=1000,
        best_metric=0.4,
        config={},
        arcface=None,
    )
    bad = tmp_path / "last.pt"
    bad.write_bytes(b"not a real checkpoint")
    chosen = latest_checkpoint(tmp_path)
    assert chosen == good


def test_train_usr1_resume_continues_step_and_best_metric(
    synthetic_lmdb, tmp_path, monkeypatch
) -> None:
    _fake_teacher(monkeypatch)
    run_dir = tmp_path / "usr1_resume"
    cfg = _tiny_cfg(synthetic_lmdb["path"], run_dir, "mobilefacenet")
    cfg["checkpoint_every"] = 10_000

    distill._CHECKPOINT_REQUESTED = False
    calls = {"n": 0}
    real_cosine = distill.cosine_distill_loss

    def wrapped(s, t):
        calls["n"] += 1
        if calls["n"] == 2:
            _request_checkpoint(10, None)
        return real_cosine(s, t)

    monkeypatch.setattr(distill, "cosine_distill_loss", wrapped)

    args = _Args()
    args.max_steps = 10
    code = run_training(cfg, args)
    assert code == EXIT_REQUEUE
    last = run_dir / "last.pt"
    assert last.is_file()
    ckpt1 = torch.load(last, map_location="cpu", weights_only=True)
    step1 = int(ckpt1["step"])
    assert step1 >= 1
    # Simulate a better best_metric already achieved (must not reset on resume).
    ckpt1["best_metric"] = 0.42
    distill.atomic_torch_save(ckpt1, last)
    # Older stale step file with worse metric — must not be chosen over last.pt.
    save_checkpoint(
        run_dir / "checkpoint_step_00000001.pt",
        student=build_student("mobilefacenet"),
        optimizer=torch.optim.SGD(build_student("mobilefacenet").parameters(), lr=0.1),
        scheduler=None,
        scaler=None,
        epoch=0,
        step=1,
        best_metric=0.01,
        config=cfg,
        arcface=None,
    )

    distill._CHECKPOINT_REQUESTED = False
    monkeypatch.setattr(distill, "cosine_distill_loss", real_cosine)
    args2 = _Args()
    args2.max_steps = step1 + 2
    args2.val_every_steps = step1 + 2
    code2 = run_training(cfg, args2)
    assert code2 == 0
    ckpt2 = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
    assert int(ckpt2["step"]) == step1 + 2
    assert float(ckpt2["best_metric"]) >= 0.42
    assert latest_checkpoint(run_dir) is not None
    distill._CHECKPOINT_REQUESTED = False


def test_sigusr1_direct_handler_sets_flag() -> None:
    distill._CHECKPOINT_REQUESTED = False
    _request_checkpoint(10, None)
    assert distill._CHECKPOINT_REQUESTED is True
    distill._CHECKPOINT_REQUESTED = False


def test_atomic_save(tmp_path: Path) -> None:
    student = build_student("mobilefacenet")
    opt = torch.optim.SGD(student.parameters(), lr=0.1)
    path = tmp_path / "ck.pt"
    save_checkpoint(
        path,
        student=student,
        optimizer=opt,
        scheduler=None,
        scaler=None,
        epoch=0,
        step=1,
        best_metric=0.0,
        config={},
        arcface=None,
    )
    assert path.is_file()
    assert not path.with_suffix(".pt.tmp").exists()
    assert not list(tmp_path.glob("*.tmp"))
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert ckpt["step"] == 1
    assert "python_state" in ckpt["rng"]
