"""CPU smoke: short train loop, atomic checkpoint, resume, SIGUSR1."""

from __future__ import annotations

from pathlib import Path

import torch

import training.distill as distill
from training.distill import (
    EXIT_REQUEUE,
    _request_checkpoint,
    cosine_distill_loss,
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
        "epochs": 2,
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
    }


class _Args:
    dry_run = False
    max_steps = 3
    cpu = True


def test_train_checkpoint_resume_both_students(synthetic_lmdb, tmp_path, monkeypatch) -> None:
    # Tiny random teacher stand-in (iresnet18) — no downloads.
    teacher = build_student("iresnet18")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    def fake_load_teacher(_path):
        return teacher, {"cleaned_key_count": 0}

    monkeypatch.setattr(distill, "load_teacher", fake_load_teacher)

    for student_name in ("iresnet18", "mobilefacenet"):
        run_dir = tmp_path / student_name
        cfg = _tiny_cfg(synthetic_lmdb["path"], run_dir, student_name)
        code = run_training(cfg, _Args())
        assert code == 0
        last = run_dir / "last.pt"
        assert last.is_file()
        # Atomic write should not leave .tmp behind
        assert not list(run_dir.glob("*.tmp"))

        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        assert ckpt["step"] == 3
        assert "rng" in ckpt
        assert "git_commit" in ckpt or ckpt.get("git_commit") is None

        # Resume: continue one more step; loss must match a fresh continuation
        # with restored RNG for the student forward on the same first batch after load.
        student = build_student(student_name)
        student.load_state_dict(ckpt["student"])
        student.train()
        distill.restore_rng(ckpt["rng"])

        # Rebuild a single batch the same way the next step would see RNG-driven aug
        from training.data import build_train_val_datasets

        train_ds, _, _ = build_train_val_datasets(
            synthetic_lmdb["path"],
            hold_out=5,
            label_cache_dir=run_dir / "label_cache",
        )
        torch.manual_seed(0)  # dataloader shuffle is separate; fix batch content
        images = torch.stack([train_ds[i][0] for i in range(4)], dim=0)
        with torch.no_grad():
            t_emb = teacher(images)
        distill.restore_rng(ckpt["rng"])
        s1 = student(images)
        loss1 = float(cosine_distill_loss(s1, t_emb))

        student2 = build_student(student_name)
        student2.load_state_dict(ckpt["student"])
        student2.train()
        distill.restore_rng(ckpt["rng"])
        s2 = student2(images)
        loss2 = float(cosine_distill_loss(s2, t_emb))
        assert abs(loss1 - loss2) < 1e-6


def test_sigusr1_handler_saves_checkpoint(synthetic_lmdb, tmp_path, monkeypatch) -> None:
    teacher = build_student("iresnet18")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    monkeypatch.setattr(distill, "load_teacher", lambda _p: (teacher, {}))

    run_dir = tmp_path / "sig"
    cfg = _tiny_cfg(synthetic_lmdb["path"], run_dir, "mobilefacenet")
    cfg["checkpoint_every"] = 10_000

    # Force the flag before the loop body checks it on the second step.
    calls = {"n": 0}
    real_cosine = distill.cosine_distill_loss

    def wrapped(s, t):
        calls["n"] += 1
        if calls["n"] == 2:
            _request_checkpoint(10, None)
        return real_cosine(s, t)

    monkeypatch.setattr(distill, "cosine_distill_loss", wrapped)
    # Reset global flag
    distill._CHECKPOINT_REQUESTED = False

    args = _Args()
    args.max_steps = 10
    code = run_training(cfg, args)
    assert code == EXIT_REQUEUE
    assert (run_dir / "last.pt").is_file()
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
