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


def test_resume_from_old_format_checkpoint(synthetic_lmdb, tmp_path, monkeypatch) -> None:
    """Checkpoint from pre-precision code (scaler None) keeps step and best_metric."""
    _fake_teacher(monkeypatch)
    run_dir = tmp_path / "old_ckpt"
    cfg = _tiny_cfg(synthetic_lmdb["path"], run_dir, "mobilefacenet")
    distill._CHECKPOINT_REQUESTED = False
    args = _Args()
    args.max_steps = 2
    assert run_training(cfg, args) == 0
    ckpt = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
    old = {
        k: ckpt[k]
        for k in (
            "student", "optimizer", "scheduler", "epoch", "step",
            "config", "git_commit", "rng", "arcface",
        )
    }
    old["scaler"] = None
    old["best_metric"] = 0.37
    distill.atomic_torch_save(old, run_dir / "last.pt")

    args2 = _Args()
    args2.max_steps = 4
    args2.val_every_steps = 1000
    assert run_training(cfg, args2) == 0
    ckpt2 = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
    assert int(ckpt2["step"]) == 4
    assert float(ckpt2["best_metric"]) >= 0.37


def test_append_csv_upgrades_old_header(tmp_path: Path) -> None:
    import csv

    path = tmp_path / "metrics.csv"
    old_fields = [f for f in distill.METRICS_FIELDS if f not in ("data_wait_s", "compute_s")]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=old_fields)
        w.writeheader()
        w.writerow({"step": 50, "loss": 0.5, "images_per_sec": 30.6})
        w.writerow({"step": 100, "val_top1_retrieval": 0.8})
    distill.append_csv(path, {"step": 150, "data_wait_s": 0.01, "compute_s": 0.2})
    distill.append_csv(path, {"step": 200, "data_wait_s": 0.02, "compute_s": 0.2})

    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == distill.METRICS_FIELDS
        rows = list(reader)
    assert [r["step"] for r in rows] == ["50", "100", "150", "200"]
    assert rows[0]["images_per_sec"] == "30.6" and rows[0]["data_wait_s"] == ""
    assert rows[1]["val_top1_retrieval"] == "0.8"
    assert rows[2]["data_wait_s"] == "0.01"


def test_choose_precision_by_capability(monkeypatch) -> None:
    cuda = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    for cap, expected in (((6, 0), "fp16"), ((8, 0), "bf16"), ((8, 9), "bf16")):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, _c=cap: _c)
        name, dtype = distill.choose_precision("auto", cuda)
        assert name == expected
        assert dtype == (torch.bfloat16 if expected == "bf16" else torch.float16)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (6, 0))
    assert distill.choose_precision("auto", cuda) == ("fp16", torch.float16)
    assert distill.choose_precision("fp32", cuda) == ("fp32", None)
    assert distill.choose_precision("auto", torch.device("cpu")) == ("fp32", None)
