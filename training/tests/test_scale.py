"""Step 5 (large-scale training): bigger students, DDP sampler, losses, schedule, erasing."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

import training.distill as distill
from training.data import (
    _scan_labels,
    build_train_val_datasets,
    open_lmdb_env,
    read_lmdb_meta,
)
from training.distill import EpochSeededSampler, build_scheduler, random_erasing
from training.models import build_student
from training.tests.conftest import build_synthetic_lmdb
from training.tests.test_train import _Args, _fake_teacher, _tiny_cfg


@pytest.mark.parametrize("name,min_params", [("iresnet50", 30e6), ("iresnet100", 50e6)])
def test_big_students_build_and_forward(name: str, min_params: float) -> None:
    model = build_student(name).eval()
    assert sum(p.numel() for p in model.parameters()) > min_params
    with torch.no_grad():
        out = model(torch.randn(2, 3, 112, 112))
    assert out.shape == (2, 512)


def _shards(length, usable, world, batch, epoch, seed=7, skip=0):
    return [
        list(
            EpochSeededSampler(
                length, seed, epoch=epoch, skip=skip, usable=usable,
                rank=r, world_size=world, batch_size=batch,
            )
        )
        for r in range(world)
    ]


def test_sampler_shards_disjoint_cover_and_deterministic() -> None:
    length, world, batch = 1003, 4, 8
    usable = (length // (world * batch)) * world * batch
    a = _shards(length, usable, world, batch, epoch=3)
    b = _shards(length, usable, world, batch, epoch=3)
    assert a == b
    flat = [i for shard in a for i in shard]
    assert len(flat) == usable == len(set(flat))
    g = torch.Generator()
    g.manual_seed(7 + 1_000_003 * 3)
    assert set(flat) == set(torch.randperm(length, generator=g)[:usable].tolist())
    assert all(len(s) == usable // world for s in a)
    assert a != _shards(length, usable, world, batch, epoch=4)


def test_sampler_resume_skip_matches_tail_and_single_process_unchanged() -> None:
    length, world, batch = 400, 2, 5
    usable = (length // (world * batch)) * world * batch
    full = _shards(length, usable, world, batch, epoch=1)
    skipped = _shards(length, usable, world, batch, epoch=1, skip=3 * batch)
    assert [s[3 * batch:] for s in full] == skipped
    # world_size=1 is the plain shuffled prefix (pre-DDP behaviour).
    single = list(EpochSeededSampler(length, 7, epoch=1, usable=390))
    g = torch.Generator()
    g.manual_seed(7 + 1_000_003)
    assert single == torch.randperm(length, generator=g).tolist()[:390]
    with pytest.raises(ValueError):
        EpochSeededSampler(length, 7, usable=399, rank=0, world_size=2, batch_size=5)


def _sched(cfg, steps_per_epoch=10):
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=cfg["lr"])
    sched, total = build_scheduler(opt, cfg, steps_per_epoch)
    lrs = []
    for _ in range(total):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return lrs


def test_step_schedule_milestones_and_warmup() -> None:
    cfg = {"lr": 0.1, "epochs": 8, "warmup_epochs": 1.0, "lr_schedule": "step",
           "lr_milestones": [3, 5, 7], "lr_gamma": 0.1}
    lrs = _sched(cfg)
    assert lrs[0] == pytest.approx(0.01) and lrs[9] == pytest.approx(0.1)  # warmup
    assert lrs[10] == pytest.approx(0.1) and lrs[29] == pytest.approx(0.1)
    assert lrs[30] == pytest.approx(0.01) and lrs[49] == pytest.approx(0.01)
    assert lrs[50] == pytest.approx(0.001) and lrs[70] == pytest.approx(0.0001)
    with pytest.raises(ValueError):
        _sched({"lr": 0.1, "epochs": 2, "lr_schedule": "step"})


def test_default_schedule_is_cosine() -> None:
    lrs = _sched({"lr": 0.1, "epochs": 4, "warmup_epochs": 0.0})
    assert lrs[0] == pytest.approx(0.1) and lrs[-1] < 0.001 and lrs[20] < lrs[10] < lrs[1]


def test_random_erasing_only_changes_student_copy() -> None:
    torch.manual_seed(0)
    x = torch.rand(16, 3, 112, 112) * 2 - 1
    ref = x.clone()
    y = random_erasing(x, p=1.0)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert torch.equal(x, ref)  # teacher input untouched
    assert not torch.equal(y, x)
    assert torch.equal(random_erasing(x, p=0.0), x)


class _Spy(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.seen = []

    def forward(self, x):
        self.seen.append(x.detach().clone())
        return self.inner(x)


def test_train_erasing_student_only_and_distill_weight_zero_has_no_teacher(
    synthetic_lmdb, tmp_path, monkeypatch
) -> None:
    calls = {"teacher": 0}

    def no_teacher(_p):
        calls["teacher"] += 1
        raise AssertionError("teacher must not be built when distill_weight == 0")

    monkeypatch.setattr(distill, "load_teacher", no_teacher)
    cfg = _tiny_cfg(synthetic_lmdb["path"], tmp_path / "arc_only", "mobilefacenet")
    cfg.update(arcface_weight=1.0, distill_weight=0.0, random_erasing=True)
    distill._CHECKPOINT_REQUESTED = False
    args = _Args()
    args.max_steps = 3
    assert distill.run_training(cfg, args) == 0
    assert calls["teacher"] == 0
    ck = torch.load(tmp_path / "arc_only" / "last.pt", map_location="cpu", weights_only=True)
    assert ck["arcface"]["weight"].shape[0] == 35  # 40 ids - 5 held out

    # Both losses on, erasing on: teacher sees the clean batch, student the erased one.
    _fake_teacher(monkeypatch)
    spy_t = _Spy(distill.load_teacher(None)[0])
    monkeypatch.setattr(distill, "load_teacher", lambda _p: (spy_t, {}))
    monkeypatch.setattr(
        distill, "random_erasing",
        lambda im: random_erasing(im, p=1.0),
    )
    cfg2 = _tiny_cfg(synthetic_lmdb["path"], tmp_path / "both", "mobilefacenet")
    cfg2.update(arcface_weight=1.0, distill_weight=0.5, random_erasing=True)
    args2 = _Args()
    args2.max_steps = 2
    assert distill.run_training(cfg2, args2) == 0
    assert spy_t.seen and all(float((t == 0).float().mean()) < 0.05 for t in spy_t.seen)


def test_label_remap_dense_with_gaps_and_holdout(tmp_path: Path) -> None:
    ids = [i * 3 + 1 for i in range(30)]  # gaps: 1, 4, 7, ...
    info = build_synthetic_lmdb(tmp_path / "gap.lmdb", n_identities=30, images_per_id=2, label_ids=ids)
    train_ds, val_ds, meta = build_train_val_datasets(
        info["path"], hold_out=4, label_cache_dir=tmp_path / "c", max_val_images=None
    )
    assert meta["train_identities"] == 26
    assert (meta["train_label_min"], meta["train_label_max"]) == (0, 25)
    seen = {train_ds[i][1] for i in range(len(train_ds))}
    assert seen == set(range(26))
    assert {int(val_ds[i][1]) for i in range(len(val_ds))} == set(ids[-4:])


def test_parallel_scan_matches_sequential(synthetic_lmdb) -> None:
    env = open_lmdb_env(synthetic_lmdb["path"])
    length, keys, _ = read_lmdb_meta(env)
    env.close()
    seq = _scan_labels(synthetic_lmdb["path"], length, keys, workers=1)
    par = _scan_labels(synthetic_lmdb["path"], length, keys, workers=2, chunk=25)
    assert np.array_equal(seq, par) and len(seq) == length
    assert seq[:3].tolist() == [0, 0, 0] and seq[-1] == 39


def _ddp_worker(rank: int, world: int, port: int, cfg: dict, tmp: str) -> None:
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
        RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank),
    )
    import training.distill as d
    from training.models import build_student as bs

    teacher = bs("iresnet18").eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    d.load_teacher = lambda _p: (teacher, {})
    args = _Args()
    args.max_steps = 3
    args.val_every_steps = 3
    code = d.run_training(cfg, args)
    assert code == 0


def test_ddp_two_process_gloo(synthetic_lmdb, tmp_path) -> None:
    import socket
    import time

    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cfg = _tiny_cfg(synthetic_lmdb["path"], tmp_path / "ddp", "mobilefacenet")
    cfg.update(arcface_weight=1.0, distill_weight=1.0, random_erasing=True, batch_size=4)
    t0 = time.time()
    mp.spawn(_ddp_worker, args=(2, port, cfg, str(tmp_path)), nprocs=2, join=True)
    ck = torch.load(tmp_path / "ddp" / "last.pt", map_location="cpu", weights_only=True)
    assert ck["step"] == 3 and ck["world_size"] == 2
    assert (tmp_path / "ddp" / "metrics.csv").is_file()
    assert time.time() - t0 < 60


def _resume_worker(rank: int, port: int, cfg: dict, out_dir: str, steps: int) -> None:
    import json

    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
        RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank),
    )
    import training.distill as d
    from training.data import HSFaceLMDB
    from training.models import StudentWithHead

    seen: list[int] = []
    consumed = {"n": 0}
    real_get, real_fwd = HSFaceLMDB.__getitem__, StudentWithHead.forward

    def get(self, i):
        seen.append(int(self.indices[i]))
        return real_get(self, i)

    def fwd(self, *a, **k):
        consumed["n"] = len(seen)  # excludes the batch the loader prefetches after the last step
        return real_fwd(self, *a, **k)

    HSFaceLMDB.__getitem__, StudentWithHead.forward = get, fwd
    args = _Args()
    args.max_steps = steps
    assert d.run_training(cfg, args) == 0
    path = Path(out_dir) / f"rank{rank}.json"
    prev = json.loads(path.read_text()) if path.exists() else []
    path.write_text(json.dumps(prev + seen[: consumed["n"]]))


def _spawn_resume(cfg, tmp: Path, name: str, phases: list[int]) -> list[list[int]]:
    import json
    import socket

    import torch.multiprocessing as mp

    out = tmp / name
    out.mkdir()
    cfg = dict(cfg, run_dir=str(tmp / f"run_{name}"))
    for steps in phases:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        mp.spawn(_resume_worker, args=(port, cfg, str(out), steps), nprocs=2, join=True)
    return [json.loads((out / f"rank{r}.json").read_text()) for r in range(2)]


def test_ddp_resume_sees_same_indices_as_uninterrupted(synthetic_lmdb, tmp_path) -> None:
    cfg = _tiny_cfg(synthetic_lmdb["path"], tmp_path / "unused", "mobilefacenet")
    cfg.update(arcface_weight=1.0, distill_weight=0.0, batch_size=4, max_val_images=8)
    full = _spawn_resume(cfg, tmp_path, "full", [4])
    resumed = _spawn_resume(cfg, tmp_path, "resumed", [2, 4])
    assert [len(r) for r in full] == [16, 16]
    assert resumed == full  # per rank, in order
    assert sorted(i for r in resumed for i in r) == sorted(i for r in full for i in r)
    assert not set(resumed[0]) & set(resumed[1])


def test_nonfinite_loss_exits_without_saving_and_grad_clip_runs(
    synthetic_lmdb, tmp_path, monkeypatch
) -> None:
    _fake_teacher(monkeypatch)
    cfg = _tiny_cfg(synthetic_lmdb["path"], tmp_path / "nan", "mobilefacenet")
    cfg["grad_clip_norm"] = 1.0
    distill._CHECKPOINT_REQUESTED = False
    real = distill.cosine_distill_loss
    monkeypatch.setattr(distill, "cosine_distill_loss", lambda s, t: real(s, t) * float("nan"))
    args = _Args()
    args.max_steps = 3
    assert distill.run_training(cfg, args) == distill.EXIT_NONFINITE
    assert not (tmp_path / "nan" / "last.pt").exists()
    monkeypatch.setattr(distill, "cosine_distill_loss", real)
    cfg["run_dir"] = str(tmp_path / "clip")
    assert distill.run_training(cfg, args) == 0
