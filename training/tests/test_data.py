"""LMDB dataset + inspect_lmdb tests (synthetic only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import training.data as data_mod
from training.data import (
    build_train_val_datasets,
    collect_labels,
    identity_split_indices,
    label_cache_paths,
)
from training.inspect_lmdb import main as inspect_main


def test_synthetic_lmdb_meta_and_split(synthetic_lmdb: dict, tmp_path: Path) -> None:
    path = synthetic_lmdb["path"]
    cache_dir = tmp_path / "labels_cache"
    labels = collect_labels(path, cache_dir=cache_dir)
    assert len(labels) == synthetic_lmdb["length"]
    assert labels.min() == 0
    assert labels.max() == synthetic_lmdb["n_identities"] - 1

    hold_out = 5
    train_idx, val_idx, train_ids, val_ids = identity_split_indices(labels, hold_out)
    assert val_ids == set(range(35, 40))
    assert train_ids.isdisjoint(val_ids)
    assert len(train_idx) + len(val_idx) == len(labels)
    assert all(int(labels[i]) in train_ids for i in train_idx)
    assert all(int(labels[i]) in val_ids for i in val_idx)

    train_ds, val_ds, meta = build_train_val_datasets(path, hold_out=hold_out, labels=labels)
    assert meta["val_identities"] == hold_out
    assert meta["train_identities"] == 40 - hold_out
    assert len(train_ds) == len(train_idx)
    assert len(val_ds) == len(val_idx)

    # Val identities never appear in train labels (after remap, train labels are 0..N-1)
    train_labels = {train_ds[i][1] for i in range(len(train_ds))}
    assert train_labels == set(range(40 - hold_out))

    img, _lab = train_ds[0]
    assert img.shape == (3, 112, 112)
    assert img.dtype == torch.float32
    assert -1.05 <= float(img.min()) <= float(img.max()) <= 1.05


def test_label_cache_reuse_and_len_invalidation(
    synthetic_lmdb: dict, tmp_path: Path, monkeypatch
) -> None:
    path = Path(synthetic_lmdb["path"])
    cache_dir = tmp_path / "label_cache"
    calls = {"n": 0}
    real_scan = data_mod._scan_labels

    def counting_scan(*args, **kwargs):
        calls["n"] += 1
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(data_mod, "_scan_labels", counting_scan)

    labels1 = collect_labels(path, cache_dir=cache_dir)
    assert calls["n"] == 1
    npy_path, json_path = label_cache_paths(cache_dir, path)
    assert npy_path.is_file() and json_path.is_file()
    loaded = np.load(npy_path, allow_pickle=False)
    np.testing.assert_array_equal(loaded, labels1)

    labels2 = collect_labels(path, cache_dir=cache_dir)
    assert calls["n"] == 1
    np.testing.assert_array_equal(labels1, labels2)

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    meta["__len__"] = int(meta["__len__"]) + 1
    json_path.write_text(json.dumps(meta), encoding="utf-8")

    labels3 = collect_labels(path, cache_dir=cache_dir)
    assert calls["n"] == 2
    np.testing.assert_array_equal(labels1, labels3)


def test_inspect_lmdb(synthetic_lmdb: dict, tmp_path: Path, capsys) -> None:
    cache_dir = tmp_path / "inspect_cache"
    code = inspect_main(
        [
            str(synthetic_lmdb["path"]),
            "--samples",
            "3",
            "--seed",
            "1",
            "--label-cache-dir",
            str(cache_dir),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "__len__: 120" in out
    assert "__classnum__: 40" in out
    assert "label range OK" in out
    assert "label cache ready" in out
    npy_path, json_path = label_cache_paths(cache_dir, Path(synthetic_lmdb["path"]))
    assert npy_path.is_file() and json_path.is_file()


def test_subsample_val_keeps_all_identities(
    synthetic_lmdb: dict, tmp_path: Path
) -> None:
    from training.data import subsample_val_indices

    path = synthetic_lmdb["path"]
    labels = collect_labels(path, cache_dir=tmp_path / "cache")
    _, val_idx, _, val_ids = identity_split_indices(labels, hold_out=5)
    # Cap below full val size but above identity count → every id retained.
    capped = subsample_val_indices(labels, val_idx, max_images=8, seed=0)
    assert len(capped) == 8
    retained = {int(labels[i]) for i in capped}
    assert retained == val_ids


def test_label_cache_legacy_migration_and_copy_reuse(
    synthetic_lmdb: dict, tmp_path: Path, monkeypatch
) -> None:
    """Old path+mtime cache is migrated without a rescan; a copied LMDB reuses it."""
    import shutil

    path = Path(synthetic_lmdb["path"])
    cache_dir = tmp_path / "label_cache"
    env = data_mod.open_lmdb_env(path)
    try:
        length, keys, _ = data_mod.read_lmdb_meta(env)
    finally:
        env.close()
    expected = data_mod._scan_labels(path, length, keys)
    legacy_npy, legacy_json = data_mod._legacy_label_cache_paths(cache_dir, path)
    cache_dir.mkdir(parents=True)
    np.save(legacy_npy, expected)
    legacy_json.write_text(
        json.dumps(
            {
                "lmdb_path": str(path.resolve()),
                "__len__": synthetic_lmdb["length"],
                "mtime": data_mod._lmdb_data_file(path).stat().st_mtime_ns,
            }
        ),
        encoding="utf-8",
    )

    def no_scan(*args, **kwargs):
        raise AssertionError("label scan should not run")

    monkeypatch.setattr(data_mod, "_scan_labels", no_scan)
    np.testing.assert_array_equal(collect_labels(path, cache_dir=cache_dir), expected)
    assert label_cache_paths(cache_dir, path)[0].is_file()

    copy_dir = tmp_path / "node_local"
    copy_dir.mkdir()
    copy = copy_dir / path.name
    if path.is_dir():
        shutil.copytree(path, copy)
    else:
        shutil.copy(path, copy)
    np.testing.assert_array_equal(collect_labels(copy, cache_dir=cache_dir), expected)
