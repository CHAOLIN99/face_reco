"""HSFace LMDB dataset with identity-level train/val split.

Format matches HaiyuWu/SOTA-Face-Recognition-Train-and-Test
``data/data_loader_train_lmdb.py``: msgpack meta keys ``__len__``, ``__keys__``,
``__classnum__``; each record value is msgpack ``(image_bytes, label)``.
Images are already aligned 112×112 RGB. Deserialise with msgpack only — never pickle.
"""

from __future__ import annotations

import hashlib
import json
import os
from io import BytesIO
from pathlib import Path
from typing import Callable

import lmdb
import msgpack
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

VAL_IDENTITY_HOLD_OUT = 500
DEFAULT_LABEL_CACHE_DIR = (
    Path.home() / "nobackup" / "autodelete" / "face_reco" / "cache"
)


def _msgpack_loads(raw: bytes):
    return msgpack.loads(raw, raw=False, strict_map_key=False)


def open_lmdb_env(
    db_path: str | Path,
    *,
    readahead: bool = False,
) -> lmdb.Environment:
    path = str(db_path)
    return lmdb.open(
        path,
        subdir=Path(path).is_dir(),
        readonly=True,
        lock=False,
        readahead=readahead,
        meminit=False,
    )


def read_lmdb_meta(env: lmdb.Environment) -> tuple[int, list, int]:
    with env.begin(write=False) as txn:
        length = int(_msgpack_loads(txn.get(b"__len__")))
        keys = _msgpack_loads(txn.get(b"__keys__"))
        classnum = int(_msgpack_loads(txn.get(b"__classnum__")))
    if not isinstance(keys, list):
        raise RuntimeError(f"Expected __keys__ list, got {type(keys)}")
    if len(keys) != length:
        raise RuntimeError(f"__len__={length} but len(__keys__)={len(keys)}")
    return length, keys, classnum


def decode_record(byteflow: bytes) -> tuple[Image.Image, int]:
    unpacked = _msgpack_loads(byteflow)
    if not isinstance(unpacked, (list, tuple)) or len(unpacked) < 2:
        raise RuntimeError(f"Bad LMDB record layout: {type(unpacked)}")
    imgbuf, label = unpacked[0], unpacked[1]
    if isinstance(imgbuf, str):
        imgbuf = imgbuf.encode("latin-1")
    img = Image.open(BytesIO(imgbuf)).convert("RGB")
    return img, int(label)


def preprocess_pil(img: Image.Image, flip: bool = False) -> torch.Tensor:
    """RGB PIL → float32 CHW in [-1, 1], optional horizontal flip."""
    arr = np.asarray(img, dtype=np.uint8)
    if flip:
        arr = np.ascontiguousarray(arr[:, ::-1, :])
    x = arr.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = np.transpose(x, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(x))


class HSFaceLMDB(Dataset):
    """LMDB face dataset. Opens one env per DataLoader worker (lazy)."""

    def __init__(
        self,
        db_path: str | Path,
        indices: list[int] | None = None,
        keys: list | None = None,
        classnum: int | None = None,
        augment: bool = False,
        label_remap: dict[int, int] | None = None,
        transform: Callable[[Image.Image, bool], torch.Tensor] | None = None,
    ):
        self.db_path = str(db_path)
        self.augment = augment
        self.label_remap = label_remap
        self.transform = transform or preprocess_pil
        self._env: lmdb.Environment | None = None

        env = open_lmdb_env(self.db_path)
        try:
            length, all_keys, cn = read_lmdb_meta(env)
        finally:
            env.close()

        self.keys = keys if keys is not None else all_keys
        self.classnum = classnum if classnum is not None else cn
        if indices is None:
            self.indices = list(range(length))
        else:
            self.indices = list(indices)
        self.length = len(self.indices)

    def _get_env(self) -> lmdb.Environment:
        if self._env is None:
            self._env = open_lmdb_env(self.db_path)
        return self._env

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_env"] = None
        return state

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        real_idx = self.indices[index]
        key = self.keys[real_idx]
        if isinstance(key, str):
            key = key.encode("utf-8")
        elif not isinstance(key, (bytes, bytearray)):
            key = bytes(key)

        env = self._get_env()
        with env.begin(write=False) as txn:
            byteflow = txn.get(key)
        if byteflow is None:
            raise RuntimeError(f"Missing LMDB key at index {real_idx}")

        img, label = decode_record(byteflow)
        if self.label_remap is not None:
            label = self.label_remap[label]
        flip = bool(self.augment and torch.rand(1).item() < 0.5)
        tensor = self.transform(img, flip)
        return tensor, label


def _lmdb_mtime_ns(db_path: Path) -> int:
    """mtime of the LMDB file, or of ``data.mdb`` for directory LMDBs."""
    if db_path.is_dir():
        data_mdb = db_path / "data.mdb"
        target = data_mdb if data_mdb.is_file() else db_path
    else:
        target = db_path
    return target.stat().st_mtime_ns


def label_cache_paths(cache_dir: Path, db_path: Path) -> tuple[Path, Path]:
    digest = hashlib.sha256(str(db_path.resolve()).encode("utf-8")).hexdigest()[:32]
    stem = cache_dir / f"labels_{digest}"
    return Path(f"{stem}.npy"), Path(f"{stem}.json")


def _scan_labels(db_path: Path, length: int, keys: list) -> np.ndarray:
    """Full LMDB label scan (msgpack only). Expensive on ~1M-record DBs."""
    labels = np.empty(length, dtype=np.int64)
    # Sequential full scan: readahead helps on HDD/network filesystems.
    env = open_lmdb_env(db_path, readahead=True)
    try:
        with env.begin(write=False) as txn:
            for i in range(length):
                key = keys[i]
                if isinstance(key, str):
                    key = key.encode("utf-8")
                unpacked = _msgpack_loads(txn.get(key))
                labels[i] = int(unpacked[1])
    finally:
        env.close()
    return labels


def _try_load_label_cache(
    npy_path: Path,
    json_path: Path,
    *,
    db_path: Path,
    length: int,
    mtime_ns: int,
) -> np.ndarray | None:
    if not npy_path.is_file() or not json_path.is_file():
        return None
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        if int(meta["__len__"]) != length:
            return None
        if int(meta["mtime"]) != mtime_ns:
            return None
        if Path(meta["lmdb_path"]).resolve() != db_path.resolve():
            return None
        labels = np.load(npy_path, allow_pickle=False)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(labels, np.ndarray) or len(labels) != length:
        return None
    return labels.astype(np.int64, copy=False)


def _cache_tmp_suffix() -> str:
    """Unique per-process temp suffix (avoids clobbering concurrent cache builds)."""
    parts = [str(os.getpid())]
    job = os.environ.get("SLURM_JOB_ID")
    if job:
        parts.insert(0, job)
    return ".".join(parts)


def _write_label_cache(
    npy_path: Path,
    json_path: Path,
    labels: np.ndarray,
    *,
    db_path: Path,
    length: int,
    mtime_ns: int,
) -> np.ndarray:
    """Atomically write cache; if another process finishes first, use theirs."""
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _try_load_label_cache(
        npy_path,
        json_path,
        db_path=db_path,
        length=length,
        mtime_ns=mtime_ns,
    )
    if existing is not None:
        return existing

    suffix = _cache_tmp_suffix()
    tmp_npy = npy_path.parent / f".{npy_path.name}.{suffix}.tmp"
    tmp_json = json_path.parent / f".{json_path.name}.{suffix}.tmp"
    try:
        with tmp_npy.open("wb") as f:
            np.save(f, labels)
        meta = {
            "lmdb_path": str(db_path.resolve()),
            "__len__": length,
            "mtime": mtime_ns,
        }
        tmp_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        existing = _try_load_label_cache(
            npy_path,
            json_path,
            db_path=db_path,
            length=length,
            mtime_ns=mtime_ns,
        )
        if existing is not None:
            return existing

        os.replace(tmp_npy, npy_path)
        os.replace(tmp_json, json_path)
    finally:
        for tmp in (tmp_npy, tmp_json):
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return labels


def collect_labels(
    db_path: str | Path,
    cache_dir: str | Path | None = None,
) -> np.ndarray:
    """Return per-image labels, caching under ``cache_dir`` (default scratch).

    Cache is ``labels_<hash>.npy`` plus a sibling JSON with ``lmdb_path``,
    ``__len__``, and file ``mtime``. Reused when len and mtime still match;
    otherwise rebuilt. Avoids re-scanning ~1M LMDB records on every start /
    Slurm requeue.
    """
    db_path = Path(db_path).expanduser()
    cache_root = Path(
        cache_dir if cache_dir is not None else DEFAULT_LABEL_CACHE_DIR
    ).expanduser()

    env = open_lmdb_env(db_path)
    try:
        length, keys, _ = read_lmdb_meta(env)
    finally:
        env.close()

    mtime_ns = _lmdb_mtime_ns(db_path)
    npy_path, json_path = label_cache_paths(cache_root, db_path)
    cached = _try_load_label_cache(
        npy_path,
        json_path,
        db_path=db_path,
        length=length,
        mtime_ns=mtime_ns,
    )
    if cached is not None:
        return cached

    labels = _scan_labels(db_path, length, keys)
    return _write_label_cache(
        npy_path,
        json_path,
        labels,
        db_path=db_path,
        length=length,
        mtime_ns=mtime_ns,
    )


def identity_split_indices(
    labels: np.ndarray,
    hold_out: int = VAL_IDENTITY_HOLD_OUT,
) -> tuple[list[int], list[int], set[int], set[int]]:
    """Hold out the LAST ``hold_out`` identity labels (by numeric label id)."""
    unique = np.unique(labels)
    if len(unique) <= hold_out:
        raise ValueError(
            f"Need >{hold_out} identities for split, found {len(unique)}"
        )
    sorted_ids = np.sort(unique)
    val_ids = set(int(x) for x in sorted_ids[-hold_out:])
    train_ids = set(int(x) for x in sorted_ids[:-hold_out])
    train_idx = [i for i, y in enumerate(labels) if int(y) in train_ids]
    val_idx = [i for i, y in enumerate(labels) if int(y) in val_ids]
    return train_idx, val_idx, train_ids, val_ids


def subsample_val_indices(
    labels: np.ndarray,
    val_idx: list[int],
    max_images: int,
    seed: int,
) -> list[int]:
    """Deterministic val subsample; every held-out identity kept when possible."""
    if max_images <= 0 or len(val_idx) <= max_images:
        return list(val_idx)

    by_id: dict[int, list[int]] = {}
    for i in val_idx:
        by_id.setdefault(int(labels[i]), []).append(i)

    rng = np.random.default_rng(seed)
    id_order = sorted(by_id.keys())
    chosen: list[int] = []
    chosen_set: set[int] = set()

    if len(id_order) >= max_images:
        # More identities than the cap: keep one image from max_images identities.
        pick_ids = id_order if len(id_order) == max_images else list(
            rng.choice(id_order, size=max_images, replace=False)
        )
        pick_ids = sorted(int(x) for x in pick_ids)
        for lid in pick_ids:
            opts = by_id[lid]
            idx = int(opts[int(rng.integers(0, len(opts)))])
            chosen.append(idx)
        return chosen

    for lid in id_order:
        opts = by_id[lid]
        idx = int(opts[int(rng.integers(0, len(opts)))])
        chosen.append(idx)
        chosen_set.add(idx)

    remaining = [i for i in val_idx if i not in chosen_set]
    rng.shuffle(remaining)
    need = max_images - len(chosen)
    chosen.extend(remaining[:need])
    return chosen


def build_train_val_datasets(
    db_path: str | Path,
    hold_out: int = VAL_IDENTITY_HOLD_OUT,
    labels: np.ndarray | None = None,
    label_cache_dir: str | Path | None = None,
    max_val_images: int | None = 10_000,
    val_sample_seed: int = 42,
) -> tuple[HSFaceLMDB, HSFaceLMDB, dict]:
    """Build train/val datasets with identity-level hold-out of last N labels."""
    env = open_lmdb_env(db_path)
    try:
        length, keys, classnum = read_lmdb_meta(env)
    finally:
        env.close()

    if labels is None:
        labels = collect_labels(db_path, cache_dir=label_cache_dir)

    if len(labels) != length:
        raise RuntimeError(f"label scan length {len(labels)} != __len__ {length}")

    train_idx, val_idx, train_ids, val_ids = identity_split_indices(labels, hold_out)
    if max_val_images is not None:
        val_idx = subsample_val_indices(
            labels, val_idx, int(max_val_images), int(val_sample_seed)
        )
    sorted_train = sorted(train_ids)
    label_remap = {old: new for new, old in enumerate(sorted_train)}

    train_ds = HSFaceLMDB(
        db_path,
        indices=train_idx,
        keys=keys,
        classnum=len(train_ids),
        augment=True,
        label_remap=label_remap,
    )
    val_ds = HSFaceLMDB(
        db_path,
        indices=val_idx,
        keys=keys,
        classnum=len(val_ids),
        augment=False,
        label_remap=None,
    )
    meta = {
        "total_images": length,
        "classnum": classnum,
        "train_images": len(train_idx),
        "val_images": len(val_idx),
        "train_identities": len(train_ids),
        "val_identities": len(val_ids),
        "val_id_min": min(val_ids),
        "val_id_max": max(val_ids),
        "hold_out": hold_out,
        "max_val_images": max_val_images,
    }
    return train_ds, val_ds, meta
