"""HSFace LMDB dataset with identity-level train/val split.

Format matches HaiyuWu/SOTA-Face-Recognition-Train-and-Test
``data/data_loader_train_lmdb.py``: msgpack meta keys ``__len__``, ``__keys__``,
``__classnum__``; each record value is msgpack ``(image_bytes, label)``.
Images are already aligned 112×112 RGB. Deserialise with msgpack only — never pickle.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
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


# lmdb >= 2 refuses to open the same environment twice in one process (it was always
# undefined behaviour in LMDB). The train and val datasets, and the metadata helpers,
# all open the same file, so share one handle per (process, path) and reference-count
# close(). Forked DataLoader workers have a different pid and open their own.
_ENVS: dict[tuple[int, str], list] = {}
_ENVS_LOCK = threading.Lock()


class _SharedEnv:
    """An lmdb.Environment shared within a process; close() releases this reference."""

    def __init__(self, key: tuple[int, str], env: lmdb.Environment):
        self._key = key
        self._env = env
        self._closed = False

    def __getattr__(self, name):
        return getattr(self._env, name)

    def close(self) -> None:
        with _ENVS_LOCK:
            if self._closed:
                return
            self._closed = True
            entry = _ENVS.get(self._key)
            if entry is None or entry[0] is not self._env:
                return
            entry[1] -= 1
            if entry[1] == 0:
                del _ENVS[self._key]
                self._env.close()


def open_lmdb_env(
    db_path: str | Path,
    *,
    readahead: bool = False,
) -> lmdb.Environment:
    """Open ``db_path`` read-only. ``readahead`` only applies if no handle is open yet."""
    path = str(db_path)
    key = (os.getpid(), os.path.realpath(path))
    with _ENVS_LOCK:
        entry = _ENVS.get(key)
        if entry is None:
            env = lmdb.open(
                path,
                subdir=Path(path).is_dir(),
                readonly=True,
                lock=False,
                readahead=readahead,
                meminit=False,
            )
            entry = _ENVS[key] = [env, 0]
        entry[1] += 1
        return _SharedEnv(key, entry[0])  # type: ignore[return-value]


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

        if keys is None or classnum is None or indices is None:
            env = open_lmdb_env(self.db_path)
            try:
                length, all_keys, cn = read_lmdb_meta(env)
            finally:
                env.close()
        else:
            length, all_keys, cn = 0, None, 0

        self.keys = keys if keys is not None else all_keys
        self.classnum = classnum if classnum is not None else cn
        # numpy (not a list of Python ints): no per-item refcounts, so forked
        # DataLoader workers keep sharing these pages (matters at 14M records).
        if indices is None:
            self.indices = np.arange(length, dtype=np.int64)
        else:
            self.indices = np.asarray(indices, dtype=np.int64)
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
        real_idx = int(self.indices[index])
        key = self.keys[real_idx]
        if isinstance(key, str):
            key = key.encode("utf-8")
        elif type(key) is not bytes:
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


def _lmdb_data_file(db_path: Path) -> Path:
    """The LMDB data file, or ``data.mdb`` for directory LMDBs."""
    if db_path.is_dir():
        data_mdb = db_path / "data.mdb"
        return data_mdb if data_mdb.is_file() else db_path
    return db_path


def _key_bytes(key) -> bytes:
    if isinstance(key, str):
        return key.encode("utf-8")
    return bytes(key)


def lmdb_identity(
    db_path: Path, length: int, keys: list, classnum: int
) -> str:
    """Content identity: file size + __len__ + __classnum__ + first/last keys.

    Independent of path and mtime, so a node-local copy shares the label cache.
    """
    size = _lmdb_data_file(db_path).stat().st_size
    h = hashlib.sha256()
    h.update(f"{size}|{length}|{classnum}|".encode("utf-8"))
    if keys:
        h.update(_key_bytes(keys[0]))
        h.update(b"|")
        h.update(_key_bytes(keys[-1]))
    return h.hexdigest()[:32]


def _legacy_label_cache_paths(cache_dir: Path, db_path: Path) -> tuple[Path, Path]:
    digest = hashlib.sha256(str(db_path.resolve()).encode("utf-8")).hexdigest()[:32]
    stem = cache_dir / f"labels_{digest}"
    return Path(f"{stem}.npy"), Path(f"{stem}.json")


def label_cache_paths(
    cache_dir: Path, db_path: Path, identity: str | None = None
) -> tuple[Path, Path]:
    if identity is None:
        env = open_lmdb_env(db_path)
        try:
            length, keys, classnum = read_lmdb_meta(env)
        finally:
            env.close()
        identity = lmdb_identity(Path(db_path), length, keys, classnum)
    stem = cache_dir / f"labels_{identity}"
    return Path(f"{stem}.npy"), Path(f"{stem}.json")


def _scan_chunk(db_path: str, keys: list) -> np.ndarray:
    out = np.empty(len(keys), dtype=np.int64)
    env = open_lmdb_env(db_path, readahead=True)
    try:
        with env.begin(write=False) as txn:
            for i, key in enumerate(keys):
                if isinstance(key, str):
                    key = key.encode("utf-8")
                out[i] = int(_msgpack_loads(txn.get(key))[1])
    finally:
        env.close()
    return out


SCAN_PARALLEL_MIN_RECORDS = 200_000
SCAN_CHUNK_RECORDS = 250_000


def _scan_labels(
    db_path: Path,
    length: int,
    keys: list,
    workers: int | None = None,
    chunk: int = SCAN_CHUNK_RECORDS,
) -> np.ndarray:
    """Full LMDB label scan in ``keys`` order (msgpack only, no image decode).

    CPU is ~1M records/s warm, so at 14M records the cost is storage I/O; the
    pool overlaps that latency on network filesystems.

    Large DBs are split into chunks scanned by a process pool (each process has
    its own read-only env); small DBs scan in-process. Output order is the
    ``__keys__`` order either way, so the label cache format is unchanged.
    """
    if workers is None:
        workers = int(os.environ.get("LABEL_SCAN_WORKERS", min(16, os.cpu_count() or 1)))
    if workers <= 1 or length < min(SCAN_PARALLEL_MIN_RECORDS, chunk * 2):
        return _scan_chunk(str(db_path), keys[:length])

    bounds = [(i, min(i + chunk, length)) for i in range(0, length, chunk)]
    labels = np.empty(length, dtype=np.int64)
    t0 = time.perf_counter()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = [pool.submit(_scan_chunk, str(db_path), keys[a:b]) for a, b in bounds]
        for n, ((a, b), fut) in enumerate(zip(bounds, futures), start=1):
            labels[a:b] = fut.result()
            print(
                f"[label_scan] {n}/{len(bounds)} chunks "
                f"({b}/{length} records, {time.perf_counter() - t0:.0f}s)",
                file=sys.stderr,
                flush=True,
            )
    return labels


def _try_load_label_cache(
    npy_path: Path,
    json_path: Path,
    *,
    identity: str,
    length: int,
) -> np.ndarray | None:
    if not npy_path.is_file() or not json_path.is_file():
        return None
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        if int(meta["__len__"]) != length:
            return None
        if meta["identity"] != identity:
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
    identity: str,
    length: int,
) -> np.ndarray:
    """Atomically write cache; if another process finishes first, use theirs."""
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _try_load_label_cache(
        npy_path, json_path, identity=identity, length=length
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
            "identity": identity,
            "__len__": length,
        }
        tmp_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        existing = _try_load_label_cache(
            npy_path, json_path, identity=identity, length=length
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


def _try_load_legacy_label_cache(
    cache_root: Path, db_path: Path, length: int
) -> np.ndarray | None:
    """Pre-identity cache keyed by path + mtime (built on the login node)."""
    npy_path, json_path = _legacy_label_cache_paths(cache_root, db_path)
    if not npy_path.is_file() or not json_path.is_file():
        return None
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        if int(meta["__len__"]) != length:
            return None
        if int(meta["mtime"]) != _lmdb_data_file(db_path).stat().st_mtime_ns:
            return None
        labels = np.load(npy_path, allow_pickle=False)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(labels, np.ndarray) or len(labels) != length:
        return None
    return labels.astype(np.int64, copy=False)


def collect_labels(
    db_path: str | Path,
    cache_dir: str | Path | None = None,
) -> np.ndarray:
    """Return per-image labels, caching under ``cache_dir`` (default scratch).

    Cache is ``labels_<identity>.npy`` plus a sibling JSON; the identity is
    file size + ``__len__`` + ``__classnum__`` + first/last keys, not the path,
    so a node-local copy of the LMDB reuses the cache built on the original.
    An old path-keyed cache for the same unchanged file is migrated, not rescanned.
    """
    db_path = Path(db_path).expanduser()
    cache_root = Path(
        cache_dir if cache_dir is not None else DEFAULT_LABEL_CACHE_DIR
    ).expanduser()

    env = open_lmdb_env(db_path)
    try:
        length, keys, classnum = read_lmdb_meta(env)
    finally:
        env.close()

    identity = lmdb_identity(db_path, length, keys, classnum)
    npy_path, json_path = label_cache_paths(cache_root, db_path, identity)
    cached = _try_load_label_cache(
        npy_path, json_path, identity=identity, length=length
    )
    if cached is not None:
        return cached

    labels = _try_load_legacy_label_cache(cache_root, db_path, length)
    if labels is None:
        labels = _scan_labels(db_path, length, keys)
    return _write_label_cache(
        npy_path,
        json_path,
        labels,
        db_path=db_path,
        identity=identity,
        length=length,
    )


def identity_split_indices(
    labels: np.ndarray,
    hold_out: int = VAL_IDENTITY_HOLD_OUT,
) -> tuple[np.ndarray, np.ndarray, set[int], set[int]]:
    """Hold out the LAST ``hold_out`` identity labels (by numeric label id)."""
    unique = np.unique(labels)
    if len(unique) <= hold_out:
        raise ValueError(
            f"Need >{hold_out} identities for split, found {len(unique)}"
        )
    val_arr = unique[-hold_out:] if hold_out > 0 else unique[:0]
    val_ids = set(int(x) for x in val_arr)
    train_ids = set(int(x) for x in unique[: len(unique) - hold_out])
    is_val = np.isin(labels, val_arr)
    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)
    return train_idx, val_idx, train_ids, val_ids


def _keys_array(keys: list):
    """Fixed-width numpy bytes array (no per-key Python objects) when lossless."""
    if not keys or not all(isinstance(k, (bytes, bytearray)) and not k.endswith(b"\x00") for k in keys):
        return keys  # 'S' dtype would strip trailing NULs
    return np.array(keys, dtype="S")


def subsample_val_indices(
    labels: np.ndarray,
    val_idx: list[int],
    max_images: int,
    seed: int,
) -> list[int]:
    """Deterministic val subsample; every held-out identity kept when possible."""
    val_idx = [int(i) for i in val_idx]
    if max_images <= 0 or len(val_idx) <= max_images:
        return val_idx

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
    # Train labels are remapped to a dense 0..n_train-1 range (the hold-out
    # removes the top ids, but the original ids may also have gaps), so the
    # ArcFace head needs exactly ``len(train_ids)`` classes.
    sorted_train = sorted(train_ids)
    label_remap = {old: new for new, old in enumerate(sorted_train)}
    train_lab = np.searchsorted(np.asarray(sorted_train, dtype=np.int64), labels[train_idx])
    if len(train_lab) and (int(train_lab.min()) != 0 or int(train_lab.max()) != len(train_ids) - 1):
        raise RuntimeError("train label remap is not dense 0..n_train-1")
    keys = _keys_array(keys)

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
        "train_label_min": int(train_lab.min()) if len(train_lab) else 0,
        "train_label_max": int(train_lab.max()) if len(train_lab) else -1,
        "val_identities": len(val_ids),
        "val_id_min": min(val_ids),
        "val_id_max": max(val_ids),
        "hold_out": hold_out,
        "max_val_images": max_val_images,
    }
    return train_ds, val_ds, meta
