"""Shared fixtures: synthetic HSFace-format LMDB (msgpack, no real faces)."""

from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import lmdb
import msgpack
import numpy as np
import pytest
from PIL import Image

_REPO = Path(__file__).resolve().parents[2]
_TOOLS = _REPO / "tools"
for _p in (str(_REPO), str(_TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _png_bytes(rng: np.random.Generator, size: tuple[int, int] = (112, 112)) -> bytes:
    arr = rng.integers(0, 256, size=(*size, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_synthetic_lmdb(
    path: Path,
    n_identities: int = 40,
    images_per_id: int = 3,
    seed: int = 0,
    label_ids: list[int] | None = None,
) -> dict:
    """Write a tiny LMDB in the authors' exact msgpack format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    rng = np.random.default_rng(seed)
    records: list[tuple[bytes, bytes]] = []
    keys: list[bytes] = []
    idx = 0
    for label in label_ids if label_ids is not None else range(n_identities):
        for _ in range(images_per_id):
            key = f"{idx:08d}".encode("ascii")
            payload = msgpack.dumps((_png_bytes(rng), label), use_bin_type=True)
            keys.append(key)
            records.append((key, payload))
            idx += 1

    env = lmdb.open(str(path), map_size=64 * 1024 * 1024, subdir=False)
    with env.begin(write=True) as txn:
        txn.put(b"__len__", msgpack.dumps(len(records), use_bin_type=True))
        txn.put(b"__keys__", msgpack.dumps(keys, use_bin_type=True))
        txn.put(b"__classnum__", msgpack.dumps(n_identities, use_bin_type=True))
        for key, payload in records:
            txn.put(key, payload)
    env.close()
    return {
        "path": path,
        "n_identities": n_identities,
        "images_per_id": images_per_id,
        "length": len(records),
    }


@pytest.fixture
def synthetic_lmdb(tmp_path: Path) -> dict:
    return build_synthetic_lmdb(tmp_path / "tiny.lmdb", n_identities=40, images_per_id=3)
