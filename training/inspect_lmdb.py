#!/usr/bin/env python3
"""Inspect an HSFace-style training LMDB (msgpack meta + records).

Prints __len__, __classnum__, sample keys, decodes 3 random records, and checks
label range. Also builds (or reuses) the label cache used by training — run this
on the login node before any Slurm job so the expensive scan happens once.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.data import (  # noqa: E402
    DEFAULT_LABEL_CACHE_DIR,
    collect_labels,
    decode_record,
    label_cache_paths,
    open_lmdb_env,
    read_lmdb_meta,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lmdb_path", type=Path, help="Path to .lmdb file or directory")
    p.add_argument("--samples", type=int, default=3, help="Random records to decode")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--label-cache-dir",
        type=Path,
        default=None,
        help="Label cache dir (default: scratch cache used by training)",
    )
    args = p.parse_args(argv)

    path = args.lmdb_path.expanduser()
    if not path.exists():
        print(f"Missing LMDB path: {path}", file=sys.stderr)
        return 1

    env = open_lmdb_env(path)
    try:
        length, keys, classnum = read_lmdb_meta(env)
        print(f"path: {path}")
        print(f"__len__: {length}")
        print(f"__classnum__: {classnum}")
        print(f"__keys__ sample (first 5): {keys[:5]}")
        print(f"__keys__ sample (last 3): {keys[-3:]}")

        rng = random.Random(args.seed)
        sample_idx = sorted(rng.sample(range(length), k=min(args.samples, length)))
        labels_seen: list[int] = []
        with env.begin(write=False) as txn:
            for i in sample_idx:
                key = keys[i]
                raw_key = key.encode("utf-8") if isinstance(key, str) else key
                byteflow = txn.get(raw_key)
                if byteflow is None:
                    print(f"  index={i} key={key!r}: MISSING", file=sys.stderr)
                    return 2
                img, label = decode_record(byteflow)
                labels_seen.append(label)
                print(
                    f"  index={i} key={key!r}: size={img.size} mode={img.mode} "
                    f"label={label}"
                )

        # Spot-check label range over a larger random sample
        probe_n = min(1000, length)
        probe_idx = rng.sample(range(length), k=probe_n)
        lab_min, lab_max = None, None
        with env.begin(write=False) as txn:
            for i in probe_idx:
                key = keys[i]
                raw_key = key.encode("utf-8") if isinstance(key, str) else key
                _, label = decode_record(txn.get(raw_key))
                lab_min = label if lab_min is None else min(lab_min, label)
                lab_max = label if lab_max is None else max(lab_max, label)

        print(f"label range over {probe_n} probes: [{lab_min}, {lab_max}]")
        if lab_min is None or lab_max is None:
            print("No labels decoded", file=sys.stderr)
            return 3
        if lab_min < 0 or lab_max >= classnum:
            print(
                f"WARNING: labels [{lab_min}, {lab_max}] outside [0, {classnum})",
                file=sys.stderr,
            )
        else:
            print(f"label range OK vs __classnum__={classnum}")
    finally:
        env.close()

    cache_dir = (
        args.label_cache_dir.expanduser()
        if args.label_cache_dir is not None
        else DEFAULT_LABEL_CACHE_DIR
    )
    print(f"Building/reusing label cache under {cache_dir} …", flush=True)
    labels = collect_labels(path, cache_dir=cache_dir)
    npy_path, json_path = label_cache_paths(cache_dir, path)
    print(
        f"label cache ready: n={len(labels)} npy={npy_path} meta={json_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
