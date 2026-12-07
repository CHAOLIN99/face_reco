#!/usr/bin/env python3
"""Download the pinned HSFace300K teacher and assert its SHA-256."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"
for p in (REPO_ROOT, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from teacher_common import (  # noqa: E402
    DEFAULT_MODELS_DIR,
    EXPECTED_PTH_SHA256,
    PINNED_REVISION,
    REPO_ID,
    WEIGHTS_REPO_PATH,
    assert_sha256,
    download_teacher_weights,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory for Hugging Face local_dir download",
    )
    p.add_argument(
        "--revision",
        type=str,
        default=PINNED_REVISION,
        help=f"HF revision (default pinned {PINNED_REVISION})",
    )
    args = p.parse_args(argv)

    models_dir = args.models_dir.expanduser()
    print(f"Downloading {REPO_ID}/{WEIGHTS_REPO_PATH} @ {args.revision}")
    print(f"→ {models_dir}")
    weights = download_teacher_weights(models_dir, revision=args.revision)
    digest = assert_sha256(weights, EXPECTED_PTH_SHA256, WEIGHTS_REPO_PATH)
    print(f"OK: {weights} ({weights.stat().st_size} bytes)")
    print(f"SHA-256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
