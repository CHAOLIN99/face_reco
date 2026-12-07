"""LFW archive helpers, pairs.txt parsing, and SHA-256 verification."""

from __future__ import annotations

import hashlib
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

# Official LFW downloads (view 2 pairs protocol).
LFW_TGZ_SHA256 = (
    "055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0"
)
PAIRS_SHA256 = (
    "ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592"
)


@dataclass(frozen=True)
class LfwPair:
    """One verification pair from pairs.txt."""

    fold: int
    matched: bool
    name1: str
    idx1: int
    name2: str
    idx2: int

    def path1(self) -> str:
        return image_relpath(self.name1, self.idx1)

    def path2(self) -> str:
        return image_relpath(self.name2, self.idx2)


def image_relpath(name: str, idx: int) -> str:
    """Relative path inside the LFW tree: ``Name/Name_0001.jpg``."""
    return f"{name}/{name}_{idx:04d}.jpg"


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(path: Path, expected: str) -> str:
    """Return the hex digest; raise ``ValueError`` if it does not match."""
    got = sha256_file(path)
    if got.lower() != expected.lower():
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {got}"
        )
    return got


def verify_lfw_inputs(data_dir: Path) -> tuple[str, str]:
    """Verify ``lfw.tgz`` and ``pairs.txt`` under ``data_dir``; return digests."""
    tgz = data_dir / "lfw.tgz"
    pairs = data_dir / "pairs.txt"
    if not tgz.is_file():
        raise FileNotFoundError(f"Missing LFW archive: {tgz}")
    if not pairs.is_file():
        raise FileNotFoundError(f"Missing pairs file: {pairs}")
    tgz_hash = verify_checksum(tgz, LFW_TGZ_SHA256)
    pairs_hash = verify_checksum(pairs, PAIRS_SHA256)
    return tgz_hash, pairs_hash


def parse_pairs_txt(text: str) -> list[LfwPair]:
    """Parse official LFW ``pairs.txt`` contents into pairs with fold indices.

    Format:
      - Line 1: ``<n_folds>\\t<n_pairs_per_set>``
      - Each fold: ``n`` matched lines (``name\\ti\\tj``) then ``n`` mismatched
        lines (``name1\\ti\\tname2\\tj``).
    """
    lines = text.splitlines()
    if not lines:
        raise ValueError("pairs.txt is empty")

    header = lines[0].split()
    if len(header) != 2:
        raise ValueError(f"Malformed pairs.txt header: {lines[0]!r}")
    try:
        n_folds = int(header[0])
        n_per_set = int(header[1])
    except ValueError as exc:
        raise ValueError(f"Malformed pairs.txt header: {lines[0]!r}") from exc
    if n_folds <= 0 or n_per_set <= 0:
        raise ValueError(f"Invalid pairs.txt header counts: {lines[0]!r}")

    expected = 1 + n_folds * 2 * n_per_set
    if len(lines) < expected:
        raise ValueError(
            f"pairs.txt too short: need {expected} lines, got {len(lines)}"
        )

    pairs: list[LfwPair] = []
    cursor = 1
    for fold in range(n_folds):
        for _ in range(n_per_set):
            pairs.append(_parse_match_line(lines[cursor], fold))
            cursor += 1
        for _ in range(n_per_set):
            pairs.append(_parse_mismatch_line(lines[cursor], fold))
            cursor += 1

    if cursor < len(lines) and any(line.strip() for line in lines[cursor:]):
        raise ValueError(
            f"Unexpected trailing content after fold data at line {cursor + 1}"
        )
    return pairs


def load_pairs(pairs_path: Path) -> list[LfwPair]:
    text = pairs_path.read_text(encoding="utf-8")
    return parse_pairs_txt(text)


def _parse_match_line(line: str, fold: int) -> LfwPair:
    parts = line.split()
    if len(parts) != 3:
        raise ValueError(f"Malformed match line (fold {fold}): {line!r}")
    name, a, b = parts
    try:
        idx1 = int(a)
        idx2 = int(b)
    except ValueError as exc:
        raise ValueError(f"Malformed match line (fold {fold}): {line!r}") from exc
    if idx1 <= 0 or idx2 <= 0:
        raise ValueError(f"Non-positive image index in match line: {line!r}")
    return LfwPair(
        fold=fold,
        matched=True,
        name1=name,
        idx1=idx1,
        name2=name,
        idx2=idx2,
    )


def _parse_mismatch_line(line: str, fold: int) -> LfwPair:
    parts = line.split()
    if len(parts) != 4:
        raise ValueError(f"Malformed mismatch line (fold {fold}): {line!r}")
    name1, a, name2, b = parts
    try:
        idx1 = int(a)
        idx2 = int(b)
    except ValueError as exc:
        raise ValueError(
            f"Malformed mismatch line (fold {fold}): {line!r}"
        ) from exc
    if idx1 <= 0 or idx2 <= 0:
        raise ValueError(f"Non-positive image index in mismatch line: {line!r}")
    return LfwPair(
        fold=fold,
        matched=False,
        name1=name1,
        idx1=idx1,
        name2=name2,
        idx2=idx2,
    )


class LfwImageStore:
    """Read LFW JPEGs from an extracted tree or directly from ``lfw.tgz``."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.tgz_path = self.data_dir / "lfw.tgz"
        extracted = self.data_dir / "lfw"
        self._extracted_root: Path | None = (
            extracted if extracted.is_dir() else None
        )
        self._tar: tarfile.TarFile | None = None
        self._member_index: dict[str, tarfile.TarInfo] | None = None

    def close(self) -> None:
        if self._tar is not None:
            self._tar.close()
            self._tar = None

    def __enter__(self) -> LfwImageStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def read_jpeg_bytes(self, relpath: str) -> bytes:
        if self._extracted_root is not None:
            path = self._extracted_root / relpath
            if not path.is_file():
                raise FileNotFoundError(f"Missing LFW image: {path}")
            return path.read_bytes()
        member_name = f"lfw/{relpath}"
        tar = self._ensure_tar()
        assert self._member_index is not None
        info = self._member_index.get(member_name)
        if info is None:
            raise FileNotFoundError(f"Missing LFW image in archive: {member_name}")
        extracted = tar.extractfile(info)
        if extracted is None:
            raise FileNotFoundError(f"Cannot extract {member_name}")
        with extracted:
            return extracted.read()

    def ensure_extracted(self) -> Path:
        """Extract ``lfw.tgz`` into ``data_dir/lfw/`` if needed; return that root."""
        root = self.data_dir / "lfw"
        if root.is_dir() and any(root.iterdir()):
            self._extracted_root = root
            return root
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(self.tgz_path, "r:gz") as tar:
            tar.extractall(path=self.data_dir, filter="data")
        # Archive root folder is "lfw/".
        if not root.is_dir():
            raise RuntimeError(f"Extraction did not create {root}")
        self._extracted_root = root
        return root

    def iter_unique_relpaths(self, pairs: list[LfwPair]) -> Iterator[str]:
        seen: set[str] = set()
        for pair in pairs:
            for rel in (pair.path1(), pair.path2()):
                if rel not in seen:
                    seen.add(rel)
                    yield rel

    def _ensure_tar(self) -> tarfile.TarFile:
        if self._tar is None:
            self._tar = tarfile.open(self.tgz_path, "r:gz")
            self._member_index = {
                m.name: m for m in self._tar.getmembers() if m.isfile()
            }
        return self._tar
