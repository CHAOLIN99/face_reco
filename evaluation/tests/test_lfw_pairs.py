"""pairs.txt parsing tests (synthetic text only — no LFW files)."""

from __future__ import annotations

import pytest

from evaluation.lfw import parse_pairs_txt


def _header(folds: int = 2, n: int = 2) -> str:
    return f"{folds}\t{n}"


def test_parse_match_and_mismatch_with_fold_boundaries() -> None:
    # 2 folds × (2 match + 2 mismatch)
    text = "\n".join(
        [
            _header(2, 2),
            # fold 0 matches
            "Alice\t1\t2",
            "Bob\t3\t4",
            # fold 0 mismatches
            "Alice\t1\tCarol\t1",
            "Bob\t1\tDave\t2",
            # fold 1 matches
            "Eve\t1\t2",
            "Frank\t5\t6",
            # fold 1 mismatches
            "Eve\t1\tGrace\t1",
            "Frank\t1\tHeidi\t2",
        ]
    )
    pairs = parse_pairs_txt(text)
    assert len(pairs) == 8

    assert pairs[0].fold == 0 and pairs[0].matched is True
    assert pairs[0].name1 == "Alice" and pairs[0].idx1 == 1 and pairs[0].idx2 == 2
    assert pairs[0].path1() == "Alice/Alice_0001.jpg"
    assert pairs[0].path2() == "Alice/Alice_0002.jpg"

    assert pairs[2].fold == 0 and pairs[2].matched is False
    assert pairs[2].name1 == "Alice" and pairs[2].name2 == "Carol"

    assert pairs[4].fold == 1 and pairs[4].matched is True
    assert pairs[4].name1 == "Eve"
    assert pairs[7].fold == 1 and pairs[7].matched is False
    assert pairs[7].name2 == "Heidi"


def test_rejects_malformed_header() -> None:
    with pytest.raises(ValueError, match="header"):
        parse_pairs_txt("not-a-header\nAlice\t1\t2")


def test_rejects_malformed_match_line() -> None:
    text = "\n".join([_header(1, 1), "Alice\t1", "Alice\t1\tBob\t1"])
    with pytest.raises(ValueError, match="match"):
        parse_pairs_txt(text)


def test_rejects_malformed_mismatch_line() -> None:
    text = "\n".join([_header(1, 1), "Alice\t1\t2", "Alice\t1\tBob"])
    with pytest.raises(ValueError, match="mismatch"):
        parse_pairs_txt(text)


def test_rejects_non_positive_index() -> None:
    text = "\n".join([_header(1, 1), "Alice\t0\t1", "Alice\t1\tBob\t1"])
    with pytest.raises(ValueError, match="index"):
        parse_pairs_txt(text)


def test_rejects_truncated_file() -> None:
    text = "\n".join([_header(1, 2), "Alice\t1\t2"])
    with pytest.raises(ValueError, match="too short"):
        parse_pairs_txt(text)
