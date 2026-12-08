"""--embedder / --label option of run_lfw (no models or LFW files needed)."""

from __future__ import annotations

import json

import pytest

from evaluation.pipelines import embedder_io_dims
from evaluation.run_lfw import (
    PIPELINE_VERSION,
    _cache_fingerprint,
    build_parser,
    main,
    output_tag,
)


def _meta(embedder_sha: str) -> dict[str, object]:
    return {"detector_sha256": "yy", "embedder_sha256": embedder_sha}


def test_fingerprint_differs_per_embedder_sha_and_label() -> None:
    teacher = _cache_fingerprint("hsface", _meta("aa"))
    student_a = _cache_fingerprint("hsface", _meta("bb"), "r18")
    student_b = _cache_fingerprint("hsface", _meta("cc"), "r18")
    student_other_label = _cache_fingerprint("hsface", _meta("bb"), "mfn")
    assert len({teacher, student_a, student_b, student_other_label}) == 4


def test_teacher_fingerprint_has_no_label() -> None:
    fp = json.loads(_cache_fingerprint("hsface", _meta("aa")))
    assert fp == {
        "pipeline_version": PIPELINE_VERSION,
        "model": "hsface",
        "detector_sha256": "yy",
        "embedder_sha256": "aa",
    }


def test_parser_accepts_embedder_and_label() -> None:
    args = build_parser().parse_args(
        ["--model", "hsface", "--embedder", "m.onnx", "--label", "r18",
         "--data", "d", "--out", "o"]
    )
    assert str(args.embedder) == "m.onnx" and args.label == "r18"


_BASE = ["--data", "d", "--out", "o"]


@pytest.mark.parametrize(
    "argv",
    [
        ["--model", "hsface", "--embedder", "m.onnx", *_BASE],
        ["--model", "hsface", "--label", "r18", *_BASE],
        ["--model", "dlib", "--embedder", "m.onnx", "--label", "r18", *_BASE],
        ["--model", "hsface", "--embedder", "m.onnx", "--label", "../x", *_BASE],
        ["--model", "hsface", "--embedder", "m.onnx", "--label", "hsface", *_BASE],
        ["--model", "hsface", "--embedder", "m.onnx", "--label", "dlib", *_BASE],
    ],
)
def test_invalid_combinations_rejected(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        main(argv)


def test_output_tag() -> None:
    assert output_tag("hsface", None) == "hsface"
    assert output_tag("hsface", "r18_int8") == "r18_int8"
    for bad in ("hsface", "dlib", "a/b", ""):
        with pytest.raises(ValueError):
            output_tag("hsface", bad)


def test_embedder_io_dims() -> None:
    assert embedder_io_dims([1, 3, 112, 112], [1, 128]) == 128
    assert embedder_io_dims([1, 3, 112, 112], ["batch", "dim"]) == 512
    assert embedder_io_dims(["N", 3, "h", "w"], [1, 512]) == 512
    with pytest.raises(ValueError):
        embedder_io_dims([1, 3, 160, 160], [1, 512])
