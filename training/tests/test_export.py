"""Student ONNX export smoke (random weights, no ship)."""

from __future__ import annotations

from pathlib import Path

import onnx
import torch

from export_embedder import export_onnx
from training.models import build_student


def test_random_student_onnx_names_and_shape(tmp_path: Path) -> None:
    for name in ("iresnet18", "mobilefacenet"):
        model = build_student(name)
        model.eval()
        out = tmp_path / f"{name}.onnx"
        export_onnx(model, out)
        m = onnx.load(str(out))
        assert [i.name for i in m.graph.input] == ["input"]
        assert [o.name for o in m.graph.output] == ["embedding"]
        with torch.no_grad():
            y = model(torch.randn(2, 3, 112, 112))
        assert tuple(y.shape) == (2, 512)
