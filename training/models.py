"""Student face-embedding backbones for distillation."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

from training.mobilefacenet import MobileFaceNet


def _ensure_tools_on_path() -> None:
    tools_dir = Path(__file__).resolve().parents[1] / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))


def build_iresnet18(num_features: int = 512, dropout: float = 0.4) -> nn.Module:
    """IResNet-18 student (mode=normal). Reuses tools/iresnet.py."""
    _ensure_tools_on_path()
    from iresnet import iresnet

    return iresnet("18", dropout=dropout, num_features=num_features, fp16=False, mode="normal")


def build_iresnet(arch: str, num_features: int = 512, dropout: float = 0.4) -> nn.Module:
    """IResNet-<arch> student, plain "normal" blocks (not SE). Reuses tools/iresnet.py."""
    _ensure_tools_on_path()
    from iresnet import iresnet

    return iresnet(arch, dropout=dropout, num_features=num_features, fp16=False, mode="normal")


def build_mobilefacenet(num_features: int = 512) -> nn.Module:
    """MobileFaceNet student (MIT, TreB1eN/InsightFace_Pytorch)."""
    return MobileFaceNet(embedding_size=num_features)


def build_student(name: str, num_features: int = 512, dropout: float | None = None) -> nn.Module:
    """``dropout`` applies to the IResNets only (default 0.4); MobileFaceNet ignores it."""
    key = name.strip().lower()
    drop = 0.4 if dropout is None else float(dropout)
    if key in {"iresnet18", "r18", "ir18"}:
        return build_iresnet18(num_features=num_features, dropout=drop)
    if key in {"iresnet50", "r50", "ir50"}:
        return build_iresnet("50", num_features=num_features, dropout=drop)
    if key in {"iresnet100", "r100", "ir100"}:
        return build_iresnet("100", num_features=num_features, dropout=drop)
    if key in {"mobilefacenet", "mfn", "mobile_face_net"}:
        return build_mobilefacenet(num_features=num_features)
    raise ValueError(f"Unknown student architecture: {name!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def fp32_size_bytes(model: nn.Module) -> int:
    return count_parameters(model) * 4


def report_model_size(model: nn.Module) -> dict[str, float | int]:
    n = count_parameters(model)
    b = n * 4
    return {
        "num_parameters": n,
        "fp32_bytes": b,
        "fp32_mib": b / (1024 * 1024),
    }


class ArcFaceHead(nn.Module):
    """Optional ArcFace classification head (disabled when weight=0)."""

    def __init__(
        self,
        embedding_size: int,
        num_classes: int,
        s: float = 64.0,
        m: float = 0.5,
    ):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.randn(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m = float(torch.cos(torch.tensor(m)))
        self.sin_m = float(torch.sin(torch.tensor(m)))
        self.th = float(torch.cos(torch.tensor(torch.pi - m)))
        self.mm = self.sin_m * m

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = nn.functional.normalize(embeddings, dim=1)
        w = nn.functional.normalize(self.weight, dim=1)
        cosine = emb @ w.t()
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        sine = torch.sqrt((1.0 - cosine * cosine).clamp(min=1e-7))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.s
        return logits


class StudentWithHead(nn.Module):
    """Student + optional ArcFace head as one module, so DDP wraps (and reduces) both.

    The head runs in fp32 with autocast off: with s=64 the bf16/fp16 cosine
    rounding error would be amplified into the logits.
    """

    def __init__(self, student: nn.Module, head: ArcFaceHead | None = None):
        super().__init__()
        self.student = student
        self.head = head

    def forward(
        self, images: torch.Tensor, labels: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        emb = self.student(images)
        logits = None
        if self.head is not None and labels is not None:
            with torch.autocast(device_type=emb.device.type, enabled=False):
                logits = self.head(emb.float(), labels)
        return emb, logits
