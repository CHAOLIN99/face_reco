"""Cosine distillation loss unit tests."""

from __future__ import annotations

import torch

from training.distill import cosine_distill_loss


def test_identical_embeddings_loss_zero() -> None:
    x = torch.randn(8, 512)
    loss = cosine_distill_loss(x, x.clone())
    assert float(loss) < 1e-6


def test_orthogonal_embeddings_loss_near_one() -> None:
    a = torch.zeros(4, 512)
    b = torch.zeros(4, 512)
    a[:, 0] = 1.0
    b[:, 1] = 1.0
    loss = cosine_distill_loss(a, b)
    assert abs(float(loss) - 1.0) < 1e-5
