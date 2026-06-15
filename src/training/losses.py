"""Loss functions for SA-SRIC training."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeLoss(nn.Module):
    """Sobel gradient-based edge loss (L1 between gradient maps)."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        )
        ky = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        )
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

    def gradient(self, x: torch.Tensor) -> torch.Tensor:
        """Compute gradient magnitude per channel."""
        channels = x.shape[1]
        kx = self.kx.repeat(channels, 1, 1, 1)
        ky = self.ky.repeat(channels, 1, 1, 1)
        gx = F.conv2d(x, kx, padding=1, groups=channels)
        gy = F.conv2d(x, ky, padding=1, groups=channels)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self.gradient(pred), self.gradient(target))


class GANLoss(nn.Module):
    """Vanilla GAN loss using BCEWithLogitsLoss."""

    def __init__(self):
        super().__init__()
        self.loss = nn.BCEWithLogitsLoss()

    def forward(self, pred: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
        return self.loss(pred, target)
