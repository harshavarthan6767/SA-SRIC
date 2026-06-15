"""Frechet Inception Distance (FID) computation."""
from __future__ import annotations

import torch
from torchmetrics.image.fid import FrechetInceptionDistance


def compute_fid(
    real_loader,
    fake_loader,
    device: str = "cuda",
) -> float:
    """Compute FID between real and generated image distributions.

    Parameters
    ----------
    real_loader : iterable
        Yields batches of real RGB images as tensors [B, 3, H, W] in [0, 1].
    fake_loader : iterable
        Yields batches of generated RGB images as tensors [B, 3, H, W] in [0, 1].
    device : str
        Device to use.

    Returns
    -------
    float
        FID score (lower is better).
    """
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)

    with torch.no_grad():
        for real in real_loader:
            imgs = real.to(device).float().clamp(0, 1)
            fid.update(imgs, real=True)

        for fake in fake_loader:
            imgs = fake.to(device).float().clamp(0, 1)
            fid.update(imgs, real=False)

    return float(fid.compute().item())
