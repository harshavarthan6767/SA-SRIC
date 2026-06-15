"""Reconstruct a full scene from overlapping tile predictions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.models.unet import UNetIR2RGB
from src.training.utils import ensure_dirs


def reconstruct_scene(
    model: torch.nn.Module,
    ir_scene: np.ndarray,
    tile_size: int = 256,
    stride: int = 256,
    device: str = "cuda",
) -> np.ndarray:
    """Reconstruct full scene from tiled predictions with averaging.

    Parameters
    ----------
    model : nn.Module
        Trained model.
    ir_scene : np.ndarray
        Full IR scene of shape [1, H, W], float32.
    tile_size : int
        Tile size for inference.
    stride : int
        Stride between tiles (< tile_size for overlap).
    device : str
        Device.

    Returns
    -------
    np.ndarray
        Reconstructed RGB of shape [3, H, W], float32.
    """
    device_obj = torch.device(device)
    model = model.to(device_obj).eval()

    _, h, w = ir_scene.shape
    output = np.zeros((3, h, w), dtype="float64")
    counts = np.zeros((1, h, w), dtype="float64")

    with torch.no_grad():
        for y in range(0, h - tile_size + 1, stride):
            for x in range(0, w - tile_size + 1, stride):
                tile = ir_scene[:, y : y + tile_size, x : x + tile_size]
                inp = torch.from_numpy(tile).unsqueeze(0).float().to(device_obj)
                pred = model(inp)[0].cpu().numpy()  # [3, H, W]

                output[:, y : y + tile_size, x : x + tile_size] += pred
                counts[:, y : y + tile_size, x : x + tile_size] += 1.0

    # Avoid division by zero
    counts = np.maximum(counts, 1.0)
    output = (output / counts).astype("float32")
    return np.clip(output, 0, 1)


def save_scene_rgb(rgb: np.ndarray, out_path: str | Path) -> None:
    """Save a [3, H, W] float32 array as PNG."""
    ensure_dirs(Path(out_path).parent)
    rgb_hwc = np.transpose(rgb, (1, 2, 0))  # CHW -> HWC
    img = (np.clip(rgb_hwc, 0, 1) * 255).astype("uint8")
    Image.fromarray(img).save(out_path)
    print(f"Saved scene to {out_path}")
