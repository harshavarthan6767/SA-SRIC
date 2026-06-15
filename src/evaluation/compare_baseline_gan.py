"""Visually compare baseline UNet against SA-SRIC GAN generator."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.models.unet import UNetIR2RGB
from src.models.sasric_model import SASRICModel
from src.training.utils import ensure_dirs


def load_unet(checkpoint_path: str, device: torch.device):
    model = UNetIR2RGB(in_channels=1, out_channels=3, base=64).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    return model


def load_sasric(checkpoint_path: str, device: torch.device):
    model = SASRICModel(in_channels=1, base=64, semantic_classes=5).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=False))
    model.eval()
    return model


def tensor_to_img(tensor: torch.Tensor) -> np.ndarray:
    """Convert [C, H, W] tensor in [0, 1] to [H, W, C] uint8 array."""
    arr = tensor.cpu().numpy()
    arr = np.transpose(arr, (1, 2, 0))
    arr = (np.clip(arr, 0, 1) * 255).astype("uint8")
    return arr


def make_comparison_grid(
    ir_path: Path,
    rgb_path: Path,
    baseline_model,
    gan_model,
    out_path: Path,
    device: torch.device
):
    # Load inputs
    ir = np.load(ir_path).astype("float32")
    rgb_gt = np.load(rgb_path).astype("float32")
    
    x = torch.from_numpy(ir).unsqueeze(0).to(device)
    
    with torch.no_grad():
        # Baseline
        base_pred = baseline_model(x)[0]
        # GAN
        gan_out = gan_model(x)
        gan_pred = gan_out["rgb"][0]
        
        if "sem_logits" in gan_out:
            sem_logits = gan_out["sem_logits"][0]
            sem_pred = torch.argmax(sem_logits, dim=0).cpu().numpy()
        else:
            sem_pred = np.zeros_like(ir[0], dtype=np.uint8)

    # Convert to images
    ir_img = tensor_to_img(torch.from_numpy(ir).repeat(3, 1, 1))
    gt_img = tensor_to_img(torch.from_numpy(rgb_gt))
    base_img = tensor_to_img(base_pred)
    gan_img = tensor_to_img(gan_pred)
    
    # Calculate Abs Errors
    base_err = np.abs(base_img.astype(float) - gt_img.astype(float)).astype(np.uint8)
    gan_err = np.abs(gan_img.astype(float) - gt_img.astype(float)).astype(np.uint8)
    
    # Colorize semantic mask
    colors = np.array([
        [0, 0, 0],       # 0: background
        [0, 0, 255],     # 1: water
        [0, 255, 0],     # 2: vegetation
        [255, 0, 0],     # 3: built-up
        [128, 128, 128], # 4: bare soil
    ], dtype=np.uint8)
    sem_img = colors[sem_pred]

    # Combine into grid (1 row)
    grid = np.concatenate([
        ir_img, gt_img, base_img, gan_img, base_err, gan_err, sem_img
    ], axis=1)

    ensure_dirs(out_path.parent)
    Image.fromarray(grid).save(out_path)


def main():
    parser = argparse.ArgumentParser(description="Compare Baseline vs GAN")
    parser.add_argument("--baseline-checkpoint", type=str, required=True)
    parser.add_argument("--gan-checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)

    print(f"Loading baseline model from {args.baseline_checkpoint}")
    baseline_model = load_unet(args.baseline_checkpoint, device)

    print(f"Loading GAN generator from {args.gan_checkpoint}")
    try:
        gan_model = load_sasric(args.gan_checkpoint, device)
    except Exception as e:
        print(f"Failed to load GAN model. Ensure the checkpoint matches SASRICModel. Error: {e}")
        return

    test_dir = Path(f"data/tiles/{args.split}")
    ir_dir = test_dir / "ir"
    rgb_dir = test_dir / "rgb"

    ir_files = sorted(ir_dir.glob("*.npy"))
    if not ir_files:
        print(f"No test files found in {ir_dir}")
        return

    out_dir = Path("outputs/comparison_grids/baseline_vs_gan")
    ensure_dirs(out_dir)

    count = min(args.count, len(ir_files))
    print(f"Generating {count} comparison grids...")

    for i in tqdm(range(count)):
        ir_path = ir_files[i]
        rgb_path = rgb_dir / ir_path.name
        
        if not rgb_path.exists():
            continue
            
        out_path = out_dir / ir_path.name.replace(".npy", ".png")
        make_comparison_grid(ir_path, rgb_path, baseline_model, gan_model, out_path, device)

    print(f"Done! Grids saved to {out_dir}")

if __name__ == "__main__":
    main()
