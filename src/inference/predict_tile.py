"""Single-tile inference: load model, predict RGB from IR tile."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.models.unet import UNetIR2RGB
from src.training.utils import ensure_dirs, generate_debug_tiles


def predict_tile(
    checkpoint: str | Path,
    ir_npy: str | Path,
    out_png: str | Path,
    device: str = "cuda",
    in_channels: int = 1,
    out_channels: int = 3,
    base: int = 64,
) -> np.ndarray:
    """Run inference on a single IR tile and save as PNG."""
    device_obj = torch.device(device)
    model = UNetIR2RGB(
        in_channels=in_channels, out_channels=out_channels, base=base
    ).to(device_obj)
    model.load_state_dict(torch.load(checkpoint, map_location=device_obj, weights_only=True))
    model.eval()

    ir = np.load(ir_npy).astype("float32")
    x = torch.from_numpy(ir).unsqueeze(0).to(device_obj)

    with torch.no_grad():
        pred = model(x)[0].cpu().numpy()

    # CHW -> HWC
    pred = np.transpose(pred, (1, 2, 0))
    pred = (np.clip(pred, 0, 1) * 255).astype("uint8")

    ensure_dirs(Path(out_png).parent)
    Image.fromarray(pred).save(out_png)
    print(f"Saved prediction to {out_png}")
    return pred


def make_comparison_grid(
    ir_npy: str | Path,
    rgb_gt_npy: str | Path,
    pred_rgb: np.ndarray,
    out_path: str | Path,
) -> None:
    """Save a side-by-side comparison: IR | GT RGB | Predicted RGB."""
    ir = np.load(ir_npy).astype("float32")
    if ir.ndim == 3 and ir.shape[0] == 1:
        ir = ir[0]  # [H, W]
    ir_rgb = np.stack([ir, ir, ir], axis=-1)  # grayscale -> 3ch
    ir_rgb = (np.clip(ir_rgb, 0, 1) * 255).astype("uint8")

    rgb_gt = np.load(rgb_gt_npy).astype("float32")
    if rgb_gt.ndim == 3 and rgb_gt.shape[0] == 3:
        rgb_gt = np.transpose(rgb_gt, (1, 2, 0))  # CHW -> HWC
    rgb_gt = (np.clip(rgb_gt, 0, 1) * 255).astype("uint8")

    grid = np.concatenate([ir_rgb, rgb_gt, pred_rgb], axis=1)
    ensure_dirs(Path(out_path).parent)
    Image.fromarray(grid).save(out_path)
    print(f"Saved comparison grid to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Run inference on IR tile.")
    parser.add_argument("--debug", action="store_true",
                        help="Run debug inference with synthetic data.")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--output", type=str, default="outputs/predictions/prediction.png")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if args.debug:
        print("[DEBUG] Running inference with synthetic data...")
        debug_root = generate_debug_tiles(num_tiles=4)
        ir_files = sorted((debug_root / "ir").glob("*.npy"))
        rgb_files = sorted((debug_root / "rgb").glob("*.npy"))

        # Create a tiny model, save checkpoint, run inference
        model = UNetIR2RGB(in_channels=1, out_channels=3, base=16).to(device)
        ckpt_path = "checkpoints/debug_inference_test.pth"
        ensure_dirs("checkpoints")
        torch.save(model.state_dict(), ckpt_path)

        out_png = "outputs/predictions/debug_prediction.png"
        pred = predict_tile(ckpt_path, str(ir_files[0]), out_png, device=device,
                            base=16)

        grid_path = "outputs/comparison_grids/debug_grid.png"
        make_comparison_grid(str(ir_files[0]), str(rgb_files[0]), pred, grid_path)

        print("[DEBUG] Inference test passed.")
    elif args.checkpoint and args.input:
        predict_tile(args.checkpoint, args.input, args.output, device=device)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
