"""Evaluate a model on the full test set."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.models.unet import UNetIR2RGB
from src.models.sasric_model import SASRICModel
from src.evaluation.image_metrics import compute_psnr_ssim

def evaluate_test_set(checkpoint_path: str, test_dir: str, device: str = "cuda", model_type: str = "unet"):
    device_obj = torch.device(device)
    if model_type == "unet":
        model = UNetIR2RGB(in_channels=1, out_channels=3, base=64).to(device_obj)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device_obj, weights_only=True))
    elif model_type == "sasric":
        model = SASRICModel(in_channels=1, base=64, semantic_classes=5).to(device_obj)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device_obj, weights_only=False))
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    model.eval()

    ir_dir = Path(test_dir) / "ir"
    rgb_dir = Path(test_dir) / "rgb"

    ir_files = sorted(ir_dir.glob("*.npy"))
    if not ir_files:
        print(f"No test files found in {ir_dir}")
        return

    results = []
    
    with torch.no_grad():
        for ir_path in tqdm(ir_files, desc="Evaluating test set"):
            rgb_path = rgb_dir / ir_path.name
            if not rgb_path.exists():
                continue
            
            ir = np.load(ir_path).astype("float32")
            target = np.load(rgb_path).astype("float32")
            
            # Predict
            x = torch.from_numpy(ir).unsqueeze(0).to(device_obj)
            if model_type == "unet":
                pred = model(x)[0].cpu().numpy()
            else:
                pred = model(x)["rgb"][0].cpu().numpy()
            
            # CHW to HWC for metric calculation
            pred_hwc = np.transpose(pred, (1, 2, 0))
            pred_hwc = np.clip(pred_hwc, 0, 1)
            
            target_hwc = np.transpose(target, (1, 2, 0))
            target_hwc = np.clip(target_hwc, 0, 1)
            
            metrics = compute_psnr_ssim(pred_hwc, target_hwc)
            results.append(metrics)

    if results:
        avg_psnr = np.mean([r["psnr"] for r in results])
        avg_ssim = np.mean([r["ssim"] for r in results])
        print(f"Evaluated {len(results)} tiles.")
        print(f"  Avg PSNR: {avg_psnr:.2f} dB")
        print(f"  Avg SSIM: {avg_ssim:.4f}")
    else:
        print("No valid target files found.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test-dir", type=str, default="data/tiles/test")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--model-type", type=str, default="unet", choices=["unet", "sasric"])
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()
    
    test_dir = f"data/tiles/{args.split}" if args.split else args.test_dir
    evaluate_test_set(args.checkpoint, test_dir, args.device, args.model_type)
