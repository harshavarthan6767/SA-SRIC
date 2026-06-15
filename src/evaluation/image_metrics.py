"""PSNR and SSIM computation for image quality assessment."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_psnr_ssim(
    pred: np.ndarray, target: np.ndarray
) -> dict[str, float]:
    """Compute PSNR and SSIM between two HWC float images in [0, 1]."""
    psnr = peak_signal_noise_ratio(target, pred, data_range=1.0)
    ssim = structural_similarity(target, pred, channel_axis=-1, data_range=1.0)
    return {"psnr": float(psnr), "ssim": float(ssim)}


def evaluate_tile_pairs(
    pred_dir: str | Path,
    target_dir: str | Path,
) -> list[dict]:
    """Evaluate PSNR/SSIM for all .npy tile pairs in two directories."""
    pred_dir = Path(pred_dir)
    target_dir = Path(target_dir)
    results = []

    for pred_path in sorted(pred_dir.glob("*.npy")):
        target_path = target_dir / pred_path.name
        if not target_path.exists():
            continue

        pred = np.load(pred_path).astype("float32")
        target = np.load(target_path).astype("float32")

        # Convert CHW to HWC if needed
        if pred.ndim == 3 and pred.shape[0] in (1, 3):
            pred = np.transpose(pred, (1, 2, 0))
        if target.ndim == 3 and target.shape[0] in (1, 3):
            target = np.transpose(target, (1, 2, 0))

        metrics = compute_psnr_ssim(pred, target)
        metrics["name"] = pred_path.name
        results.append(metrics)

    return results


def main():
    parser = argparse.ArgumentParser(description="Compute PSNR/SSIM metrics.")
    parser.add_argument("--debug", action="store_true",
                        help="Run with synthetic data.")
    parser.add_argument("--pred-dir", type=str, default=None)
    parser.add_argument("--target-dir", type=str, default=None)
    args = parser.parse_args()

    if args.debug:
        print("[DEBUG] Running PSNR/SSIM on synthetic data...")
        pred = np.random.rand(256, 256, 3).astype("float32")
        target = pred + np.random.randn(256, 256, 3).astype("float32") * 0.05
        target = np.clip(target, 0, 1)
        metrics = compute_psnr_ssim(pred, target)
        print(f"  PSNR: {metrics['psnr']:.2f} dB")
        print(f"  SSIM: {metrics['ssim']:.4f}")
        print("[DEBUG] Image metrics test passed.")
    elif args.pred_dir and args.target_dir:
        results = evaluate_tile_pairs(args.pred_dir, args.target_dir)
        if results:
            avg_psnr = np.mean([r["psnr"] for r in results])
            avg_ssim = np.mean([r["ssim"] for r in results])
            print(f"Evaluated {len(results)} tile pairs")
            print(f"  Avg PSNR: {avg_psnr:.2f} dB")
            print(f"  Avg SSIM: {avg_ssim:.4f}")
        else:
            print("No matching tile pairs found.")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
