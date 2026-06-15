"""PyTorch dataset for paired IR / RGB / semantic tiles, with CLI tools."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


# --------------------------------------------------------------------------
# Semantic class color map
# --------------------------------------------------------------------------
SEM_COLORS = {
    0: (0, 0, 0),        # background — black
    1: (0, 100, 255),    # water — blue
    2: (0, 200, 0),      # vegetation — green
    3: (255, 120, 0),    # built-up — orange
    4: (160, 100, 40),   # bare soil — brown
}

SEM_NAMES = {
    0: "background",
    1: "water",
    2: "vegetation",
    3: "built-up",
    4: "bare/soil",
}


# --------------------------------------------------------------------------
# Dataset class (unchanged interface)
# --------------------------------------------------------------------------
class IRRGBDataset(Dataset):
    """Load paired IR, RGB, and (optional) semantic .npy tiles."""

    def __init__(self, root: str | Path, use_semantic: bool = True):
        self.root = Path(root)
        self.ir_files = sorted((self.root / "ir").glob("*.npy"))
        self.use_semantic = use_semantic
        if len(self.ir_files) == 0:
            raise RuntimeError(f"No IR tiles found in {self.root / 'ir'}")

    def __len__(self) -> int:
        return len(self.ir_files)

    def __getitem__(self, idx: int) -> dict:
        ir_path = self.ir_files[idx]
        name = ir_path.name

        ir = np.load(ir_path).astype("float32")
        rgb = np.load(self.root / "rgb" / name).astype("float32")

        sample = {
            "ir": torch.from_numpy(ir),
            "rgb": torch.from_numpy(rgb),
            "name": name,
        }

        if self.use_semantic:
            sem = np.load(self.root / "sem" / name).astype("int64")
            sample["sem"] = torch.from_numpy(sem)

        return sample


# --------------------------------------------------------------------------
# CLI: --check
# --------------------------------------------------------------------------
def check_dataset(root: str | Path) -> None:
    """Print dataset statistics: counts, shapes, ranges, class distribution."""
    root = Path(root)
    ir_dir = root / "ir"
    rgb_dir = root / "rgb"
    sem_dir = root / "sem"

    ir_files = sorted(ir_dir.glob("*.npy"))
    if not ir_files:
        print(f"ERROR: No .npy files found in {ir_dir}")
        return

    print("=" * 60)
    print(f"Dataset Check: {root}")
    print("=" * 60)
    print(f"  Samples: {len(ir_files)}")
    print(f"  Example: {ir_files[0].name}")
    print()

    # Sample first tile for shapes
    ir = np.load(ir_files[0])
    print(f"  IR  shape={ir.shape}  dtype={ir.dtype}  min={ir.min():.4f}  max={ir.max():.4f}")

    rgb_path = rgb_dir / ir_files[0].name
    if rgb_path.exists():
        rgb = np.load(rgb_path)
        print(f"  RGB shape={rgb.shape}  dtype={rgb.dtype}  min={rgb.min():.4f}  max={rgb.max():.4f}")
    else:
        print(f"  RGB MISSING: {rgb_path}")

    sem_path = sem_dir / ir_files[0].name
    if sem_path.exists():
        sem = np.load(sem_path)
        print(f"  SEM shape={sem.shape}  dtype={sem.dtype}  unique={np.unique(sem).tolist()}")
    else:
        print(f"  SEM MISSING: {sem_path}")

    # Compute class distribution across all semantic tiles (sample at most 100 randomly if large)
    import random
    files_to_sample = list(ir_files)
    if len(files_to_sample) > 100:
        rng = random.Random(42)
        files_to_sample = rng.sample(files_to_sample, 100)
        print(f"\n  Class distribution (randomly sampled 100 of {len(ir_files)} tiles):")
    else:
        print(f"\n  Class distribution (sampled from all {len(ir_files)} tiles):")

    total_counts = Counter()
    for f in files_to_sample:
        sp = sem_dir / f.name
        if sp.exists():
            s = np.load(sp)
            labels, counts = np.unique(s, return_counts=True)
            for lbl, cnt in zip(labels, counts):
                total_counts[int(lbl)] += int(cnt)

    grand_total = sum(total_counts.values())
    if grand_total > 0:
        for lbl in sorted(total_counts.keys()):
            cnt = total_counts[lbl]
            pct = 100.0 * cnt / grand_total
            name = SEM_NAMES.get(lbl, f"class_{lbl}")
            print(f"    {lbl} ({name:>12}): {cnt:>12,} px  ({pct:5.1f}%)")
    print()


# --------------------------------------------------------------------------
# CLI: --visualize
# --------------------------------------------------------------------------
def sem_to_rgb(sem: np.ndarray) -> np.ndarray:
    """Convert [H, W] semantic mask to [H, W, 3] RGB using SEM_COLORS."""
    h, w = sem.shape
    rgb = np.zeros((h, w, 3), dtype="uint8")
    for lbl, color in SEM_COLORS.items():
        rgb[sem == lbl] = color
    return rgb


def visualize_dataset(root: str | Path, count: int = 5) -> None:
    """Save preview grids: IR | RGB target | Semantic mask."""
    from PIL import Image

    root = Path(root)
    ir_dir = root / "ir"
    rgb_dir = root / "rgb"
    sem_dir = root / "sem"
    out_dir = Path("outputs/comparison_grids")
    out_dir.mkdir(parents=True, exist_ok=True)

    ir_files = sorted(ir_dir.glob("*.npy"))
    if not ir_files:
        print(f"ERROR: No .npy files found in {ir_dir}")
        return

    count = min(count, len(ir_files))
    print(f"Generating {count} preview grid(s) from {root}...")

    for i in range(count):
        name = ir_files[i].name

        # IR: [1, H, W] -> [H, W, 3] grayscale
        ir = np.load(ir_files[i]).astype("float32")
        if ir.ndim == 3 and ir.shape[0] == 1:
            ir = ir[0]
        ir_vis = np.stack([ir, ir, ir], axis=-1)
        ir_vis = (np.clip(ir_vis, 0, 1) * 255).astype("uint8")

        # RGB: [3, H, W] -> [H, W, 3]
        rgb_path = rgb_dir / name
        if rgb_path.exists():
            rgb = np.load(rgb_path).astype("float32")
            if rgb.ndim == 3 and rgb.shape[0] == 3:
                rgb = np.transpose(rgb, (1, 2, 0))
            rgb_vis = (np.clip(rgb, 0, 1) * 255).astype("uint8")
        else:
            rgb_vis = np.zeros_like(ir_vis)

        # SEM: [H, W] -> [H, W, 3]
        sem_path = sem_dir / name
        if sem_path.exists():
            sem = np.load(sem_path)
            if sem.ndim == 3 and sem.shape[0] in range(1, 6):
                sem = sem[0]  # handle unexpected extra dim
            sem_vis = sem_to_rgb(sem.astype("uint8"))
        else:
            sem_vis = np.zeros_like(ir_vis)

        # Concatenate: IR | RGB | SEM
        grid = np.concatenate([ir_vis, rgb_vis, sem_vis], axis=1)
        split = Path(root).name
        out_path = out_dir / f"{split}_dataset_preview_{i+1:03d}.png"
        Image.fromarray(grid).save(out_path)
        print(f"  Saved: {out_path}  ({name})")

    print(f"\nDone. {count} preview(s) saved to {out_dir}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Dataset utilities: check stats or visualize tiles."
    )
    parser.add_argument(
        "--check", type=str, default=None, metavar="DIR",
        help="Check dataset at DIR: print shapes, ranges, class distribution.",
    )
    parser.add_argument(
        "--visualize", type=str, default=None, metavar="DIR",
        help="Visualize tiles from DIR: save IR|RGB|SEM preview grids.",
    )
    parser.add_argument(
        "--count", type=int, default=5,
        help="Number of preview grids to generate (for --visualize).",
    )
    args = parser.parse_args()

    if args.check:
        path = Path(args.check)
        splits = ["train", "valid", "test"]
        detected_splits = [s for s in splits if (path / s / "ir").exists()]
        if detected_splits:
            print(f"Detected split subdirectories under {path}: {detected_splits}")
            for split in detected_splits:
                check_dataset(path / split)
        else:
            check_dataset(path)
    elif args.visualize:
        path = Path(args.visualize)
        splits = ["train", "valid", "test"]
        detected_splits = [s for s in splits if (path / s / "ir").exists()]
        if detected_splits:
            print(f"Detected split subdirectories under {path}: {detected_splits}")
            for split in detected_splits:
                print(f"\n--- Visualizing split: {split} ---")
                visualize_dataset(path / split, count=args.count)
        else:
            visualize_dataset(path, count=args.count)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
