"""Training utilities: config loading, seeding, logging, debug data."""
from __future__ import annotations

import csv
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


# ---------------------------------------------------------------------------
# Config management
# ---------------------------------------------------------------------------

def load_yaml_config(path: str | Path) -> dict:
    """Load a YAML config file and return as dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def apply_cli_overrides(config: dict, args) -> dict:
    """Override config values with CLI arguments where provided."""
    if hasattr(args, "epochs") and args.epochs is not None:
        config.setdefault("train", {})["epochs"] = args.epochs
    if hasattr(args, "batch_size") and args.batch_size is not None:
        config.setdefault("train", {})["batch_size"] = args.batch_size
    if hasattr(args, "lr") and args.lr is not None:
        config.setdefault("train", {})["lr"] = args.lr
    if hasattr(args, "device") and args.device is not None:
        config["device"] = args.device
    if hasattr(args, "num_workers") and args.num_workers is not None:
        config.setdefault("train", {})["num_workers"] = args.num_workers
    if hasattr(args, "seed") and args.seed is not None:
        config["seed"] = args.seed
    return config


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device_arg: str | None = None) -> torch.device:
    """Resolve device string to torch.device."""
    if device_arg is not None:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Directory helpers
# ---------------------------------------------------------------------------

def ensure_dirs(*dirs: str | Path) -> None:
    """Create directories if they don't exist."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# CSV logging
# ---------------------------------------------------------------------------

def init_csv_logger(path: str | Path, fieldnames: list[str]) -> None:
    """Create a CSV log file with headers (overwrites if exists)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()


def append_csv_log(path: str | Path, row: dict, fieldnames: list[str]) -> None:
    """Append a single row to an existing CSV log."""
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Average meter
# ---------------------------------------------------------------------------

class AverageMeter:
    """Track running average of a metric."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# ---------------------------------------------------------------------------
# Debug / synthetic data generation
# ---------------------------------------------------------------------------

def generate_debug_tiles(
    out_root: str | Path = "data/tiles/debug",
    num_tiles: int = 16,
    tile_size: int = 256,
    num_classes: int = 5,
) -> Path:
    """Generate synthetic random tiles for debug/smoke testing.

    WARNING: This is dummy data for pipeline testing only.
    Do NOT use for real evaluation or project claims.
    """
    out_root = Path(out_root)
    for sub in ["ir", "rgb", "sem"]:
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    for i in range(num_tiles):
        name = f"debug_{i:04d}_0_0.npy"
        ir = np.random.rand(1, tile_size, tile_size).astype("float32")
        rgb = np.random.rand(3, tile_size, tile_size).astype("float32")
        sem = np.random.randint(0, num_classes, (tile_size, tile_size)).astype("uint8")

        np.save(out_root / "ir" / name, ir)
        np.save(out_root / "rgb" / name, rgb)
        np.save(out_root / "sem" / name, sem)

    print(f"[DEBUG] Generated {num_tiles} synthetic tiles at {out_root}")
    return out_root
