"""Tile processed Landsat scenes into fixed-size training patches.

Usage:
    python -m src.data.tile_landsat --config configs/data_config.yaml
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Core tiling function (unchanged interface)
# ---------------------------------------------------------------------------

def save_tiles(
    scene_id: str,
    ir: np.ndarray,
    rgb: np.ndarray,
    sem: np.ndarray,
    valid_mask: np.ndarray,
    out_root: str | Path,
    split: str,
    tile_size: int = 256,
    stride: int = 256,
    min_valid: float = 0.80,
) -> int:
    """
    Extract and save tiles from a scene.

    Parameters
    ----------
    scene_id : str
        Scene identifier used in filenames.
    ir : np.ndarray
        IR array of shape [1, H, W], float32, [0, 1].
    rgb : np.ndarray
        RGB array of shape [3, H, W], float32, [0, 1].
    sem : np.ndarray
        Semantic mask of shape [H, W], uint8, classes 0..4.
    valid_mask : np.ndarray
        Boolean mask of shape [H, W].
    out_root : str or Path
        Root output directory (e.g. 'data/tiles').
    split : str
        One of 'train', 'valid', 'test'.
    tile_size : int
        Size of each square tile.
    stride : int
        Step between tiles.
    min_valid : float
        Minimum fraction of valid pixels to keep a tile.

    Returns
    -------
    int
        Number of tiles saved.
    """
    out_root = Path(out_root)
    for sub in ["ir", "rgb", "sem"]:
        (out_root / split / sub).mkdir(parents=True, exist_ok=True)

    h, w = ir.shape[-2:]
    if h < tile_size or w < tile_size:
        print(f"WARNING: Scene {scene_id} discarded because its dimensions ({h}x{w}) are smaller than tile_size ({tile_size})")
        return 0

    count = 0
    for y in range(0, h - tile_size + 1, stride):
        for x in range(0, w - tile_size + 1, stride):
            vm = valid_mask[y : y + tile_size, x : x + tile_size]
            if vm.mean() < min_valid:
                continue

            ir_t = ir[..., y : y + tile_size, x : x + tile_size]
            rgb_t = rgb[..., y : y + tile_size, x : x + tile_size]
            sem_t = sem[y : y + tile_size, x : x + tile_size]

            name = f"{scene_id}_{y}_{x}.npy"
            np.save(out_root / split / "ir" / name, ir_t.astype("float32"))
            np.save(out_root / split / "rgb" / name, rgb_t.astype("float32"))
            np.save(out_root / split / "sem" / name, sem_t.astype("uint8"))
            count += 1

    if count == 0:
        print(f"WARNING: Scene {scene_id} yielded 0 tiles (possibly due to low valid fraction, min_valid={min_valid:.1%})")

    return count


# ---------------------------------------------------------------------------
# Scene splitting
# ---------------------------------------------------------------------------

def split_scenes_by_ratio(
    scene_ids: list[str],
    train_ratio: float = 0.70,
    valid_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    weights: dict[str, float] = None,
) -> dict[str, list[str]]:
    """Split scene IDs into train/valid/test using Largest Remainder Method, optionally grouping by Path/Row.

    Returns dict with keys 'train', 'valid', 'test' mapping to lists of scene IDs.
    """
    import re

    weights = weights or {}

    # Group scenes by Path/Row
    groups = {}
    for sid in scene_ids:
        # Extract 6-digit Path/Row (e.g. 143051)
        match = re.search(r'_(\d{6})_', sid)
        key = match.group(1) if match else sid
        if key not in groups:
            groups[key] = []
        groups[key].append(sid)

    # Sort group keys to ensure deterministic behavior before shuffling
    group_keys = sorted(list(groups.keys()))
    rng = random.Random(seed)
    
    # If weights are provided, sort groups by total weight descending.
    # Otherwise, shuffle.
    if weights:
        group_weights = {gk: sum(weights.get(sid, 0.0) for sid in groups[gk]) for gk in group_keys}
        group_keys.sort(key=lambda gk: group_weights[gk], reverse=True)
    else:
        rng.shuffle(group_keys)

    n = len(scene_ids)
    if n == 0:
        return {"train": [], "valid": [], "test": []}

    # Determine target counts using Largest Remainder Method
    if n == 1:
        counts = {"train": 1, "valid": 0, "test": 0}
    elif n == 2:
        counts = {"train": 1, "valid": 1, "test": 0}
    else:
        # n >= 3: ensure each split has at least 1 scene
        counts = {"train": 1, "valid": 1, "test": 1}
        targets = {
            "train": n * train_ratio,
            "valid": n * valid_ratio,
            "test": n * test_ratio
        }
        while sum(counts.values()) < n:
            diffs = {k: targets[k] - counts[k] for k in ["train", "valid", "test"]}
            best_key = max(diffs, key=diffs.get)
            counts[best_key] += 1

    # Distribute groups to splits
    split_scenes = {"train": [], "valid": [], "test": []}
    use_grouping = True

    if use_grouping:
        # Sort splits by target count descending, but if weights are used, 
        # ensure 'train' is filled first to get the largest items
        sorted_splits = sorted(["train", "valid", "test"], key=lambda k: counts[k], reverse=True)
        for gk in group_keys:
            scenes_in_group = groups[gk]
            allocated = False
            for sname in sorted_splits:
                if len(split_scenes[sname]) < counts[sname]:
                    split_scenes[sname].extend(scenes_in_group)
                    allocated = True
                    break
            if not allocated:
                sname = max(sorted_splits, key=lambda k: counts[k] - len(split_scenes[k]))
                split_scenes[sname].extend(scenes_in_group)

        # Validate that no split is empty when it should have >= 1 scene
        for sname in ["train", "valid", "test"]:
            if counts[sname] > 0 and len(split_scenes[sname]) == 0:
                use_grouping = False
                break

    if not use_grouping:
        # Fallback to scene-level allocation (no grouping)
        split_scenes = {"train": [], "valid": [], "test": []}
        all_scenes = list(scene_ids)
        if weights:
            all_scenes.sort(key=lambda sid: weights.get(sid, 0.0), reverse=True)
        else:
            rng.shuffle(all_scenes)
            
        current_idx = 0
        sorted_splits = sorted(["train", "valid", "test"], key=lambda k: counts[k], reverse=True)
        for sname in sorted_splits:
            cnt = counts[sname]
            split_scenes[sname] = all_scenes[current_idx : current_idx + cnt]
            current_idx += cnt

    return split_scenes


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def load_config(path: str | Path) -> dict:
    """Load YAML config."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Tile processed Landsat scenes into train/valid/test sets."
    )
    parser.add_argument(
        "--config", type=str, default="configs/data_config.yaml",
        help="Path to data_config.yaml.",
    )
    parser.add_argument(
        "--processed-dir", type=str, default=None,
        help="Directory with processed scenes (default: data/processed).",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output tiles directory (default: data/tiles).",
    )
    parser.add_argument("--tile-size", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--min-valid-fraction", type=float, default=None, dest="min_valid_fraction")
    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config)
    preproc = cfg.get("preprocessing", {})
    split_cfg = cfg.get("split", {})

    processed_dir = Path(args.processed_dir or "data/processed")
    output_dir = Path(args.output_dir or "data/tiles")
    tile_size = args.tile_size or preproc.get("tile_size", 256)
    stride = args.stride or preproc.get("stride", 256)
    min_valid = args.min_valid_fraction if args.min_valid_fraction is not None else preproc.get("min_valid_fraction", 0.80)
    seed = cfg.get("seed", 42)

    train_ratio = split_cfg.get("train", 0.70)
    valid_ratio = split_cfg.get("valid", 0.15)
    test_ratio = split_cfg.get("test", 0.15)

    # Discover processed scenes
    scene_dirs = sorted([
        d for d in processed_dir.iterdir()
        if d.is_dir() and (d / "ir.npy").exists()
    ])

    if not scene_dirs:
        print(f"ERROR: No processed scenes found in {processed_dir}")
        print("Run `python -m src.data.preprocess_landsat --config configs/data_config.yaml` first.")
        return

    scene_ids = [d.name for d in scene_dirs]
    print("=" * 60)
    print("Landsat Tile Generation")
    print("=" * 60)
    print(f"  Processed dir : {processed_dir}")
    print(f"  Output dir    : {output_dir}")
    print(f"  Tile size     : {tile_size}")
    print(f"  Stride        : {stride}")
    print(f"  Min valid     : {min_valid:.0%}")
    print(f"  Scenes found  : {len(scene_ids)}")
    print()

    # Calculate weights based on expected valid area
    weights = {}
    for scene_id in scene_ids:
        scene_dir = processed_dir / scene_id
        valid_mask_path = scene_dir / "valid_mask.npy"
        if valid_mask_path.exists():
            vm = np.load(valid_mask_path)
            weights[scene_id] = vm.sum() # Total valid pixels
        else:
            weights[scene_id] = 0.0

    # Split scenes
    splits = split_scenes_by_ratio(
        scene_ids,
        train_ratio=train_ratio,
        valid_ratio=valid_ratio,
        test_ratio=test_ratio,
        seed=seed,
        weights=weights,
    )

    print("Scene splits:")
    for split_name, ids in splits.items():
        print(f"  {split_name:>5}: {len(ids)} scene(s)  {ids}")
    print()

    # Tile each scene
    tile_counts = {"train": 0, "valid": 0, "test": 0}
    scene_tile_counts = {}

    for split_name, ids in splits.items():
        for scene_id in ids:
            scene_dir = processed_dir / scene_id
            print(f"  Tiling {scene_id} -> {split_name}...")

            ir = np.load(scene_dir / "ir.npy")
            rgb = np.load(scene_dir / "rgb.npy")
            sem = np.load(scene_dir / "sem.npy")
            valid_mask = np.load(scene_dir / "valid_mask.npy")

            n_tiles = save_tiles(
                scene_id=scene_id,
                ir=ir,
                rgb=rgb,
                sem=sem,
                valid_mask=valid_mask,
                out_root=output_dir,
                split=split_name,
                tile_size=tile_size,
                stride=stride,
                min_valid=min_valid,
            )

            tile_counts[split_name] += n_tiles
            scene_tile_counts[scene_id] = {
                "split": split_name,
                "tiles": n_tiles,
            }
            print(f"    -> {n_tiles} tiles")

    # Summary
    print()
    print("=" * 60)
    print("Tile Summary")
    print("=" * 60)
    total = sum(tile_counts.values())
    for split_name, count in tile_counts.items():
        print(f"  {split_name:>5}: {count:>6} tiles")
    print(f"  {'total':>5}: {total:>6} tiles")

    if total == 0:
        print("\nWARNING: No tiles generated!")
        print("  This could mean:")
        print("  1. Scenes are too small for the tile size")
        print("  2. Too many invalid/cloudy pixels (try lowering --min-valid-fraction)")
        print("  3. The processed scene arrays are empty")

    # Save summary JSON
    summary = {
        "num_scenes": len(scene_ids),
        "splits": {k: v for k, v in splits.items()},
        "tile_counts": tile_counts,
        "total_tiles": total,
        "scene_tile_counts": scene_tile_counts,
        "tile_size": tile_size,
        "stride": stride,
        "min_valid_fraction": min_valid,
        "seed": seed,
    }
    summary_path = output_dir / "tile_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved tile summary to: {summary_path}")


if __name__ == "__main__":
    main()
