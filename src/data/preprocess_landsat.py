"""Landsat preprocessing: STAC asset reading, scaling, QA masking, semantic masks.

Usage:
    python -m src.data.preprocess_landsat --config configs/data_config.yaml --limit 1 --debug-print
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Scale / normalize
# ---------------------------------------------------------------------------

def scale_surface_reflectance(dn: np.ndarray) -> np.ndarray:
    """Convert Landsat C2 L2 SR DN to reflectance [~0-1]."""
    return dn.astype("float32") * 0.0000275 - 0.2


def scale_surface_temperature(dn: np.ndarray) -> np.ndarray:
    """Convert Landsat C2 L2 ST DN to Kelvin."""
    return dn.astype("float32") * 0.00341802 + 149.0


def scale_band(arr: np.ndarray, is_thermal: bool = False) -> np.ndarray:
    if np.issubdtype(arr.dtype, np.integer):
        return scale_surface_temperature(arr) if is_thermal else scale_surface_reflectance(arr)
    return arr


def strip_item_hrefs(item):
    """Strip query parameters/SAS tokens from STAC item asset hrefs."""
    item_copy = item.clone()
    for key, asset in item_copy.assets.items():
        if "?" in asset.href:
            asset.href = asset.href.split("?")[0]
    return item_copy


def robust_normalize(x: np.ndarray, p_low: float = 2, p_high: float = 98, mask: np.ndarray | None = None) -> np.ndarray:
    """Percentile-based robust normalization to [0, 1]."""
    if mask is not None:
        valid = np.isfinite(x) & mask
    else:
        valid = np.isfinite(x)
    if valid.sum() == 0:
        return np.zeros_like(x, dtype="float32")
    lo, hi = np.percentile(x[valid], [p_low, p_high])
    x = (x - lo) / max(hi - lo, 1e-6)
    return np.clip(x, 0, 1).astype("float32")


# ---------------------------------------------------------------------------
# QA masking
# ---------------------------------------------------------------------------

def landsat_qa_valid_mask(qa: np.ndarray) -> np.ndarray:
    """
    Basic Landsat QA_PIXEL mask.
    Common bits:
      bit 0: fill
      bit 1: dilated cloud
      bit 2: cirrus
      bit 3: cloud
      bit 4: cloud shadow
      bit 5: snow
    Keep pixels where these bits are 0.
    """
    fill = (qa & (1 << 0)) == 0
    dilated_cloud = (qa & (1 << 1)) == 0
    cirrus = (qa & (1 << 2)) == 0
    cloud = (qa & (1 << 3)) == 0
    shadow = (qa & (1 << 4)) == 0
    snow = (qa & (1 << 5)) == 0
    return fill & dilated_cloud & cirrus & cloud & shadow & snow


# ---------------------------------------------------------------------------
# Semantic pseudo-mask from spectral indices
# ---------------------------------------------------------------------------

def safe_index(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Normalized difference index: (a - b) / (a + b)."""
    return (a - b) / (a + b + 1e-6)


def make_semantic_mask(
    red: np.ndarray,
    green: np.ndarray,
    blue: np.ndarray,
    nir: np.ndarray,
    swir: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Generate a semantic pseudo-mask from surface reflectance bands.

    Classes:
      0: unknown / background
      1: water
      2: vegetation
      3: built-up
      4: bare / soil
    """
    ndvi = safe_index(nir, red)
    ndwi = safe_index(green, nir)
    ndbi = safe_index(swir, nir)

    mask = np.zeros(red.shape, dtype="uint8")
    mask[ndwi > 0.25] = 1
    mask[(ndvi > 0.35) & (ndwi <= 0.25)] = 2
    mask[(ndbi > 0.10) & (ndvi < 0.35)] = 3
    mask[(mask == 0) & (ndvi < 0.20) & (ndwi < 0.10)] = 4
    if valid_mask is not None:
        mask[~valid_mask] = 0
    return mask


# ---------------------------------------------------------------------------
# STAC asset reading helpers
# ---------------------------------------------------------------------------

def _resolve_asset_key(item_assets: dict, candidates: list[str]) -> str | None:
    """Find the first matching asset key from a list of candidates."""
    for key in candidates:
        if key in item_assets:
            return key
    return None


def _read_asset_band(item, asset_key: str, bbox=None) -> np.ndarray:
    """Read a single-band raster from a STAC item asset using rasterio.

    Returns a 2D numpy array (H, W).
    """
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import from_bounds

    href = item.assets[asset_key].href
    with rasterio.open(href) as src:
        if bbox is not None:
            xs_trans, ys_trans = transform("EPSG:4326", src.crs, [bbox[0], bbox[2]], [bbox[1], bbox[3]])
            left, right = min(xs_trans), max(xs_trans)
            bottom, top = min(ys_trans), max(ys_trans)
            window = from_bounds(left, bottom, right, top, transform=src.transform)
            window = window.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            data = src.read(1, window=window)
        else:
            data = src.read(1)
    return data


def _read_asset_band_stackstac(item, asset_key: str, bbox=None) -> np.ndarray:
    """Read asset band using stackstac (fallback for COG access)."""
    import planetary_computer
    import stackstac

    item = strip_item_hrefs(item)
    signed = planetary_computer.sign(item)
    
    epsg_code = signed.properties.get("proj:code")
    epsg_num = int(epsg_code.split(":")[1]) if epsg_code and epsg_code.startswith("EPSG:") else None
    
    kwargs = {}
    if bbox is not None:
        kwargs["bounds_latlon"] = list(bbox)
    if epsg_num is not None:
        kwargs["epsg"] = epsg_num
        
    stack = stackstac.stack(
        [signed],
        assets=[asset_key],
        resolution=30,
        chunksize=4096,
        **kwargs
    )
    arr = stack.values[0, 0]  # [time=0, band=0, H, W] -> [H, W]
    return np.array(arr, dtype="float32")


def read_band(item, asset_key: str, use_stackstac: bool = True, bbox=None) -> np.ndarray:
    """Read a single band from STAC item, trying rasterio first, then stackstac."""
    if not use_stackstac:
        try:
            return _read_asset_band(item, asset_key, bbox=bbox)
        except Exception:
            pass

    # Primary method: stackstac (handles COG + signing well)
    try:
        return _read_asset_band_stackstac(item, asset_key, bbox=bbox)
    except Exception:
        pass

    # Fallback: direct rasterio
    try:
        return _read_asset_band(item, asset_key, bbox=bbox)
    except Exception as e:
        raise RuntimeError(
            f"Failed to read asset '{asset_key}' from scene '{item.id}': {e}"
        ) from e


# ---------------------------------------------------------------------------
# Process a single scene
# ---------------------------------------------------------------------------

# Default asset key candidates (tried in order)
IR_CANDIDATES = ["lwir11", "ST_B10", "TIRS_B10"]
RED_CANDIDATES = ["red", "SR_B4", "OLI_B4"]
GREEN_CANDIDATES = ["green", "SR_B3", "OLI_B3"]
BLUE_CANDIDATES = ["blue", "SR_B2", "OLI_B2"]
NIR_CANDIDATES = ["nir08", "SR_B5", "OLI_B5"]
SWIR_CANDIDATES = ["swir16", "SR_B6", "OLI_B6", "swir22"]
QA_CANDIDATES = ["qa_pixel", "QA_PIXEL"]


def process_scene(
    item,
    output_dir: str | Path,
    bbox=None,
    ir_candidates: list[str] | None = None,
    red_candidates: list[str] | None = None,
    green_candidates: list[str] | None = None,
    blue_candidates: list[str] | None = None,
    nir_candidates: list[str] | None = None,
    swir_candidates: list[str] | None = None,
    qa_candidates: list[str] | None = None,
    ir_percentiles: tuple[float, float] = (2, 98),
    debug_print: bool = False,
) -> dict:
    """Process a single Landsat STAC item into ir/rgb/sem/valid_mask arrays.

    Returns metadata dict.
    """
    output_dir = Path(output_dir)
    scene_id = item.id
    asset_keys = list(item.assets.keys())

    ir_cands = ir_candidates or IR_CANDIDATES
    red_cands = red_candidates or RED_CANDIDATES
    green_cands = green_candidates or GREEN_CANDIDATES
    blue_cands = blue_candidates or BLUE_CANDIDATES
    nir_cands = nir_candidates or NIR_CANDIDATES
    swir_cands = swir_candidates or SWIR_CANDIDATES
    qa_cands = qa_candidates or QA_CANDIDATES

    # Resolve asset keys
    ir_key = _resolve_asset_key(item.assets, ir_cands)
    red_key = _resolve_asset_key(item.assets, red_cands)
    green_key = _resolve_asset_key(item.assets, green_cands)
    blue_key = _resolve_asset_key(item.assets, blue_cands)
    nir_key = _resolve_asset_key(item.assets, nir_cands)
    swir_key = _resolve_asset_key(item.assets, swir_cands)
    qa_key = _resolve_asset_key(item.assets, qa_cands)

    # Check required assets
    missing = []
    for name, key in [
        ("IR/thermal", ir_key), ("red", red_key), ("green", green_key),
        ("blue", blue_key), ("nir", nir_key), ("swir", swir_key), ("qa", qa_key),
    ]:
        if key is None:
            missing.append(name)

    if missing:
        avail = ", ".join(sorted(asset_keys))
        raise ValueError(
            f"Scene {scene_id}: Missing required assets: {missing}\n"
            f"  Available keys: {avail}\n"
            f"  IR candidates tried: {ir_cands}\n"
            f"  Red candidates tried: {red_cands}\n"
            f"  QA candidates tried: {qa_cands}"
        )

    if debug_print:
        print(f"\n  Scene: {scene_id}")
        print(f"  Assets resolved:")
        print(f"    IR    : {ir_key}")
        print(f"    Red   : {red_key}")
        print(f"    Green : {green_key}")
        print(f"    Blue  : {blue_key}")
        print(f"    NIR   : {nir_key}")
        print(f"    SWIR  : {swir_key}")
        print(f"    QA    : {qa_key}")

    # Read bands
    print(f"  Reading bands for {scene_id}...")
    ir_raw = read_band(item, ir_key, bbox=bbox)
    red_raw = read_band(item, red_key, bbox=bbox)
    green_raw = read_band(item, green_key, bbox=bbox)
    blue_raw = read_band(item, blue_key, bbox=bbox)
    nir_raw = read_band(item, nir_key, bbox=bbox)
    swir_raw = read_band(item, swir_key, bbox=bbox)
    qa_raw = read_band(item, qa_key, bbox=bbox)

    # Ensure all arrays are same shape (take minimum common shape)
    shapes = [ir_raw.shape, red_raw.shape, green_raw.shape, blue_raw.shape,
              nir_raw.shape, swir_raw.shape, qa_raw.shape]
    min_h = min(s[0] for s in shapes)
    min_w = min(s[1] for s in shapes)

    ir_raw = ir_raw[:min_h, :min_w]
    red_raw = red_raw[:min_h, :min_w]
    green_raw = green_raw[:min_h, :min_w]
    blue_raw = blue_raw[:min_h, :min_w]
    nir_raw = nir_raw[:min_h, :min_w]
    swir_raw = swir_raw[:min_h, :min_w]
    qa_raw = qa_raw[:min_h, :min_w]

    # Apply scaling
    print(f"  Applying scale factors...")

    # Clean qa_raw of NaN values before casting to uint16
    qa_nan_mask = np.isnan(qa_raw)
    qa_clean = qa_raw.copy()
    qa_clean[qa_nan_mask] = 1.0  # fill bit is 1

    # QA mask
    valid_mask = landsat_qa_valid_mask(qa_clean.astype("uint16"))
    valid_mask[qa_nan_mask] = False

    # Mask for robust normalization: valid_mask excluding pixels where raw DN == 0
    ir_valid_mask = valid_mask & (ir_raw != 0)

    # IR: thermal -> Kelvin -> robust normalize to [0,1]
    ir_is_thermal = ir_key in ["lwir11", "ST_B10", "TIRS_B10"]
    ir_scaled = scale_band(ir_raw, is_thermal=ir_is_thermal)
    ir_norm = robust_normalize(ir_scaled, p_low=ir_percentiles[0], p_high=ir_percentiles[1], mask=ir_valid_mask)

    # Replace NaNs in normalized IR with 0.0
    ir_norm[np.isnan(ir_norm)] = 0.0

    # RGB: SR DN -> reflectance -> clip [0,1]
    red_refl = np.clip(scale_band(red_raw), 0, 1)
    green_refl = np.clip(scale_band(green_raw), 0, 1)
    blue_refl = np.clip(scale_band(blue_raw), 0, 1)

    # Replace NaNs in RGB reflectance with 0.0
    red_refl[np.isnan(red_refl)] = 0.0
    green_refl[np.isnan(green_refl)] = 0.0
    blue_refl[np.isnan(blue_refl)] = 0.0

    # NIR/SWIR for semantic mask
    nir_refl = np.clip(scale_band(nir_raw), 0, 1)
    swir_refl = np.clip(scale_band(swir_raw), 0, 1)

    # Replace NaNs in NIR/SWIR reflectance with 0.0
    nir_refl[np.isnan(nir_refl)] = 0.0
    swir_refl[np.isnan(swir_refl)] = 0.0

    # Semantic pseudo-mask
    sem = make_semantic_mask(red_refl, green_refl, blue_refl, nir_refl, swir_refl, valid_mask=valid_mask)

    # Stack arrays
    ir_arr = ir_norm[np.newaxis, :, :]  # [1, H, W]
    rgb_arr = np.stack([red_refl, green_refl, blue_refl], axis=0)  # [3, H, W]

    # Save
    scene_dir = output_dir / scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)
    np.save(scene_dir / "ir.npy", ir_arr.astype("float32"))
    np.save(scene_dir / "rgb.npy", rgb_arr.astype("float32"))
    np.save(scene_dir / "sem.npy", sem.astype("uint8"))
    np.save(scene_dir / "valid_mask.npy", valid_mask)

    # Metadata
    valid_frac = float(valid_mask.mean())
    sem_unique, sem_counts = np.unique(sem, return_counts=True)
    sem_dist = {int(k): int(v) for k, v in zip(sem_unique, sem_counts)}

    metadata = {
        "scene_id": scene_id,
        "shape": [int(min_h), int(min_w)],
        "assets_used": {
            "ir": ir_key, "red": red_key, "green": green_key,
            "blue": blue_key, "nir": nir_key, "swir": swir_key, "qa": qa_key,
        },
        "ir_range": [float(ir_arr.min()), float(ir_arr.max())],
        "rgb_range": [float(rgb_arr.min()), float(rgb_arr.max())],
        "valid_fraction": valid_frac,
        "semantic_class_counts": sem_dist,
    }
    (scene_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    if debug_print:
        print(f"\n  IR  shape={ir_arr.shape}  dtype={ir_arr.dtype}  "
              f"min={ir_arr.min():.4f}  max={ir_arr.max():.4f}")
        print(f"  RGB shape={rgb_arr.shape}  dtype={rgb_arr.dtype}  "
              f"min={rgb_arr.min():.4f}  max={rgb_arr.max():.4f}")
        print(f"  SEM shape={sem.shape}  dtype={sem.dtype}  "
              f"unique={sem_unique.tolist()}")
        print(f"  Valid mask shape={valid_mask.shape}  "
              f"valid_fraction={valid_frac:.4f}")
        print(f"  Output: {scene_dir}")

    print(f"  Saved scene {scene_id} ({min_h}x{min_w}, "
          f"valid={valid_frac:.1%})")

    return metadata


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def load_config(path: str | Path) -> dict:
    """Load YAML config."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess Landsat scenes: read STAC assets, scale, mask, save."
    )
    parser.add_argument(
        "--config", type=str, default="configs/data_config.yaml",
        help="Path to data_config.yaml.",
    )
    parser.add_argument(
        "--items-json", type=str, default=None,
        help="Path to landsat_items.json (default: data/raw/landsat_items.json).",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for processed scenes (default: data/processed).",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only the first N scenes.",
    )
    parser.add_argument(
        "--scene-index", type=int, default=None,
        help="Process only the scene at this index (0-based).",
    )
    parser.add_argument(
        "--debug-print", action="store_true",
        help="Print verbose debug info for each scene.",
    )
    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config)
    landsat_cfg = cfg.get("landsat", {})
    preproc_cfg = cfg.get("preprocessing", {})

    items_json = args.items_json or "data/raw/landsat_items.json"
    output_dir = args.output_dir or "data/processed"

    # Load STAC items
    items_path = Path(items_json)
    if not items_path.exists():
        print(f"ERROR: Items file not found: {items_path}")
        print("Run `python -m src.data.fetch_landsat --config configs/data_config.yaml` first.")
        return

    import pystac

    with open(items_path) as f:
        raw_items = json.load(f)

    # Reconstruct STAC items
    items = []
    for d in raw_items:
        try:
            item = pystac.Item.from_dict(d)
            items.append(item)
        except Exception as e:
            print(f"  WARNING: Could not parse item: {e}")

    print(f"Loaded {len(items)} scene(s) from {items_path}")

    if len(items) == 0:
        print("No scenes to process.")
        return

    # Select scenes
    if args.scene_index is not None:
        if args.scene_index >= len(items):
            print(f"ERROR: --scene-index {args.scene_index} out of range "
                  f"(only {len(items)} scenes)")
            return
        items = [items[args.scene_index]]
    elif args.limit is not None:
        items = items[:args.limit]

    print(f"Processing {len(items)} scene(s)...")

    # Build candidate lists from config
    ir_cands = landsat_cfg.get("input_asset_candidates", IR_CANDIDATES)
    rgb_assets = landsat_cfg.get("rgb_assets", ["red", "green", "blue"])
    sem_assets = landsat_cfg.get("extra_assets_for_semantics", ["nir08", "swir16"])
    qa_cands = landsat_cfg.get("qa_asset_candidates", QA_CANDIDATES)

    # For RGB assets, build candidate lists per channel
    red_cands = [rgb_assets[0]] + RED_CANDIDATES if rgb_assets else RED_CANDIDATES
    green_cands = [rgb_assets[1]] + GREEN_CANDIDATES if len(rgb_assets) > 1 else GREEN_CANDIDATES
    blue_cands = [rgb_assets[2]] + BLUE_CANDIDATES if len(rgb_assets) > 2 else BLUE_CANDIDATES
    nir_cands = [sem_assets[0]] + NIR_CANDIDATES if sem_assets else NIR_CANDIDATES
    swir_cands = [sem_assets[1]] + SWIR_CANDIDATES if len(sem_assets) > 1 else SWIR_CANDIDATES

    # De-duplicate candidates while preserving order
    def dedup(lst):
        seen = set()
        return [x for x in lst if not (x in seen or seen.add(x))]

    ir_cands = dedup(ir_cands)
    red_cands = dedup(red_cands)
    green_cands = dedup(green_cands)
    blue_cands = dedup(blue_cands)
    nir_cands = dedup(nir_cands)
    swir_cands = dedup(swir_cands)
    qa_cands = dedup(qa_cands)

    ir_percentiles = tuple(preproc_cfg.get("normalize_ir_percentiles", [2, 98]))

    # Sign items with Planetary Computer
    import planetary_computer

    print("=" * 60)
    print("Landsat Scene Preprocessing")
    print("=" * 60)

    # Retrieve bbox from config
    aoi_cfg = cfg.get("aoi", {})
    bbox = aoi_cfg.get("bbox", None)

    all_metadata = []
    for i, item in enumerate(items):
        print(f"\n[{i+1}/{len(items)}] Processing scene...")
        try:
            # Strip query parameters/SAS tokens from item asset hrefs first
            item = strip_item_hrefs(item)
            # Sign the item for asset access
            signed_item = planetary_computer.sign(item)

            meta = process_scene(
                item=signed_item,
                output_dir=output_dir,
                bbox=bbox,
                ir_candidates=ir_cands,
                red_candidates=red_cands,
                green_candidates=green_cands,
                blue_candidates=blue_cands,
                nir_candidates=nir_cands,
                swir_candidates=swir_cands,
                qa_candidates=qa_cands,
                ir_percentiles=ir_percentiles,
                debug_print=args.debug_print,
            )
            all_metadata.append(meta)
        except Exception as e:
            print(f"  ERROR processing scene: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n{'=' * 60}")
    print(f"Preprocessing complete: {len(all_metadata)}/{len(items)} scenes processed")
    print(f"Output directory: {output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
