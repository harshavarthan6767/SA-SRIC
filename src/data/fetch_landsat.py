"""Search and download Landsat C2 L2 scenes from Planetary Computer STAC."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import yaml


def search_landsat_items(
    bbox: Sequence[float],
    datetime: str,
    max_cloud_cover: float = 20,
    collection: str = "landsat-c2-l2",
    limit: int = 50,
):
    """Search Landsat C2 L2 items from Microsoft Planetary Computer STAC."""
    import planetary_computer
    import pystac_client

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    search = catalog.search(
        collections=[collection],
        bbox=list(bbox),
        datetime=datetime,
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
        limit=limit,
    )
    return list(search.item_collection())


def save_item_metadata(items, out_path: str | Path) -> None:
    """Save STAC item metadata as JSON."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [item.to_dict() for item in items]
    out_path.write_text(json.dumps(payload, indent=2))


def load_config(path: str | Path) -> dict:
    """Load YAML config."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Search Landsat C2 L2 scenes via Planetary Computer STAC."
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to data_config.yaml (provides defaults for bbox, datetime, etc.)",
    )
    parser.add_argument(
        "--bbox", type=float, nargs=4, default=None,
        help="Bounding box: west south east north",
    )
    parser.add_argument("--datetime", type=str, default=None)
    parser.add_argument("--max-cloud-cover", type=float, default=None, dest="max_cloud_cover")
    parser.add_argument("--collection", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for metadata JSON.",
    )
    args = parser.parse_args()

    # -------------------------------------------------------------------
    # Resolve parameters: CLI > config > hardcoded defaults
    # -------------------------------------------------------------------
    cfg = {}
    if args.config:
        cfg = load_config(args.config)

    aoi = cfg.get("aoi", {})
    landsat = cfg.get("landsat", {})

    bbox = args.bbox or aoi.get("bbox", [79.55, 12.70, 80.35, 13.25])
    dt = args.datetime or aoi.get("datetime", "2022-01-01/2025-12-31")
    max_cc = args.max_cloud_cover if args.max_cloud_cover is not None else aoi.get("max_cloud_cover", 20)
    collection = args.collection or landsat.get("collection", "landsat-c2-l2")
    limit = args.limit if args.limit is not None else 50
    output = args.output or "data/raw/landsat_items.json"

    # -------------------------------------------------------------------
    # Search
    # -------------------------------------------------------------------
    print("=" * 60)
    print("Landsat STAC Search")
    print("=" * 60)
    print(f"  Collection : {collection}")
    print(f"  Bbox       : {bbox}")
    print(f"  Datetime   : {dt}")
    print(f"  Max cloud  : {max_cc}%")
    print(f"  Limit      : {limit}")
    print()

    # Define retry parameters
    region_name = aoi.get("region_name", "chennai")
    
    attempts = [
        # a. Increase max_cloud_cover
        {"max_cloud_cover": 40},
        {"max_cloud_cover": 60},
        {"max_cloud_cover": 80},
        # b. Expand the date range
        {"datetime": "2020-01-01/2025-12-31", "max_cloud_cover": 20},
        {"datetime": "2020-01-01/2025-12-31", "max_cloud_cover": 40},
        {"datetime": "2020-01-01/2025-12-31", "max_cloud_cover": 60},
        {"datetime": "2020-01-01/2025-12-31", "max_cloud_cover": 80},
        {"datetime": "2015-01-01/2026-12-31", "max_cloud_cover": 20},
        {"datetime": "2015-01-01/2026-12-31", "max_cloud_cover": 40},
        {"datetime": "2015-01-01/2026-12-31", "max_cloud_cover": 60},
        {"datetime": "2015-01-01/2026-12-31", "max_cloud_cover": 80},
        # c. Slightly expand Chennai bbox
        {"bbox": [79.45, 12.60, 80.45, 13.35], "max_cloud_cover": 20},
        {"bbox": [79.45, 12.60, 80.45, 13.35], "max_cloud_cover": 40},
        {"bbox": [79.45, 12.60, 80.45, 13.35], "max_cloud_cover": 60},
        {"bbox": [79.45, 12.60, 80.45, 13.35], "max_cloud_cover": 80},
        # d. Try Bangalore test AOI
        {"bbox": [77.30, 12.70, 77.90, 13.30], "region_name": "bangalore_test", "max_cloud_cover": 20},
        {"bbox": [77.30, 12.70, 77.90, 13.30], "region_name": "bangalore_test", "max_cloud_cover": 40},
        {"bbox": [77.30, 12.70, 77.90, 13.30], "region_name": "bangalore_test", "max_cloud_cover": 60},
        {"bbox": [77.30, 12.70, 77.90, 13.30], "region_name": "bangalore_test", "max_cloud_cover": 80},
    ]

    working_bbox = bbox
    working_dt = dt
    working_max_cc = max_cc
    working_region = region_name

    items = search_landsat_items(
        bbox=working_bbox,
        datetime=working_dt,
        max_cloud_cover=working_max_cc,
        collection=collection,
        limit=limit,
    )

    failed_attempts = []
    if len(items) == 0:
        failed_attempts.append({
            "bbox": working_bbox,
            "datetime": working_dt,
            "max_cloud_cover": working_max_cc,
            "region_name": working_region
        })
        print("Initial search returned 0 scenes. Starting sequential retries...")
        for att in attempts:
            current_bbox = att.get("bbox", bbox)
            current_dt = att.get("datetime", dt)
            current_max_cc = att.get("max_cloud_cover", max_cc)
            current_region = att.get("region_name", region_name)
            
            print(f"Retrying search: bbox={current_bbox}, datetime={current_dt}, max_cloud_cover={current_max_cc}, region_name={current_region}")
            try:
                curr_items = search_landsat_items(
                    bbox=current_bbox,
                    datetime=current_dt,
                    max_cloud_cover=current_max_cc,
                    collection=collection,
                    limit=limit,
                )
            except Exception as e:
                print(f"Search failed with error: {e}")
                curr_items = []
                
            if len(curr_items) > 0:
                items = curr_items
                working_bbox = current_bbox
                working_dt = current_dt
                working_max_cc = current_max_cc
                working_region = current_region
                print(f"Success! Found {len(items)} scenes with parameters: bbox={working_bbox}, datetime={working_dt}, max_cloud_cover={working_max_cc}, region_name={working_region}")
                break
            else:
                failed_attempts.append({
                    "bbox": current_bbox,
                    "datetime": current_dt,
                    "max_cloud_cover": current_max_cc,
                    "region_name": current_region
                })

    # Limit to 2-3 scenes
    if len(items) > 3:
        items = items[:3]

    print(f"Found {len(items)} scene(s)\n")

    # -------------------------------------------------------------------
    # Zero-scene help / Error handling
    # -------------------------------------------------------------------
    if len(items) == 0:
        print("No scenes found after all attempts.")
        print("Failed attempts:")
        for idx, att in enumerate(failed_attempts):
            print(f"  {idx+1}: {att}")
        
        output_path = Path(output)
        if output_path.exists():
            output_path.unlink()
            print(f"Deleted stale metadata file: {output_path}")
        return

    # Update config file if search was successful
    config_path = args.config or "configs/data_config.yaml"
    try:
        config_file = Path(config_path)
        if config_file.exists():
            with open(config_file, "r") as f:
                cfg_data = yaml.safe_load(f) or {}
            if "aoi" not in cfg_data:
                cfg_data["aoi"] = {}
            cfg_data["aoi"]["bbox"] = list(working_bbox)
            cfg_data["aoi"]["datetime"] = working_dt
            cfg_data["aoi"]["max_cloud_cover"] = float(working_max_cc)
            cfg_data["aoi"]["region_name"] = working_region
            with open(config_file, "w") as f:
                yaml.safe_dump(cfg_data, f, default_flow_style=False, sort_keys=False)
            print(f"Updated config file {config_path} with working parameters.")
    except Exception as e:
        print(f"Warning: Could not update config file: {e}")

    # -------------------------------------------------------------------
    # Print scene details
    # -------------------------------------------------------------------
    print(f"{'#':>3}  {'Scene ID':<45}  {'Cloud%':>6}  {'Date':>12}")
    print("-" * 75)
    for i, item in enumerate(items):
        scene_id = item.id
        cloud = item.properties.get("eo:cloud_cover", "?")
        date = item.properties.get("datetime", "?")[:10]
        print(f"{i+1:>3}  {scene_id:<45}  {cloud:>6.1f}  {date:>12}")

    # Print available asset keys for the first scene
    print(f"\nAvailable asset keys (scene #1):")
    asset_keys = sorted(items[0].assets.keys())
    for k in asset_keys:
        print(f"  - {k}")

    # -------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------
    save_item_metadata(items, output)
    print(f"\nSaved metadata to: {output}")


if __name__ == "__main__":
    main()
