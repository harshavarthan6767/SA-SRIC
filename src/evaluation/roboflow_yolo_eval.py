"""Roboflow dataset download + YOLO downstream evaluation.

This module is OPTIONAL and standalone. It requires:
  - ROBOFLOW_API_KEY environment variable
  - roboflow and ultralytics packages
  - GPU (recommended for YOLO training)

Not used in --debug mode.
"""
from __future__ import annotations

import argparse
import os
import sys


def check_api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        print("ERROR: ROBOFLOW_API_KEY environment variable is not set.")
        print("\nTo set it:")
        print("  Colab:  from google.colab import userdata; "
              "os.environ['ROBOFLOW_API_KEY'] = userdata.get('ROBOFLOW_API_KEY')")
        print("  Kaggle: from kaggle_secrets import UserSecretsClient; "
              "os.environ['ROBOFLOW_API_KEY'] = UserSecretsClient().get_secret('ROBOFLOW_API_KEY')")
        sys.exit(1)
    return key


def download_dataset(
    workspace: str,
    project: str,
    version: int,
    model_format: str = "yolov8",
    download_dir: str = "roboflow_data",
) -> str:
    """Download a labeled dataset from Roboflow."""
    from roboflow import Roboflow

    api_key = check_api_key()
    rf = Roboflow(api_key=api_key)
    ws = rf.workspace(workspace)
    proj = ws.project(project)
    ver = proj.version(version)

    dataset = ver.download(
        model_format=model_format,
        location=download_dir,
        overwrite=True,
    )
    print(f"Dataset downloaded to: {dataset.location}")
    return dataset.location


def train_yolo(
    data_yaml: str,
    epochs: int = 50,
    imgsz: int = 640,
    batch_size: int = 16,
    device: str | int = 0,
) -> str:
    """Train YOLOv8 on the downloaded dataset."""
    from ultralytics import YOLO

    import torch
    if isinstance(device, str) and device == "cpu":
        print("WARNING: YOLO training on CPU will be slow. "
              "Use Google Colab or Kaggle GPU for training.")

    model = YOLO("yolov8n.pt")
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
    )
    return "runs/detect/train/weights/best.pt"


def evaluate_yolo(
    weights: str,
    data_yaml: str,
    imgsz: int = 640,
    device: str | int = 0,
) -> dict:
    """Run YOLO validation and return metrics."""
    from ultralytics import YOLO

    model = YOLO(weights)
    results = model.val(data=data_yaml, imgsz=imgsz, device=device)
    return results.results_dict


def main():
    parser = argparse.ArgumentParser(
        description="Roboflow + YOLO downstream evaluation (standalone, optional)."
    )
    parser.add_argument("--workspace", type=str, required=True)
    parser.add_argument("--project", type=str, required=True)
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--format", type=str, default="yolov8", dest="model_format")
    parser.add_argument("--download-dir", type=str, default="roboflow_data")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--download-only", action="store_true",
                        help="Only download dataset, skip training.")
    parser.add_argument("--train-yolo", action="store_true",
                        help="Train YOLO after downloading.")
    parser.add_argument("--eval-only", action="store_true",
                        help="Only evaluate with existing weights.")
    parser.add_argument("--weights", type=str, default=None,
                        help="Path to YOLO weights for --eval-only.")
    args = parser.parse_args()

    import torch
    device = args.device
    if device != "cpu" and not torch.cuda.is_available():
        print("WARNING: No GPU detected. Falling back to CPU.")
        print("YOLO training on CPU will be slow. Use Colab or Kaggle GPU.")
        device = "cpu"

    if args.eval_only:
        if not args.weights:
            print("ERROR: --eval-only requires --weights path.")
            sys.exit(1)
        data_yaml = f"{args.download_dir}/data.yaml"
        metrics = evaluate_yolo(args.weights, data_yaml, args.imgsz, device)
        print("\nYOLO Evaluation Results:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
        return

    # Download
    loc = download_dataset(
        workspace=args.workspace,
        project=args.project,
        version=args.version,
        model_format=args.model_format,
        download_dir=args.download_dir,
    )

    if args.download_only:
        print("Download complete. Skipping training.")
        return

    if args.train_yolo:
        data_yaml = f"{loc}/data.yaml"
        weights = train_yolo(
            data_yaml=data_yaml,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch_size=args.batch_size,
            device=device,
        )
        print(f"\nTraining complete. Best weights: {weights}")

        # Auto-evaluate after training
        metrics = evaluate_yolo(weights, data_yaml, args.imgsz, device)
        print("\nYOLO Evaluation Results:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
