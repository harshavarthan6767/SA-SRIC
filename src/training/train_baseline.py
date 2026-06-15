"""Train the U-Net baseline IR -> RGB model."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import IRRGBDataset
from src.models.unet import UNetIR2RGB
from src.training.losses import EdgeLoss
from src.training.utils import (
    AverageMeter,
    apply_cli_overrides,
    append_csv_log,
    ensure_dirs,
    generate_debug_tiles,
    get_device,
    init_csv_logger,
    load_yaml_config,
    set_seed,
)


LOG_FIELDS = [
    "epoch",
    "train_loss",
    "train_l1",
    "train_edge",
    "valid_loss",
    "valid_l1",
    "valid_edge",
    "lr",
    "epoch_time_sec",
    "checkpoint_saved",
]


def train_one_epoch(model, loader, optimizer, scaler, edge_loss_fn, edge_weight, device):
    model.train()
    loss_meter = AverageMeter()
    l1_meter = AverageMeter()
    edge_meter = AverageMeter()

    for batch in tqdm(loader, desc="  train", leave=False):
        ir = batch["ir"].to(device)
        rgb = batch["rgb"].to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pred = model(ir)
            l1 = F.l1_loss(pred, rgb)
            edge = edge_loss_fn(pred, rgb)
            loss = l1 + edge_weight * edge

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = ir.size(0)
        loss_meter.update(loss.item(), bs)
        l1_meter.update(l1.item(), bs)
        edge_meter.update(edge.item(), bs)

    return loss_meter.avg, l1_meter.avg, edge_meter.avg


@torch.no_grad()
def validate(model, loader, edge_loss_fn, edge_weight, device):
    model.eval()
    loss_meter = AverageMeter()
    l1_meter = AverageMeter()
    edge_meter = AverageMeter()

    for batch in loader:
        ir = batch["ir"].to(device)
        rgb = batch["rgb"].to(device)

        pred = model(ir)
        l1 = F.l1_loss(pred, rgb)
        edge = edge_loss_fn(pred, rgb)
        loss = l1 + edge_weight * edge

        bs = ir.size(0)
        loss_meter.update(loss.item(), bs)
        l1_meter.update(l1.item(), bs)
        edge_meter.update(edge.item(), bs)

    return loss_meter.avg, l1_meter.avg, edge_meter.avg


def train_baseline(args):
    # Load config
    config = load_yaml_config(args.config) if args.config else {}
    config = apply_cli_overrides(config, args)

    seed = config.get("seed", 42)
    set_seed(seed)

    device = get_device(config.get("device"))
    print(f"Device: {device}")

    # Paths and hyperparameters
    train_cfg = config.get("train", {})
    model_cfg = config.get("model", {})
    loss_cfg = config.get("loss", {})

    epochs = train_cfg.get("epochs", 60)
    batch_size = train_cfg.get("batch_size", 8)
    lr = train_cfg.get("lr", 1e-4)
    weight_decay = train_cfg.get("weight_decay", 1e-5)
    num_workers = train_cfg.get("num_workers", 2)
    edge_weight = loss_cfg.get("edge", 0.1)

    # Debug mode overrides
    is_debug = args.debug
    if is_debug:
        print("\n" + "=" * 60)
        print("[DEBUG MODE] Using synthetic dummy data")
        print("WARNING: Debug data is random noise — not for real evaluation")
        print("=" * 60 + "\n")
        debug_root = generate_debug_tiles()
        train_dir = str(debug_root)
        valid_dir = str(debug_root)
        epochs = 2
        batch_size = 2
        num_workers = 0
        ckpt_dir = "checkpoints"
        log_path = "metrics/debug_baseline_training_log.csv"
        ckpt_name = "debug_unet_baseline_best.pth"
    else:
        paths_cfg = config.get("paths", {})
        train_dir = paths_cfg.get("train_dir", "data/tiles/train")
        valid_dir = paths_cfg.get("valid_dir", "data/tiles/valid")
        ckpt_dir = paths_cfg.get("checkpoints", "checkpoints")
        log_path = "metrics/baseline_training_log.csv"
        ckpt_name = "unet_baseline_best.pth"

    ensure_dirs(ckpt_dir, "metrics", "outputs/predictions", "outputs/comparison_grids")

    # Data
    train_ds = IRRGBDataset(train_dir, use_semantic=False)
    valid_ds = IRRGBDataset(valid_dir, use_semantic=False)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    print(f"Train tiles: {len(train_ds)}, Valid tiles: {len(valid_ds)}")

    # Model
    in_ch = model_cfg.get("in_channels", 1)
    out_ch = model_cfg.get("out_channels", 3)
    base_ch = model_cfg.get("base_channels", 64)
    model = UNetIR2RGB(
        in_channels=in_ch, out_channels=out_ch, base=base_ch
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    edge_loss_fn = EdgeLoss().to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # CSV logger
    init_csv_logger(log_path, LOG_FIELDS)

    # Training loop
    best_val = float("inf")
    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_l1, train_edge = train_one_epoch(
            model, train_loader, optimizer, scaler, edge_loss_fn, edge_weight, device
        )
        val_loss, val_l1, val_edge = validate(
            model, valid_loader, edge_loss_fn, edge_weight, device
        )

        elapsed = time.time() - t0
        saved = False

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), str(Path(ckpt_dir) / ckpt_name))
            saved = True

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train={train_loss:.4f} val={val_loss:.4f} | "
            f"time={elapsed:.1f}s"
            + (" [saved]" if saved else "")
        )

        append_csv_log(
            log_path,
            {
                "epoch": epoch,
                "train_loss": f"{train_loss:.6f}",
                "train_l1": f"{train_l1:.6f}",
                "train_edge": f"{train_edge:.6f}",
                "valid_loss": f"{val_loss:.6f}",
                "valid_l1": f"{val_l1:.6f}",
                "valid_edge": f"{val_edge:.6f}",
                "lr": f"{current_lr:.8f}",
                "epoch_time_sec": f"{elapsed:.1f}",
                "checkpoint_saved": saved,
            },
            LOG_FIELDS,
        )

    print(f"\nTraining complete. Best val loss: {best_val:.6f}")
    print(f"Checkpoint: {Path(ckpt_dir) / ckpt_name}")
    print(f"Log: {log_path}")


def main():
    parser = argparse.ArgumentParser(description="Train U-Net baseline IR -> RGB.")
    parser.add_argument("--config", type=str, default="configs/train_baseline.yaml")
    parser.add_argument("--debug", action="store_true",
                        help="Run 2-epoch smoke test with synthetic data.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None, dest="batch_size")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=None, dest="num_workers")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    train_baseline(args)


if __name__ == "__main__":
    main()
