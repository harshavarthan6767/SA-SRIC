"""Train the SA-SRIC GAN model (generator + discriminator)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import IRRGBDataset
from src.models.sasric_model import SASRICModel
from src.models.discriminator import PatchDiscriminator
from src.training.losses import EdgeLoss, GANLoss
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
    "g_loss",
    "d_loss",
    "g_l1",
    "g_edge",
    "g_gan",
    "g_semantic",
    "g_ir",
    "valid_l1",
    "valid_edge",
    "lr_g",
    "lr_d",
    "epoch_time_sec",
    "checkpoint_saved",
]


def train_gan(args):
    # Load config
    config = load_yaml_config(args.config) if args.config else {}
    config = apply_cli_overrides(config, args)

    seed = config.get("seed", 42)
    set_seed(seed)

    device = get_device(config.get("device"))
    print(f"Device: {device}")

    # Config sections
    train_cfg = config.get("train", {})
    model_cfg = config.get("model", {})
    loss_cfg = config.get("loss", {})

    epochs = train_cfg.get("epochs", 100)
    batch_size = train_cfg.get("batch_size", 4)
    lr_g = train_cfg.get("lr_g", 1e-4)
    lr_d = train_cfg.get("lr_d", 1e-4)
    beta1 = train_cfg.get("beta1", 0.5)
    beta2 = train_cfg.get("beta2", 0.999)
    num_workers = train_cfg.get("num_workers", 2)

    # Loss weights
    w_l1 = loss_cfg.get("rgb_l1", 100.0)
    w_edge = loss_cfg.get("edge", 5.0)
    w_gan = loss_cfg.get("gan", 1.0)
    w_sem = loss_cfg.get("semantic", 2.0)
    w_ir = loss_cfg.get("ir_enhance", 5.0)

    # Debug mode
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
        log_path = "metrics/debug_gan_training_log.csv"
        ckpt_name_g = "debug_sa_sric_generator_best.pth"
        ckpt_name_d = "debug_sa_sric_discriminator_best.pth"
    else:
        paths_cfg = config.get("paths", {})
        train_dir = paths_cfg.get("train_dir", "data/tiles/train")
        valid_dir = paths_cfg.get("valid_dir", "data/tiles/valid")
        ckpt_dir = paths_cfg.get("checkpoints", "checkpoints")
        log_path = "metrics/gan_training_log.csv"
        ckpt_name_g = "sa_sric_generator_best.pth"
        ckpt_name_d = "sa_sric_discriminator_best.pth"

    ensure_dirs(ckpt_dir, "metrics")

    # Data
    train_ds = IRRGBDataset(train_dir, use_semantic=True)
    valid_ds = IRRGBDataset(valid_dir, use_semantic=True)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    print(f"Train tiles: {len(train_ds)}, Valid tiles: {len(valid_ds)}")

    # Models
    in_ch = model_cfg.get("in_channels", 1)
    base = model_cfg.get("base_channels", 64)
    sem_classes = model_cfg.get("semantic_classes", 5)

    G = SASRICModel(in_channels=in_ch, base=base, semantic_classes=sem_classes).to(device)

    pretrained_gen = train_cfg.get("pretrained_generator", args.pretrained_generator)
    if pretrained_gen:
        pretrained_path = Path(pretrained_gen)
        if pretrained_path.exists():
            print(f"Loading pretrained RGB generator: {pretrained_path}")
            state = torch.load(pretrained_path, map_location=device, weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            missing, unexpected = G.rgb_generator.load_state_dict(state, strict=False)
            print(f"Missing keys: {len(missing)}")
            print(f"Unexpected keys: {len(unexpected)}")
        else:
            print(f"WARNING: Pretrained generator not found at {pretrained_path}")

    D = PatchDiscriminator(in_channels=in_ch + 3, base=base).to(device)

    opt_g = torch.optim.Adam(G.parameters(), lr=lr_g, betas=(beta1, beta2))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr_d, betas=(beta1, beta2))

    edge_loss_fn = EdgeLoss().to(device)
    gan_loss_fn = GANLoss().to(device)
    sem_loss_fn = torch.nn.CrossEntropyLoss()

    scaler_g = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    scaler_d = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    init_csv_logger(log_path, LOG_FIELDS)

    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        G.train()
        D.train()

        g_loss_meter = AverageMeter()
        d_loss_meter = AverageMeter()
        g_l1_m = AverageMeter()
        g_edge_m = AverageMeter()
        g_gan_m = AverageMeter()
        g_sem_m = AverageMeter()
        g_ir_m = AverageMeter()

        for batch in tqdm(train_loader, desc=f"  Epoch {epoch}/{epochs}", leave=False):
            ir = batch["ir"].to(device)
            rgb_gt = batch["rgb"].to(device)
            sem_gt = batch["sem"].to(device)
            bs = ir.size(0)

            # ---- Discriminator step ----
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred_real = D(ir, rgb_gt)
                loss_d_real = gan_loss_fn(pred_real, True)

                with torch.no_grad():
                    out_g = G(ir)
                rgb_fake = out_g["rgb"].detach()

                pred_fake = D(ir, rgb_fake)
                loss_d_fake = gan_loss_fn(pred_fake, False)
                loss_d = 0.5 * (loss_d_real + loss_d_fake)

            scaler_d.scale(loss_d).backward()
            scaler_d.step(opt_d)
            scaler_d.update()
            d_loss_meter.update(loss_d.item(), bs)

            # ---- Generator step ----
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out_g = G(ir)
                rgb_fake = out_g["rgb"]
                sem_logits = out_g["sem_logits"]
                enhanced_ir = out_g["enhanced_ir"]

                g_adv = gan_loss_fn(D(ir, rgb_fake), True)
                g_l1 = F.l1_loss(rgb_fake, rgb_gt)
                g_edge = edge_loss_fn(rgb_fake, rgb_gt)
                g_sem = sem_loss_fn(sem_logits, sem_gt)
                g_ir_loss = F.l1_loss(enhanced_ir, ir)

                loss_g = (
                    w_l1 * g_l1
                    + w_edge * g_edge
                    + w_gan * g_adv
                    + w_sem * g_sem
                    + w_ir * g_ir_loss
                )

            scaler_g.scale(loss_g).backward()
            scaler_g.step(opt_g)
            scaler_g.update()

            g_loss_meter.update(loss_g.item(), bs)
            g_l1_m.update(g_l1.item(), bs)
            g_edge_m.update(g_edge.item(), bs)
            g_gan_m.update(g_adv.item(), bs)
            g_sem_m.update(g_sem.item(), bs)
            g_ir_m.update(g_ir_loss.item(), bs)

        # ---- Validation ----
        G.eval()
        val_l1_m = AverageMeter()
        val_edge_m = AverageMeter()
        with torch.no_grad():
            for batch in valid_loader:
                ir = batch["ir"].to(device)
                rgb_gt = batch["rgb"].to(device)
                out = G(ir)
                val_l1_m.update(F.l1_loss(out["rgb"], rgb_gt).item(), ir.size(0))
                val_edge_m.update(edge_loss_fn(out["rgb"], rgb_gt).item(), ir.size(0))

        elapsed = time.time() - t0
        saved = False
        if val_l1_m.avg < best_val:
            best_val = val_l1_m.avg
            torch.save(G.state_dict(), str(Path(ckpt_dir) / ckpt_name_g))
            torch.save(D.state_dict(), str(Path(ckpt_dir) / ckpt_name_d))
            saved = True

        print(
            f"Epoch {epoch}/{epochs} | "
            f"G={g_loss_meter.avg:.4f} D={d_loss_meter.avg:.4f} | "
            f"val_l1={val_l1_m.avg:.4f} | time={elapsed:.1f}s"
            + (" [saved]" if saved else "")
        )

        append_csv_log(
            log_path,
            {
                "epoch": epoch,
                "g_loss": f"{g_loss_meter.avg:.6f}",
                "d_loss": f"{d_loss_meter.avg:.6f}",
                "g_l1": f"{g_l1_m.avg:.6f}",
                "g_edge": f"{g_edge_m.avg:.6f}",
                "g_gan": f"{g_gan_m.avg:.6f}",
                "g_semantic": f"{g_sem_m.avg:.6f}",
                "g_ir": f"{g_ir_m.avg:.6f}",
                "valid_l1": f"{val_l1_m.avg:.6f}",
                "valid_edge": f"{val_edge_m.avg:.6f}",
                "lr_g": f"{opt_g.param_groups[0]['lr']:.8f}",
                "lr_d": f"{opt_d.param_groups[0]['lr']:.8f}",
                "epoch_time_sec": f"{elapsed:.1f}",
                "checkpoint_saved": saved,
            },
            LOG_FIELDS,
        )

    print(f"\nGAN training complete. Best val L1: {best_val:.6f}")
    print(f"Generator checkpoint: {Path(ckpt_dir) / ckpt_name_g}")
    print(f"Log: {log_path}")


def main():
    parser = argparse.ArgumentParser(description="Train SA-SRIC GAN model.")
    parser.add_argument("--config", type=str, default="configs/train_gan.yaml")
    parser.add_argument("--debug", action="store_true",
                        help="Run 2-epoch smoke test with synthetic data.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None, dest="batch_size")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=None, dest="num_workers")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--pretrained-generator", type=str, default=None, help="Path to pretrained baseline U-Net")
    args = parser.parse_args()
    train_gan(args)


if __name__ == "__main__":
    main()
