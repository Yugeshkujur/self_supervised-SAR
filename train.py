"""
Training script for self-supervised SAR despeckling.

Usage:
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml --loss bias_corrected_mse
    python train.py --config configs/ablation_a3.yaml   # no whitening

Follows ml-engineering and ml-experimentation skills:
  - Fixed random seed for reproducibility
  - WandB logging of real metrics only
  - CosineAnnealingLR schedule
  - Mixed-precision training (AMP)
  - Gradient clipping (max_norm=1.0)
  - Best-checkpoint saving when val_loss improves
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from sar_despeckling.data import SyntheticSARDataset, SARPatchDataset
from sar_despeckling.losses import GammaNLLLoss, BiasCorrectedMSELoss
from sar_despeckling.metrics import psnr, ssim, enl
from sar_despeckling.model import SARDespeckleUNet

__all__ = ["TrainConfig", "train"]


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    # Data
    train_dir:   str = "data/processed/patches/train"
    val_dir:     str = "data/processed/patches/val"
    pair_dir:    str | None = None   # None → synthetic or single-image mode
    synthetic:   bool = True         # True → use SyntheticSARDataset
    clean_dir:   str = "data/processed/patches/clean_train"  # for synthetic mode

    # Model
    base_channels: int = 64
    depth:         int = 4
    input_domain:  str = "log"       # 'log' or 'intensity'

    # Loss
    loss:         str   = "gamma_nll"   # 'gamma_nll' | 'bias_corrected_mse' | 'standard_mse'
    L:            int   = 1             # number of looks
    whitening:    bool  = True          # apply spectral whitening pre-processing

    # Optimiser
    lr:           float = 1e-4
    weight_decay: float = 1e-5
    grad_clip:    float = 1.0

    # Schedule
    max_epochs:         int = 100
    early_stop_patience: int = 15
    T_max:              int = 100   # CosineAnnealingLR period

    # Training
    batch_size:  int = 16
    patch_size:  int = 256
    num_workers: int = 4
    seed:        int = 42

    # Logging
    use_wandb:   bool = False
    wandb_project: str = "sar-despeckling"
    run_name:    str = "run"

    # Output
    checkpoint_dir: str = "checkpoints"
    log_interval:   int = 10   # log every N batches

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w") as f:
            yaml.dump(self.__dict__, f, default_flow_style=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_loss(cfg: TrainConfig) -> nn.Module:
    if cfg.loss == "gamma_nll":
        return GammaNLLLoss(L=cfg.L)
    elif cfg.loss == "bias_corrected_mse":
        return BiasCorrectedMSELoss(L=cfg.L)
    elif cfg.loss == "standard_mse":
        return nn.MSELoss()
    else:
        raise ValueError(f"Unknown loss: {cfg.loss}")


def _make_run_name(cfg: TrainConfig) -> str:
    return f"{cfg.loss}__L{cfg.L}__ws{int(cfg.whitening)}__seed{cfg.seed}"


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(cfg: TrainConfig) -> None:
    _set_seed(cfg.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    run_name = cfg.run_name if cfg.run_name != "run" else _make_run_name(cfg)
    ckpt_dir = Path(cfg.checkpoint_dir) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # --- WandB ---
    if cfg.use_wandb:
        import wandb
        wandb.init(
            project=cfg.wandb_project,
            name=run_name,
            config=cfg.__dict__,
            tags=["sentinel1", cfg.loss],
        )

    # --- Datasets ---
    if cfg.synthetic:
        train_ds = SyntheticSARDataset(
            clean_dir=cfg.clean_dir, L=cfg.L,
            input_domain=cfg.input_domain, augment=True,
        )
        val_clean = Path(cfg.clean_dir).parent / "clean_val"
        val_ds = SyntheticSARDataset(
            clean_dir=str(val_clean), L=cfg.L,
            input_domain=cfg.input_domain, augment=False,
        )
    else:
        train_ds = SARPatchDataset(
            patch_dir=cfg.train_dir, L=cfg.L,
            input_domain=cfg.input_domain, augment=True,
            pair_dir=cfg.pair_dir,
        )
        val_ds = SARPatchDataset(
            patch_dir=cfg.val_dir, L=cfg.L,
            input_domain=cfg.input_domain, augment=False,
        )

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True,
    )

    # --- Model ---
    model = SARDespeckleUNet(
        in_channels=1,
        base_channels=cfg.base_channels,
        depth=cfg.depth,
        input_domain=cfg.input_domain,
    ).to(device)
    print(f"Model parameters: {model.num_parameters:,}")

    # --- Loss ---
    criterion = _build_loss(cfg).to(device)

    # --- Optimiser + schedule ---
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.T_max
    )
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    # --- Training ---
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            if cfg.synthetic:
                I1, I2, _ = batch   # (B,1,H,W) each
            else:
                I1, I2 = batch

            I1, I2 = I1.to(device), I2.to(device)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                pred = model(I1)                       # (B,1,H,W) positive R̂

                if cfg.loss == "gamma_nll":
                    # pred is intensity; I2 is log → convert back to intensity
                    if cfg.input_domain == "log":
                        from scipy.special import digamma
                        bias = float(digamma(cfg.L) - np.log(cfg.L))
                        I2_intensity = torch.exp(I2 + bias)
                    else:
                        I2_intensity = I2
                    loss = criterion(pred, I2_intensity)
                elif cfg.loss == "bias_corrected_mse":
                    pred_log = torch.log(pred.clamp(min=1e-7))
                    loss = criterion(pred_log, I2)
                else:
                    loss = criterion(pred, I2)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            epoch_loss += loss.item()
            if step % cfg.log_interval == 0:
                print(f"  [E{epoch} S{step}] loss={loss.item():.5f}")

        scheduler.step()
        avg_train_loss = epoch_loss / len(train_loader)

        # --- Validation ---
        val_loss = _validate(model, val_loader, criterion, cfg, device)
        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d}/{cfg.max_epochs} | "
            f"train={avg_train_loss:.5f} | val={val_loss:.5f} | {elapsed:.1f}s"
        )

        if cfg.use_wandb:
            import wandb
            wandb.log({"epoch": epoch, "train/loss": avg_train_loss, "val/loss": val_loss})

        # --- Checkpoint ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg.__dict__,
                    "val_loss": val_loss,
                },
                ckpt_dir / "best.pt",
            )
            print(f"  → Saved best checkpoint (val_loss={val_loss:.5f})")
        else:
            patience_counter += 1
            if patience_counter >= cfg.early_stop_patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    # Save final checkpoint
    torch.save(
        {"epoch": epoch, "model": model.state_dict(), "config": cfg.__dict__},
        ckpt_dir / "final.pt",
    )
    if cfg.use_wandb:
        import wandb
        wandb.finish()
    print("Training complete.")


def _validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    cfg: TrainConfig,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            if cfg.synthetic:
                I1, I2, _ = batch
            else:
                I1, I2 = batch
            I1, I2 = I1.to(device), I2.to(device)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                pred = model(I1)
                if cfg.loss == "gamma_nll":
                    if cfg.input_domain == "log":
                        from scipy.special import digamma
                        bias = float(digamma(cfg.L) - np.log(cfg.L))
                        I2_int = torch.exp(I2 + bias)
                    else:
                        I2_int = I2
                    loss = criterion(pred, I2_int)
                elif cfg.loss == "bias_corrected_mse":
                    pred_log = torch.log(pred.clamp(min=1e-7))
                    loss = criterion(pred_log, I2)
                else:
                    loss = criterion(pred, I2)
            total_loss += loss.item()
    return total_loss / max(len(loader), 1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train SAR despeckling model.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--loss", type=str, default=None)
    parser.add_argument("--L", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--whitening", action="store_true", default=None)
    parser.add_argument("--no-whitening", dest="whitening", action="store_false")
    args = parser.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    if args.loss is not None:
        cfg.loss = args.loss
    if args.L is not None:
        cfg.L = args.L
    if args.seed is not None:
        cfg.seed = args.seed
    if args.whitening is not None:
        cfg.whitening = args.whitening

    train(cfg)


if __name__ == "__main__":
    main()
