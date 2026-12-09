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
    blind_spot:    bool = True       # False for paired Noise2Noise
    upsample_mode: str = "transpose" # 'transpose' or 'bilinear'
    residual:      bool = False      # True -> log-residual reflectivity prediction

    # Loss
    loss:         str   = "gamma_nll"   # 'gamma_nll' | 'bias_corrected_mse' | 'standard_mse'
    L:            int   = 1             # number of looks
    whitening:    bool  = True          # apply spectral whitening pre-processing
    temporal_change_weight: bool = False # downweight real temporal change in pair_dir training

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


def _temporal_change_weights(
    raw_log_i1: torch.Tensor,
    raw_log_i2: torch.Tensor,
    tau: float = 0.5,
    sigma: float = 0.5,
) -> torch.Tensor:
    """
    Unbiased hollow-ring 5x5 local log-ratio change weight in [0.05, 1.0].

    Excludes the centre pixel so weight w(x) is strictly independent of target
    pixel speckle I2(x), preserving E[w(x) * I2(x) | w(x)] = w(x) * R2(x).
    """
    diff = raw_log_i2 - raw_log_i1
    k = torch.ones((1, 1, 5, 5), device=diff.device, dtype=diff.dtype)
    k[0, 0, 2, 2] = 0.0
    k = k / k.sum()
    padded = torch.nn.functional.pad(diff, (2, 2, 2, 2), mode="reflect")
    local_delta = torch.nn.functional.conv2d(padded, k).abs()
    excess = torch.clamp(local_delta - tau, min=0.0)
    return torch.clamp(torch.exp(-0.5 * (excess / sigma) ** 2), min=0.05).detach()


def _compute_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    criterion: nn.Module,
    cfg: TrainConfig,
    inputs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute loss with target domain aligned to SARPatchDataset/SyntheticSARDataset."""
    if cfg.input_domain == "log":
        from scipy.special import digamma
        bias = float(digamma(cfg.L) - np.log(cfg.L))
        raw_log_i2 = target + bias
        raw_log_i1 = (inputs + bias) if inputs is not None else None
    else:
        raw_log_i2 = torch.log(target.clamp(min=1e-7))
        raw_log_i1 = torch.log(inputs.clamp(min=1e-7)) if inputs is not None else None

    if cfg.loss == "gamma_nll":
        i2_intensity = torch.exp(raw_log_i2) if cfg.input_domain == "log" else target
        if cfg.temporal_change_weight and raw_log_i1 is not None:
            w = _temporal_change_weights(raw_log_i1, raw_log_i2)
            pred_safe = pred.clamp(min=1e-7)
            elem = cfg.L * (torch.log(pred_safe) + i2_intensity / pred_safe)
            return (w * elem).sum() / w.sum().clamp(min=1e-6)
        return criterion(pred, i2_intensity)
    if cfg.loss == "bias_corrected_mse":
        pred_log = torch.log(pred.clamp(min=1e-7))
        return criterion(pred_log, raw_log_i2)
    # standard_mse: log-domain N2N MSE exhibits digamma bias (Theorem 1)
    pred_log = torch.log(pred.clamp(min=1e-7))
    return criterion(pred_log, raw_log_i2)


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
        blind_spot=cfg.blind_spot,
        upsample_mode=cfg.upsample_mode,
        residual=cfg.residual,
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
                loss = _compute_loss(pred, I2, criterion, cfg, inputs=I1)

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
    n2v_mask_val = (not cfg.synthetic) and (not cfg.blind_spot)
    with torch.no_grad():
        for batch in loader:
            if cfg.synthetic:
                I1, I2, _ = batch
            else:
                I1, I2 = batch
            I1, I2 = I1.to(device), I2.to(device)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                if n2v_mask_val:
                    # Mask a stride-4 grid with its 5x5 outer-ring mean (radius 2) so non-blind
                    # Noise2Noise models cannot cheat single-image val_loss by copying input pixels.
                    k = torch.zeros((1, 1, 5, 5), device=device, dtype=I1.dtype)
                    k[0, 0, 0, :] = 1.0
                    k[0, 0, -1, :] = 1.0
                    k[0, 0, :, 0] = 1.0
                    k[0, 0, :, -1] = 1.0
                    k = k / k.sum()
                    ring_avg = torch.nn.functional.conv2d(
                        torch.nn.functional.pad(I1, (2, 2, 2, 2), mode="reflect"), k
                    )
                    mask = torch.zeros_like(I1, dtype=torch.bool)
                    mask[:, :, 1::4, 1::4] = True
                    I1_in = torch.where(mask, ring_avg, I1)
                    pred = model(I1_in)
                    from scipy.special import digamma
                    bias = float(digamma(cfg.L) - np.log(cfg.L))
                    i2_int = torch.exp(I2 + bias) if cfg.input_domain == "log" else I2
                    pred_m = pred[mask].clamp(min=1e-7)
                    loss = (cfg.L * (torch.log(pred_m) + i2_int[mask] / pred_m)).mean()
                else:
                    pred = model(I1)
                    loss = _compute_loss(pred, I2, criterion, cfg)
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
