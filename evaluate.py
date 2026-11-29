"""
Evaluation script: compute all metrics on a held-out test set.

Usage:
    python evaluate.py --checkpoint checkpoints/gamma_nll__L1__ws1__seed42/best.pt \\
                       --test-dir data/processed/patches/test \\
                       --clean-dir data/processed/patches/clean_test \\
                       --L 1 --output results/gamma_nll_L1.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from sar_despeckling.data import SyntheticSARDataset
from sar_despeckling.data.synthetic import log_speckle_bias
from sar_despeckling.metrics import SAREvaluator, psnr, ssim, enl, radiometric_bias
from sar_despeckling.model import SARDespeckleUNet

__all__ = ["evaluate"]


def evaluate(
    checkpoint_path: str | Path,
    clean_dir: str | Path,
    L: int = 1,
    batch_size: int = 8,
    num_workers: int = 2,
    output: str | Path | None = None,
) -> dict[str, float]:
    """
    Evaluate a trained model on synthetic test data with known ground truth.

    Args:
        checkpoint_path: Path to .pt checkpoint produced by train.py.
        clean_dir:       Directory of clean .npy test patches.
        L:               Number of looks.
        batch_size:      Batch size for inference.
        num_workers:     DataLoader workers.
        output:          Path to save JSON results.

    Returns:
        dict of metric name → mean value across all test patches.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # --- Load checkpoint ---
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg_dict = ckpt.get("config", {})
    base_channels = cfg_dict.get("base_channels", 64)
    depth         = cfg_dict.get("depth", 4)
    input_domain  = cfg_dict.get("input_domain", "log")

    model = SARDespeckleUNet(
        in_channels=1, base_channels=base_channels,
        depth=depth, input_domain=input_domain,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint from {checkpoint_path} (epoch {ckpt.get('epoch', '?')})")

    # --- Dataset ---
    test_ds = SyntheticSARDataset(
        clean_dir=clean_dir, L=L, input_domain=input_domain, augment=False
    )
    loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    bias = log_speckle_bias(L)

    all_psnr: list[float] = []
    all_ssim: list[float] = []
    all_enl:  list[float] = []
    all_bias: list[float] = []

    with torch.no_grad():
        for I1, I2, R_true in tqdm(loader, desc="Evaluating"):
            I1 = I1.to(device)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                pred = model(I1)   # (B, 1, H, W) positive R̂

            pred_np = pred.cpu().numpy()[:, 0]    # (B, H, W)
            R_np    = R_true.numpy()[:, 0]        # (B, H, W)

            # Normalise to [0, 1] per patch for PSNR/SSIM
            for b in range(pred_np.shape[0]):
                r_max  = max(float(R_np[b].max()), 1e-8)
                R_norm = R_np[b] / r_max
                p_norm = np.clip(pred_np[b] / r_max, 0, None)

                all_psnr.append(psnr(R_norm, p_norm, data_range=1.0))
                all_ssim.append(ssim(R_norm, p_norm, data_range=1.0))
                all_enl.append(enl(pred_np[b]))

                # Radiometric bias on whole patch (no clean reference needed)
                # reconstruct noisy as E[I] = R → use R as reference
                all_bias.append(float(pred_np[b].mean()) / max(float(R_np[b].mean()), 1e-8))

    results = {
        "PSNR_mean":  float(np.mean(all_psnr)),
        "PSNR_std":   float(np.std(all_psnr)),
        "SSIM_mean":  float(np.mean(all_ssim)),
        "SSIM_std":   float(np.std(all_ssim)),
        "ENL_mean":   float(np.mean(all_enl)),
        "ENL_std":    float(np.std(all_enl)),
        "RadBias_mean": float(np.mean(all_bias)),
        "RadBias_std":  float(np.std(all_bias)),
        "n_patches":  len(all_psnr),
    }

    print("\n=== Evaluation Results ===")
    for k, v in results.items():
        print(f"  {k:20s}: {v:.4f}")

    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved to {output}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SAR despeckling model.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--clean-dir",  type=str, required=True)
    parser.add_argument("--L",          type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output",     type=str, default=None)
    args = parser.parse_args()

    evaluate(
        checkpoint_path=args.checkpoint,
        clean_dir=args.clean_dir,
        L=args.L,
        batch_size=args.batch_size,
        output=args.output,
    )


if __name__ == "__main__":
    main()
