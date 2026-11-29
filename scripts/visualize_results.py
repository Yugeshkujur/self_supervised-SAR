"""
Generate visual comparison figure (Paper Fig 4):
Clean ground truth R | Noisy input I | Despeckled R_hat | Ratio image (I / R_hat) | Absolute error

Usage:
    python scripts/visualize_results.py \
        --checkpoint checkpoints/gamma_nll__L1__ws1__seed42/best.pt \
        --clean-dir data/processed/patches/clean_test \
        --L 1 \
        --num-samples 3 \
        --output paper/figures/fig4_synthetic_results.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import torch

from sar_despeckling.data.synthetic import add_speckle, log_speckle_bias
from sar_despeckling.metrics import psnr, ssim, enl, radiometric_bias
from sar_despeckling.model import SARDespeckleUNet


def visualize(
    checkpoint_path: str | Path,
    clean_dir: str | Path,
    L: int = 1,
    num_samples: int = 3,
    output: str | Path = "paper/figures/fig4_synthetic_results.png",
) -> None:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg_dict = ckpt.get("config", {})
    base_channels = cfg_dict.get("base_channels", 64)
    depth = cfg_dict.get("depth", 4)
    input_domain = cfg_dict.get("input_domain", "log")

    model = SARDespeckleUNet(
        in_channels=1,
        base_channels=base_channels,
        depth=depth,
        input_domain=input_domain,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    files = sorted(Path(clean_dir).glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No clean patches found in {clean_dir}")

    selected_files = files[:num_samples]
    bias = log_speckle_bias(L)

    fig, axes = plt.subplots(num_samples, 5, figsize=(18, 3.6 * num_samples))
    if num_samples == 1:
        axes = np.expand_dims(axes, 0)

    titles = [
        "Clean Reference (R)",
        f"Noisy SAR (I, L={L})",
        "Ours (Gamma NLL Despeckled)",
        "Ratio Image (I / R̂)",
        "Absolute Error |R̂ - R|",
    ]

    for row_idx, file_path in enumerate(selected_files):
        R = np.load(file_path).astype(np.float32)
        if R.ndim == 3:
            R = R[0]

        np.random.seed(row_idx + 100)
        I_noisy = add_speckle(R, L=L)

        # Preprocess input
        if input_domain == "log":
            inp_val = np.log(np.maximum(I_noisy, 1e-7)) - bias
        else:
            inp_val = I_noisy

        inp_tensor = torch.from_numpy(inp_val[None, None, ...]).to(device)

        with torch.no_grad():
            pred = model(inp_tensor)
        R_hat = pred.squeeze().cpu().numpy()

        # Compute metrics for this patch
        p_val = psnr(R, R_hat, data_range=float(R.max()))
        s_val = ssim(R, R_hat, data_range=float(R.max()))
        e_val = enl(R_hat)
        b_val = radiometric_bias(R_hat, I_noisy)

        # Ratio and error
        ratio = I_noisy / np.maximum(R_hat, 1e-6)
        error = np.abs(R_hat - R)

        cols = [R, I_noisy, R_hat, ratio, error]
        cmaps = ["gray", "gray", "gray", "viridis", "inferno"]

        for col_idx in range(5):
            ax = axes[row_idx, col_idx]
            im = ax.imshow(cols[col_idx], cmap=cmaps[col_idx])
            if row_idx == 0:
                ax.set_title(titles[col_idx], fontsize=13, fontweight="bold", pad=8)
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            if col_idx == 2:
                # Annotate metrics on the despeckled output
                ax.text(
                    0.03,
                    0.05,
                    f"PSNR: {p_val:.2f} dB\nSSIM: {s_val:.3f}\nENL: {e_val:.1f}\nBias: {b_val:.3f}",
                    color="cyan",
                    fontsize=9,
                    fontweight="semibold",
                    transform=ax.transAxes,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.6),
                )

    plt.tight_layout()
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved visual comparison figure to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize SAR despeckling results.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--clean-dir", type=str, default="data/processed/patches/clean_test")
    parser.add_argument("--L", type=int, default=1)
    parser.add_argument("--num-samples", type=int, default=3)
    parser.add_argument("--output", type=str, default="paper/figures/fig4_synthetic_results.png")
    args = parser.parse_args()

    visualize(
        checkpoint_path=args.checkpoint,
        clean_dir=args.clean_dir,
        L=args.L,
        num_samples=args.num_samples,
        output=args.output,
    )
