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
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from sar_despeckling.data import SARPatchDataset, SyntheticSARDataset
from sar_despeckling.data.synthetic import log_speckle_bias
from sar_despeckling.metrics import (
    SAREvaluator,
    edge_preservation_index,
    enl,
    gradient_correlation,
    psnr,
    radiometric_bias,
    ratio_image_stats,
    ssim,
    touzi_edge_preservation,
)
from sar_despeckling.model import SARDespeckleUNet

__all__ = ["evaluate", "evaluate_real"]


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_model(checkpoint_path: str | Path, device: torch.device) -> tuple[SARDespeckleUNet, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("config", {})
    model = SARDespeckleUNet(
        in_channels=1,
        base_channels=cfg_dict.get("base_channels", 64),
        depth=cfg_dict.get("depth", 4),
        input_domain=cfg_dict.get("input_domain", "log"),
        blind_spot=cfg_dict.get("blind_spot", True),
        upsample_mode=cfg_dict.get("upsample_mode", "transpose"),
        residual=cfg_dict.get("residual", False),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint from {checkpoint_path} (epoch {ckpt.get('epoch', '?')})")
    return model, cfg_dict


def _predict_reflect_padded(
    model: SARDespeckleUNet,
    x: torch.Tensor,
    pad: int = 32,
) -> torch.Tensor:
    """Run model with reflection padding to eliminate U-Net Conv2d zero-pad border halos."""
    h, w = x.shape[-2:]
    eff_pad = pad if min(h, w) > pad else ((min(h, w) - 1) // 16) * 16
    if eff_pad <= 0 or eff_pad % 16 != 0:
        return model(x)
    x_pad = torch.nn.functional.pad(x, (eff_pad, eff_pad, eff_pad, eff_pad), mode="reflect")
    out = model(x_pad)
    return out[:, :, eff_pad:-eff_pad, eff_pad:-eff_pad]


def _extract_roi_window(
    patch: np.ndarray,
    patch_meta: dict,
    roi_bounds: list[float],
) -> np.ndarray | None:
    """Slice pixels inside [xmin, ymin, xmax, ymax] from a patch using its UTM bounds."""
    px0, py0, px1, py1 = (
        patch_meta["x_min"],
        patch_meta["y_min"],
        patch_meta["x_max"],
        patch_meta["y_max"],
    )
    rx0, ry0, rx1, ry1 = roi_bounds
    if rx1 <= px0 or rx0 >= px1 or ry1 <= py0 or ry0 >= py1:
        return None
    H, W = patch.shape
    res_x = (px1 - px0) / W
    res_y = (py1 - py0) / H
    c0 = max(0, int(round((rx0 - px0) / res_x)))
    c1 = min(W, int(round((rx1 - px0) / res_x)))
    r0 = max(0, int(round((py1 - ry1) / res_y)))
    r1 = min(H, int(round((py1 - ry0) / res_y)))
    if c1 <= c0 or r1 <= r0:
        return None
    return patch[r0:r1, c0:c1]


def evaluate_real(
    checkpoint_path: str | Path,
    test_dir: str | Path,
    L: int = 5,
    batch_size: int = 8,
    num_workers: int = 2,
    patch_index_path: str | Path | None = None,
    roi_geojson_path: str | Path | None = None,
    output: str | Path | None = None,
) -> dict[str, object]:
    """
    Evaluate a trained model on held-out real Sentinel-1 test patches.

    Computes EPI, ratio-image stats (mean, std, ENL_ratio), patch-level ENL and
    radiometric bias, plus per-ROI metrics (water, agriculture, urban) when
    patch_index_path + roi_geojson_path are provided.
    """
    device = _select_device()
    model, cfg_dict = _load_model(checkpoint_path, device)
    input_domain = cfg_dict.get("input_domain", "log")
    bias = log_speckle_bias(L)

    test_ds = SARPatchDataset(
        patch_dir=test_dir, L=L, input_domain=input_domain, augment=False
    )
    loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    all_preds: list[np.ndarray] = []
    all_noisy: list[np.ndarray] = []
    all_legacy_grad: list[float] = []
    all_touzi_patch: list[float] = []
    all_ratio_mean: list[float] = []
    all_ratio_std: list[float] = []
    all_ratio_enl: list[float] = []
    all_ratio_grad_corr: list[float] = []

    with torch.no_grad():
        for I1, _ in tqdm(loader, desc="Evaluating (real)"):
            I1_dev = I1.to(device)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                pred = _predict_reflect_padded(model, I1_dev, pad=32)

            pred_np = pred.cpu().numpy()[:, 0]
            if input_domain == "log":
                noisy_np = np.exp(I1.numpy()[:, 0] + bias)
            else:
                noisy_np = I1.numpy()[:, 0]

            for b in range(pred_np.shape[0]):
                p_b = pred_np[b].astype(np.float32)
                n_b = noisy_np[b].astype(np.float32)
                all_preds.append(p_b)
                all_noisy.append(n_b)
                all_legacy_grad.append(edge_preservation_index(p_b, n_b))
                all_touzi_patch.append(touzi_edge_preservation(p_b, n_b))
                rs = ratio_image_stats(n_b, p_b, noisy_L=L)
                all_ratio_mean.append(rs["mean"])
                all_ratio_std.append(rs["std"])
                all_ratio_enl.append(rs["ratio_enl"])
                all_ratio_grad_corr.append(rs["ratio_grad_corr"])

    roi_metrics: dict[str, dict[str, float]] = {}
    hom_biases: list[float] = []
    edge_touzi: list[float] = []
    if patch_index_path is not None and roi_geojson_path is not None:
        idx_data = json.loads(Path(patch_index_path).read_text(encoding="utf-8"))
        roi_fc = json.loads(Path(roi_geojson_path).read_text(encoding="utf-8"))
        name_to_idx = {f.name: i for i, f in enumerate(test_ds.files)}
        meta_by_file = {p["file"]: p for p in idx_data.get("patches", [])}

        by_land_cover: dict[str, dict[str, list[float]]] = {}
        for feat in roi_fc.get("features", []):
            props = feat["properties"]
            roi_id = props["id"]
            lc = props["land_cover"]
            bounds = props["utm32_bounds"]
            for p_name in props.get("test_patches", []):
                if p_name not in name_to_idx or p_name not in meta_by_file:
                    continue
                idx = name_to_idx[p_name]
                p_win = _extract_roi_window(all_preds[idx], meta_by_file[p_name], bounds)
                n_win = _extract_roi_window(all_noisy[idx], meta_by_file[p_name], bounds)
                if p_win is None or n_win is None or p_win.size < 64:
                    continue
                rs_roi = ratio_image_stats(n_win, p_win, noisy_L=L)
                rb_roi = radiometric_bias(p_win, n_win)
                touzi_roi = touzi_edge_preservation(p_win, n_win)
                legacy_roi = edge_preservation_index(p_win, n_win)
                roi_entry = {
                    "ENL_noisy": enl(n_win),
                    "ENL_despeckled": enl(p_win),
                    "RadiometricBias": rb_roi,
                    "Touzi_EPI": touzi_roi,
                    "grad_ratio_legacy": legacy_roi,
                    "ratio_mean": rs_roi["mean"],
                    "ratio_enl": rs_roi["ratio_enl"],
                    "ratio_grad_corr": rs_roi["ratio_grad_corr"],
                }
                roi_metrics[roi_id] = roi_entry
                if lc in {"water", "agriculture"} and np.isfinite(rb_roi):
                    hom_biases.append(float(rb_roi))
                if lc == "edge" and np.isfinite(touzi_roi):
                    edge_touzi.append(float(touzi_roi))
                agg = by_land_cover.setdefault(lc, {k: [] for k in roi_entry})
                for k, v in roi_entry.items():
                    if np.isfinite(v):
                        agg[k].append(float(v))
                break

        for lc, vals in by_land_cover.items():
            roi_metrics[f"mean_{lc}"] = {k: float(np.mean(v)) for k, v in vals.items() if v}

    touzi_vals = edge_touzi if edge_touzi else all_touzi_patch
    status = "ok"
    status_reason = None
    if cfg_dict.get("run_name") == "real_a3_no_whitening" or (
        cfg_dict.get("loss") == "gamma_nll"
        and cfg_dict.get("whitening") is False
        and cfg_dict.get("blind_spot", True)
        and cfg_dict.get("upsample_mode", "transpose") == "transpose"
        and not cfg_dict.get("residual", False)
    ):
        status = "not applicable"
        status_reason = (
            "Spectral whitening ablation applies only to complex SLC input; "
            "GRD intensity runs are identical to A1."
        )

    results: dict[str, object] = {
        "git_commit": _get_git_commit(),
        "checkpoint": str(checkpoint_path),
        "config": cfg_dict,
        "test_dir": str(test_dir),
        "L": L,
        "noisy_L": L,
        "n_patches": len(all_preds),
        "status": status,
        "status_reason": status_reason,
        "Touzi_EPI_mean": float(np.mean(touzi_vals)),
        "Touzi_EPI_std": float(np.std(touzi_vals)),
        "Touzi_EPI_scope": "annotated_edge_rois" if edge_touzi else "all_patches",
        "grad_ratio_legacy": float(np.mean(all_legacy_grad)),
        "ratio_mean": float(np.mean(all_ratio_mean)),
        "ratio_std": float(np.mean(all_ratio_std)),
        "ratio_enl": float(np.mean(all_ratio_enl)),
        "ratio_grad_corr_mean": float(np.mean(all_ratio_grad_corr)),
        "RadBias_mean": float(np.mean(hom_biases)) if hom_biases else None,
        "RadBias_std": float(np.std(hom_biases)) if hom_biases else None,
        "RadBias_scope": "homogeneous_rois (water + agriculture)" if hom_biases else "missing_rois",
        "rois": roi_metrics,
    }

    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved to {output}")

    return results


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
    device = _select_device()
    model, cfg_dict = _load_model(checkpoint_path, device)
    input_domain = cfg_dict.get("input_domain", "log")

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
    all_grad_corr: list[float] = []
    all_ratio_mean: list[float] = []
    all_ratio_std: list[float] = []
    all_ratio_enl: list[float] = []
    all_ratio_grad_corr: list[float] = []

    with torch.no_grad():
        for I1, I2, R_true in tqdm(loader, desc="Evaluating"):
            I1_dev = I1.to(device)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                pred = _predict_reflect_padded(model, I1_dev, pad=32)   # (B, 1, H, W) positive R̂

            pred_np = pred.cpu().numpy()[:, 0]    # (B, H, W)
            R_np    = R_true.numpy()[:, 0]        # (B, H, W)
            noisy_np = np.exp(I1.numpy()[:, 0] + bias) if input_domain == "log" else I1.numpy()[:, 0]

            # Normalise to [0, 1] per patch for PSNR/SSIM
            for b in range(pred_np.shape[0]):
                r_max  = max(float(R_np[b].max()), 1e-8)
                R_norm = R_np[b] / r_max
                p_norm = np.clip(pred_np[b] / r_max, 0, None)

                all_psnr.append(psnr(R_norm, p_norm, data_range=1.0))
                all_ssim.append(ssim(R_norm, p_norm, data_range=1.0))
                all_enl.append(enl(pred_np[b]))
                all_grad_corr.append(gradient_correlation(pred_np[b], R_np[b]))
                rs = ratio_image_stats(noisy_np[b], pred_np[b], noisy_L=L)
                all_ratio_mean.append(rs["mean"])
                all_ratio_std.append(rs["std"])
                all_ratio_enl.append(rs["ratio_enl"])
                all_ratio_grad_corr.append(rs["ratio_grad_corr"])

                all_bias.append(float(pred_np[b].mean()) / max(float(R_np[b].mean()), 1e-8))

    results = {
        "git_commit": _get_git_commit(),
        "checkpoint": str(checkpoint_path),
        "config": cfg_dict,
        "clean_dir": str(clean_dir),
        "L": L,
        "noisy_L": L,
        "PSNR_mean":  float(np.mean(all_psnr)),
        "PSNR_std":   float(np.std(all_psnr)),
        "SSIM_mean":  float(np.mean(all_ssim)),
        "SSIM_std":   float(np.std(all_ssim)),
        "ENL_mean":   float(np.mean(all_enl)),
        "ENL_std":    float(np.std(all_enl)),
        "grad_corr_mean": float(np.mean(all_grad_corr)),
        "grad_corr_std":  float(np.std(all_grad_corr)),
        "ratio_mean": float(np.mean(all_ratio_mean)),
        "ratio_std":  float(np.mean(all_ratio_std)),
        "ratio_enl":  float(np.mean(all_ratio_enl)),
        "ratio_grad_corr_mean": float(np.mean(all_ratio_grad_corr)),
        "RadBias_mean": float(np.mean(all_bias)),
        "RadBias_std":  float(np.std(all_bias)),
        "n_patches":  len(all_psnr),
    }

    print("\n=== Evaluation Results ===")
    for k, v in results.items():
        if isinstance(v, (int, float)):
            print(f"  {k:20s}: {v:.4f}" if isinstance(v, float) else f"  {k:20s}: {v}")

    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved to {output}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SAR despeckling model.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--clean-dir",  type=str, default=None)
    parser.add_argument("--test-dir",   type=str, default=None)
    parser.add_argument("--test-index", type=str, default=None)
    parser.add_argument("--roi-geojson", type=str, default=None)
    parser.add_argument("--L",          type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output",     type=str, default=None)
    args = parser.parse_args()

    if args.test_dir is not None:
        evaluate_real(
            checkpoint_path=args.checkpoint,
            test_dir=args.test_dir,
            L=args.L,
            batch_size=args.batch_size,
            patch_index_path=args.test_index,
            roi_geojson_path=args.roi_geojson,
            output=args.output,
        )
    elif args.clean_dir is not None:
        evaluate(
            checkpoint_path=args.checkpoint,
            clean_dir=args.clean_dir,
            L=args.L,
            batch_size=args.batch_size,
            output=args.output,
        )
    else:
        parser.error("Either --clean-dir (synthetic) or --test-dir (real) is required.")


if __name__ == "__main__":
    main()
