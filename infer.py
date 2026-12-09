"""
CLI inference script for self-supervised SAR despeckling.

Usage:
    python infer.py --checkpoint checkpoints/real_s1/real_a1_gamma_nll/best.pt \
        --input data/processed/patches_real_grd/test/test_000384.npy \
        --L 5 --output-dir outputs/sirmione_a1/
"""

from __future__ import annotations

import argparse
import json
import subprocess
import warnings
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import rasterio
import torch
from PIL import Image, ImageDraw
from scipy.special import digamma

from sar_despeckling.metrics.metrics import (
    edge_preservation_index,
    enl,
    psnr,
    radiometric_bias,
    ratio_image_stats,
    ssim,
)
from sar_despeckling.model.model import SARDespeckleUNet

__all__ = [
    "load_checkpoint_and_model",
    "load_sar_input",
    "preprocess_input",
    "invert_preprocess",
    "cosine_blend_window",
    "reflect_pad_to_shape",
    "tiled_infer",
    "run_inference",
]


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def log_speckle_bias(L: int | float) -> float:
    """Return digamma(L) - log(L) bias constant."""
    return float(digamma(L) - np.log(L))


def preprocess_input(
    intensity: np.ndarray,
    input_domain: str,
    L: int | float,
) -> np.ndarray:
    """Apply exact training preprocessing without clipping high speckled intensities."""
    arr = intensity.astype(np.float32)
    if input_domain == "log":
        safe = np.maximum(arr, 1e-7)
        return (np.log(safe) - log_speckle_bias(L)).astype(np.float32)
    if input_domain == "intensity":
        return arr
    raise ValueError(f"Unsupported input_domain {input_domain!r}; expected 'log' or 'intensity'.")


def invert_preprocess(
    transformed: np.ndarray,
    input_domain: str,
    L: int | float,
    undo_bias: bool = True,
) -> np.ndarray:
    """Invert preprocess_input back to linear intensity (exact round-trip for >= 1e-7)."""
    arr = transformed.astype(np.float32)
    if input_domain == "log":
        shift = log_speckle_bias(L) if undo_bias else 0.0
        return np.exp(arr + shift).astype(np.float32)
    if input_domain == "intensity":
        return arr
    raise ValueError(f"Unsupported input_domain {input_domain!r}.")


def load_sar_input(
    input_path: str | Path,
    band: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Load noisy SAR intensity from .npy, .tif/.tiff, or .png/.jpg with strict validation.

    Returns:
        (intensity_2d_float32, input_metadata)
    """
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Input file is empty (0 bytes): {path}")

    suffix = path.suffix.lower()
    is_radiometrically_valid = True

    if suffix == ".npy":
        arr = np.load(path)
        src_dtype = str(arr.dtype)
        if np.iscomplexobj(arr):
            arr = (np.abs(arr) ** 2).astype(np.float32)
        else:
            if not np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_:
                raise ValueError(f"Unsupported .npy dtype {arr.dtype}; expected numeric array.")
            arr = arr.astype(np.float32)
    elif suffix in {".tif", ".tiff"}:
        with rasterio.open(path) as src:
            if src.count < 1:
                raise ValueError(f"GeoTIFF has 0 bands: {path}")
            if band < 1 or band > src.count:
                raise ValueError(f"Requested band {band} out of range [1, {src.count}] for {path}")
            arr = src.read(band)
            src_dtype = str(arr.dtype)
            arr = arr.astype(np.float32)
    elif suffix in {".png", ".jpg", ".jpeg"}:
        msg = (
            f"8-bit image '{path.name}' loses Gamma speckle statistics; "
            "output is NOT radiometrically valid."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        print(f"WARNING: {msg}")
        is_radiometrically_valid = False
        img = Image.open(path).convert("L")
        raw = np.asarray(img)
        src_dtype = str(raw.dtype)
        arr = (raw.astype(np.float32) / 255.0).astype(np.float32)
    else:
        raise ValueError(
            f"Unsupported input format '{suffix}'. Supported: .npy, .tif, .tiff, .png, .jpg."
        )

    if arr.size == 0:
        raise ValueError(f"Loaded array is empty: {path}")
    if arr.ndim == 3:
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[2] == 1:
            arr = arr[:, :, 0]
        else:
            raise ValueError(f"Expected 2-D single-channel image, got shape {arr.shape}.")
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2-D array, got {arr.ndim}-D shape {arr.shape}.")

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Input image contains NaN or Inf values: {path}")

    return arr.astype(np.float32), {
        "input_file": str(path),
        "input_format": suffix,
        "input_dtype": src_dtype,
        "is_radiometrically_valid": is_radiometrically_valid,
        "image_shape": [int(arr.shape[0]), int(arr.shape[1])],
    }


def load_checkpoint_and_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[SARDespeckleUNet, dict[str, Any]]:
    """
    Load SARDespeckleUNet and validate mandatory training config stored in checkpoint.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "config" not in ckpt or not isinstance(ckpt["config"], dict):
        raise ValueError(
            f"Checkpoint '{path}' is missing a valid 'config' dictionary. "
            "Cannot infer input_domain, L, or whitening without guessing."
        )

    cfg = ckpt["config"]
    required_keys = ("input_domain", "L", "whitening", "base_channels", "depth")
    missing = [k for k in required_keys if k not in cfg]
    if missing:
        raise ValueError(
            f"Checkpoint '{path}' config is missing required keys {missing}. "
            "Provide a complete training checkpoint with input_domain, L, whitening, base_channels, depth."
        )

    if "model" not in ckpt:
        raise ValueError(f"Checkpoint '{path}' is missing 'model' state_dict.")

    model = SARDespeckleUNet(
        in_channels=1,
        base_channels=int(cfg["base_channels"]),
        depth=int(cfg["depth"]),
        input_domain=str(cfg["input_domain"]),
        blind_spot=bool(cfg.get("blind_spot", True)),
        upsample_mode=str(cfg.get("upsample_mode", "transpose")),
        residual=bool(cfg.get("residual", False)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def cosine_blend_window(tile_size: int, overlap: int) -> np.ndarray:
    """
    Build a 2-D separable raised-cosine partition-of-unity blending window.

    Inside the overlap margin [0, overlap), w(k) + w(overlap - 1 - k) = 1.0 exactly.
    """
    if overlap < 0 or overlap * 2 >= tile_size:
        raise ValueError(f"overlap ({overlap}) must satisfy 0 <= 2*overlap < tile_size ({tile_size}).")
    w1d = np.ones(tile_size, dtype=np.float32)
    if overlap > 0:
        t = (np.arange(overlap, dtype=np.float32) + 0.5) / float(overlap)
        ramp = 0.5 * (1.0 - np.cos(np.pi * t))
        w1d[:overlap] = ramp
        w1d[-overlap:] = ramp[::-1]
    return np.outer(w1d, w1d).astype(np.float32)


def reflect_pad_to_shape(arr: np.ndarray, pad_bottom: int, pad_right: int) -> np.ndarray:
    """
    Pad 2-D array on bottom/right by reflection only (never zero-padding),
    supporting arbitrary sizes including arrays smaller than the pad amount.
    """
    out = arr
    while pad_bottom > 0:
        step = min(pad_bottom, max(out.shape[0] - 1, 0))
        if step == 0:
            out = np.pad(out, ((0, pad_bottom), (0, 0)), mode="edge")
            break
        out = np.pad(out, ((0, step), (0, 0)), mode="reflect")
        pad_bottom -= step
    while pad_right > 0:
        step = min(pad_right, max(out.shape[1] - 1, 0))
        if step == 0:
            out = np.pad(out, ((0, 0), (0, pad_right)), mode="edge")
            break
        out = np.pad(out, ((0, 0), (0, step)), mode="reflect")
        pad_right -= step
    return out


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] + tile_size < length:
        starts.append(length - tile_size)
    return starts


def tiled_infer(
    model: torch.nn.Module,
    preproc_img: np.ndarray,
    device: torch.device,
    tile_size: int = 256,
    overlap: int = 32,
    border_pad: int = 32,
) -> np.ndarray:
    """
    Run model.eval() + torch.no_grad() over overlapping tiles with cosine blending.

    Applies reflection padding around all outer edges (eliminating Conv2d zero-pad
    border halos) and crops back to the exact input (H, W) shape.
    """
    H, W = preproc_img.shape
    stride = tile_size - overlap
    if stride <= 0:
        raise ValueError("tile_size must be strictly greater than overlap.")

    # Apply symmetric outer reflection padding so edge pixels never hit zero-padding
    bpad = max(0, min(border_pad, max(min(H, W) - 1, 0)))
    if bpad > 0:
        padded_in = np.pad(preproc_img, ((bpad, bpad), (bpad, bpad)), mode="reflect")
    else:
        padded_in = preproc_img

    Hp_in, Wp_in = padded_in.shape
    pad_h = max(tile_size - Hp_in, 0)
    pad_w = max(tile_size - Wp_in, 0)
    work = reflect_pad_to_shape(padded_in, pad_h, pad_w)
    Hp, Wp = work.shape

    row_starts = _tile_starts(Hp, tile_size, stride)
    col_starts = _tile_starts(Wp, tile_size, stride)
    win = cosine_blend_window(tile_size, overlap)

    acc = np.zeros((Hp, Wp), dtype=np.float64)
    w_sum = np.zeros((Hp, Wp), dtype=np.float64)

    model.eval()
    with torch.no_grad():
        for r0 in row_starts:
            for c0 in col_starts:
                tile = work[r0 : r0 + tile_size, c0 : c0 + tile_size]
                t_in = torch.from_numpy(tile[None, None, :, :].astype(np.float32)).to(device)
                pred_tile = model(t_in).squeeze().detach().cpu().numpy().astype(np.float64)
                acc[r0 : r0 + tile_size, c0 : c0 + tile_size] += pred_tile * win
                w_sum[r0 : r0 + tile_size, c0 : c0 + tile_size] += win

    merged = (acc / np.maximum(w_sum, 1e-12)).astype(np.float32)
    return merged[bpad : bpad + H, bpad : bpad + W]


def _save_db_preview_pair(
    noisy: np.ndarray,
    despeckled: np.ndarray,
    noisy_out: Path,
    desp_out: Path,
) -> tuple[float, float]:
    """Save 8-bit grayscale previews using shared 2nd-98th percentile dB scale of noisy."""
    noisy_db = 10.0 * np.log10(np.maximum(noisy, 1e-7))
    db_lo = float(np.percentile(noisy_db, 2))
    db_hi = float(np.percentile(noisy_db, 98))
    span = max(db_hi - db_lo, 1e-6)

    for arr, out_path in ((noisy, noisy_out), (despeckled, desp_out)):
        db = 10.0 * np.log10(np.maximum(arr, 1e-7))
        norm = np.clip((db - db_lo) / span, 0.0, 1.0)
        Image.fromarray((norm * 255.0).astype(np.uint8), mode="L").save(out_path)
    return db_lo, db_hi


def _save_ratio_preview(noisy: np.ndarray, despeckled: np.ndarray, out_path: Path) -> None:
    """Save diverging RdBu_r colormap preview of ratio I / R_hat centered at 1.0 with legend."""
    ratio = noisy / np.maximum(despeckled, 1e-7)
    norm = np.clip(ratio / 2.0, 0.0, 1.0)
    cmap = matplotlib.colormaps["RdBu_r"]
    rgba = cmap(norm)
    rgb = (rgba[:, :, :3] * 255.0).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")

    # Append a clean legend bar at the bottom centered at 1.0
    w, h = img.size
    bar_h = 44
    canvas = Image.new("RGB", (w, h + bar_h), (251, 247, 240))
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)

    grad_w = max(w - 32, 32)
    x0, y0, y1 = 16, h + 8, h + 20
    for dx in range(grad_w):
        t = dx / max(grad_w - 1, 1)
        c = tuple(int(v * 255.0) for v in cmap(t)[:3])
        draw.line([(x0 + dx, y0), (x0 + dx, y1)], fill=c)
    draw.rectangle([x0, y0, x0 + grad_w - 1, y1], outline=(24, 24, 27))
    draw.text((x0, y1 + 4), "0.0", fill=(24, 24, 27))
    draw.text((x0 + grad_w // 2 - 28, y1 + 4), "1.0 (ideal)", fill=(59, 28, 36))
    draw.text((x0 + grad_w - 20, y1 + 4), "2.0", fill=(24, 24, 27))
    canvas.save(out_path)


def run_inference(
    checkpoint_path: str | Path,
    input_path: str | Path,
    output_dir: str | Path,
    cli_L: int | None = None,
    band: int = 1,
    tile_size: int = 256,
    overlap: int = 32,
    roi: tuple[int, int, int, int] | None = None,
    clean_path: str | Path | None = None,
) -> dict[str, Any]:
    """End-to-end inference pipeline writing despeckled.npy, previews, and run_info.json."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    model, cfg = load_checkpoint_and_model(checkpoint_path, device)
    ckpt_L = int(cfg["L"])
    input_domain = str(cfg["input_domain"])
    whitening_cfg = bool(cfg["whitening"])

    if cli_L is not None and cli_L != ckpt_L:
        print(
            f"NOTE: --L {cli_L} differs from checkpoint config L={ckpt_L}; "
            f"using checkpoint L={ckpt_L} to match training preprocessing."
        )

    noisy, input_meta = load_sar_input(input_path, band=band)

    if whitening_cfg:
        whitening_note = (
            "Checkpoint has whitening=True, which applies to complex SLC inputs only; "
            "skipped for intensity input."
        )
        print(f"NOTE: {whitening_note}")
    else:
        whitening_note = "Checkpoint has whitening=False."

    preproc = preprocess_input(noisy, input_domain=input_domain, L=ckpt_L)
    # SARDespeckleUNet outputs positive intensity R_hat directly via Softplus()
    despeckled = tiled_infer(
        model, preproc, device=device, tile_size=tile_size, overlap=overlap
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "despeckled.npy", despeckled.astype(np.float32))
    db_lo, db_hi = _save_db_preview_pair(
        noisy, despeckled, out_dir / "noisy_preview.png", out_dir / "despeckled_preview.png"
    )
    _save_ratio_preview(noisy, despeckled, out_dir / "ratio_preview.png")

    r_stats = ratio_image_stats(noisy, despeckled)
    run_info: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "git_commit": _get_git_commit(),
        "config": cfg,
        **input_meta,
        "L": ckpt_L,
        "cli_L": cli_L,
        "whitening_applied": False,
        "whitening_note": whitening_note,
        "device": str(device),
        "tile_size": tile_size,
        "overlap": overlap,
        "preview_db_range": [db_lo, db_hi],
        "metrics": {
            "ratio_mean": r_stats["mean"],
            "ratio_std": r_stats["std"],
            "ratio_ENL": r_stats["ENL_ratio"],
            "EPI": edge_preservation_index(despeckled, noisy),
        },
    }

    if roi is not None:
        y0, y1, x0, x1 = roi
        H, W = noisy.shape
        if not (0 <= y0 < y1 <= H and 0 <= x0 < x1 <= W):
            raise ValueError(f"ROI {roi} out of bounds for image shape {(H, W)}.")
        n_roi = noisy[y0:y1, x0:x1]
        d_roi = despeckled[y0:y1, x0:x1]
        run_info["roi_metrics"] = {
            "roi_box": [y0, y1, x0, x1],
            "ENL_noisy": enl(n_roi),
            "ENL_despeckled": enl(d_roi),
            "radiometric_bias": radiometric_bias(d_roi, n_roi),
        }

    if clean_path is not None:
        clean_arr, _ = load_sar_input(clean_path, band=1)
        if clean_arr.shape != despeckled.shape:
            raise ValueError(
                f"Clean image shape {clean_arr.shape} != input shape {despeckled.shape}."
            )
        c_max = max(float(clean_arr.max()), 1e-8)
        run_info["clean_metrics"] = {
            "PSNR": psnr(clean_arr / c_max, np.clip(despeckled / c_max, 0, None), data_range=1.0),
            "SSIM": ssim(clean_arr / c_max, np.clip(despeckled / c_max, 0, None), data_range=1.0),
        }

    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    return run_info


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run trained SAR despeckling inference on a noisy image.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--L", type=int, default=None, help="Nominal looks (checkpoint config L is used).")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--band", type=int, default=1, help="1-indexed band for GeoTIFF input.")
    p.add_argument("--tile-size", type=int, default=256)
    p.add_argument("--overlap", type=int, default=32)
    p.add_argument("--roi", type=int, nargs=4, metavar=("Y0", "Y1", "X0", "X1"), default=None)
    p.add_argument("--clean", type=Path, default=None, help="Optional clean reference .npy for PSNR/SSIM.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    info = run_inference(
        checkpoint_path=args.checkpoint,
        input_path=args.input,
        output_dir=args.output_dir,
        cli_L=args.L,
        band=args.band,
        tile_size=args.tile_size,
        overlap=args.overlap,
        roi=tuple(args.roi) if args.roi is not None else None,
        clean_path=args.clean,
    )
    print(f"Inference complete. Saved outputs to {args.output_dir}")
    print(f"Ratio mean={info['metrics']['ratio_mean']:.4f}, ratio ENL={info['metrics']['ratio_ENL']:.2f}")


if __name__ == "__main__":
    main()
