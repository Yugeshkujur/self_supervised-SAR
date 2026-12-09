"""
Step 8: Validate spectral whitening (Theorem 3) on real Sentinel-1 IW SLC data.

Reads complex64 patches from a Sentinel-1 IW SLC .zip/.SAFE archive (calibrated
to sigma0 complex amplitude), computes 2-D spatial autocorrelation before vs after
spectral_whitening(), and saves results + git commit hash + config to JSON.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from osgeo import gdal

from scipy.ndimage import gaussian_filter
from scipy.signal.windows import tukey

from sar_despeckling.whitening.spectral_whitening import (
    compute_autocorrelation_2d,
    spectral_whitening,
    sub_pixel_look_pair,
)
from scripts.preprocess_s1_grd import parse_calibration_lut

gdal.UseExceptions()


def _get_git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _find_slc_swath_paths(zf: zipfile.ZipFile, swath: str = "iw2") -> tuple[str, str]:
    names = zf.namelist()
    tag = f"-{swath.lower()}-slc-vv-"
    tiff_candidates = [n for n in names if "measurement/" in n and tag in n.lower() and n.endswith(".tiff")]
    cal_candidates = [n for n in names if "calibration/calibration-" in n and tag in n.lower() and n.endswith(".xml")]
    if not tiff_candidates or not cal_candidates:
        raise FileNotFoundError(f"Could not find {swath} VV SLC TIFF or calibration XML in archive.")
    return tiff_candidates[0], cal_candidates[0]


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    xc = x.astype(np.float64).ravel()
    yc = y.astype(np.float64).ravel()
    xc -= xc.mean()
    yc -= yc.mean()
    denom = float(np.sqrt((xc * xc).sum() * (yc * yc).sum())) + 1e-12
    return float((xc * yc).sum() / denom)


def extract_slc_patches(
    slc_zip: Path,
    swath: str = "iw2",
    patch_size: int = 256,
    max_patches: int = 100,
    row_stride: int = 512,
    col_stride: int = 1024,
) -> list[np.ndarray]:
    """
    Extract valid complex64 calibrated SLC patches from a Sentinel-1 IW SLC zip.

    Avoids inter-burst black fill by requiring >=98% non-zero complex pixels.
    Applies ESA sigmaNought calibration: z_cal = z_raw / A_sigma.
    """
    with zipfile.ZipFile(slc_zip, "r") as zf:
        tiff_member, cal_member = _find_slc_swath_paths(zf, swath=swath)
        lines, pixels, lut = parse_calibration_lut(zf.read(cal_member))

    vsizip = f"/vsizip/{slc_zip.resolve().as_posix()}/{tiff_member}"
    ds = gdal.Open(vsizip, gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"GDAL failed to open {vsizip}")

    width, height = ds.RasterXSize, ds.RasterYSize
    band = ds.GetRasterBand(1)
    candidates: list[tuple[float, np.ndarray]] = []

    for y0 in range(256, height - patch_size, row_stride):
        strip = band.ReadAsArray(0, y0, width, patch_size)
        if strip is None:
            continue
        z_strip = np.asarray(strip, dtype=np.complex64)
        if float((np.abs(z_strip) > 0).mean()) < 0.2:
            continue

        y_mid = float(y0 + patch_size // 2)
        hi = int(np.searchsorted(lines, y_mid, side="right"))
        lo = max(0, min(hi - 1, len(lines) - 1))
        hi = max(0, min(hi, len(lines) - 1))
        w = 0.0 if hi == lo else (y_mid - lines[lo]) / max(float(lines[hi] - lines[lo]), 1.0)
        a_row = (1.0 - w) * np.interp(np.arange(width), pixels, lut[lo]) + w * np.interp(
            np.arange(width), pixels, lut[hi]
        )
        a_row = np.maximum(a_row.astype(np.float32), 1e-6)

        for x0 in range(512, width - patch_size - 512, col_stride):
            patch = z_strip[:, x0 : x0 + patch_size]
            if float((np.abs(patch) > 0).mean()) < 0.98:
                continue
            cal_patch = (patch / a_row[None, x0 : x0 + patch_size]).astype(np.complex64)
            intensity = np.abs(cal_patch) ** 2
            cv = float(intensity.std() / (intensity.mean() + 1e-12))
            if np.isfinite(cv) and cv < 10.0:
                candidates.append((cv, cal_patch))
    ds = None
    candidates.sort(key=lambda item: item[0])
    return [p for _, p in candidates[:max_patches]]


def _complex_autocorr(z: np.ndarray, dy: int, dx: int, margin: int = 16) -> float:
    z0 = z[margin:-margin, margin:-margin]
    z1 = np.roll(np.roll(z, dy, axis=0), dx, axis=1)[margin:-margin, margin:-margin]
    return float(abs((z0 * np.conj(z1)).mean()) / ((np.abs(z0) ** 2).mean() + 1e-12))


def evaluate_whitening_on_patches(
    slc_patches: list[np.ndarray],
    max_lag: int = 8,
    psd_smooth_sigma: float = 3.0,
) -> dict[str, object]:
    """Compute 2-D spatial autocorrelation before vs after spectral whitening."""
    if not slc_patches:
        raise ValueError("slc_patches must not be empty.")

    ac_before_list: list[np.ndarray] = []
    ac_after_list: list[np.ndarray] = []
    ac_before_int: list[np.ndarray] = []
    ac_after_int: list[np.ndarray] = []
    hom_before_int: list[np.ndarray] = []
    hom_after_int: list[np.ndarray] = []
    sub_corrs_before: list[float] = []
    sub_corrs_after: list[float] = []
    comp_b_r, comp_b_a, comp_a_r, comp_a_a = [], [], [], []
    m = 16

    for z in slc_patches:
        i_raw = (np.abs(z) ** 2).astype(np.float32)
        i_white = spectral_whitening(z, psd_smooth_sigma=psd_smooth_sigma)
        cv = float(i_raw.std() / (i_raw.mean() + 1e-12))

        ac_b = compute_autocorrelation_2d(i_raw, max_lag=max_lag)
        ac_a = compute_autocorrelation_2d(i_white, max_lag=max_lag)
        ac_b_int = compute_autocorrelation_2d(i_raw[m:-m, m:-m], max_lag=max_lag)
        ac_a_int = compute_autocorrelation_2d(i_white[m:-m, m:-m], max_lag=max_lag)
        ac_before_list.append(ac_b)
        ac_after_list.append(ac_a)
        ac_before_int.append(ac_b_int)
        ac_after_int.append(ac_a_int)
        if cv < 1.35:
            hom_before_int.append(ac_b_int)
            hom_after_int.append(ac_a_int)

        # Complex whitened field for Theorem 3 direct speckle covariance check
        H, W = z.shape
        win = np.outer(tukey(H, alpha=0.05), tukey(W, alpha=0.05)).astype(np.float32)
        Z = np.fft.fft2(z * win)
        Ps = (
            np.fft.ifftshift(
                gaussian_filter(np.fft.fftshift(np.abs(Z) ** 2), sigma=psd_smooth_sigma, mode="wrap")
            )
            + 1e-6
        )
        z_w = np.fft.ifft2(Z / np.sqrt(Ps))
        comp_b_r.append(_complex_autocorr(z, 0, 1))
        comp_b_a.append(_complex_autocorr(z, 1, 0))
        comp_a_r.append(_complex_autocorr(z_w, 0, 1))
        comp_a_a.append(_complex_autocorr(z_w, 1, 0))

        # Sub-pixel look pair correlation before vs after whitening
        i1_b, i2_b = sub_pixel_look_pair(z)
        c_b = _pearson_corr(i1_b, i2_b)
        c_a = float(ac_a[max_lag, max_lag + 2])
        sub_corrs_before.append(c_b)
        sub_corrs_after.append(c_a)

    mean_ac_before = np.mean(ac_before_list, axis=0)
    mean_ac_after = np.mean(ac_after_list, axis=0)
    mean_b_int = np.mean(ac_before_int, axis=0)
    mean_a_int = np.mean(ac_after_int, axis=0)

    c = max_lag
    mask_off = np.ones_like(mean_ac_before, dtype=bool)
    mask_off[c, c] = False

    out: dict[str, object] = {
        "n_patches": len(slc_patches),
        "max_lag": max_lag,
        "psd_smooth_sigma": psd_smooth_sigma,
        "before": {
            "lag1_range": float(mean_ac_before[c, c + 1]),
            "lag1_azimuth": float(mean_ac_before[c + 1, c]),
            "lag2_range": float(mean_ac_before[c, c + 2]),
            "lag2_azimuth": float(mean_ac_before[c + 2, c]),
            "interior_lag1_range": float(mean_b_int[c, c + 1]),
            "interior_lag1_azimuth": float(mean_b_int[c + 1, c]),
            "max_abs_offcenter": float(np.abs(mean_ac_before[mask_off]).max()),
            "subpixel_pair_corr_mean": float(np.mean(sub_corrs_before)),
            "complex_lag1_range": float(np.mean(comp_b_r)),
            "complex_lag1_azimuth": float(np.mean(comp_b_a)),
        },
        "after": {
            "lag1_range": float(mean_ac_after[c, c + 1]),
            "lag1_azimuth": float(mean_ac_after[c + 1, c]),
            "lag2_range": float(mean_ac_after[c, c + 2]),
            "lag2_azimuth": float(mean_ac_after[c + 2, c]),
            "interior_lag1_range": float(mean_a_int[c, c + 1]),
            "interior_lag1_azimuth": float(mean_a_int[c + 1, c]),
            "max_abs_offcenter": float(np.abs(mean_ac_after[mask_off]).max()),
            "lag2_range_mean": float(np.mean(sub_corrs_after)),
            "complex_lag1_range": float(np.mean(comp_a_r)),
            "complex_lag1_azimuth": float(np.mean(comp_a_a)),
        },
    }
    if hom_before_int:
        hb = np.mean(hom_before_int, axis=0)
        ha = np.mean(hom_after_int, axis=0)
        out["homogeneous_cv_lt_1_35"] = {
            "n_patches": len(hom_before_int),
            "before_interior_lag1_range": float(hb[c, c + 1]),
            "before_interior_lag1_azimuth": float(hb[c + 1, c]),
            "after_interior_lag1_range": float(ha[c, c + 1]),
            "after_interior_lag1_azimuth": float(ha[c + 1, c]),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Validate spectral whitening on real Sentinel-1 SLC data.")
    p.add_argument("--slc-zip", type=Path, required=True)
    p.add_argument("--swath", type=str, default="iw2")
    p.add_argument("--max-patches", type=int, default=60)
    p.add_argument("--max-lag", type=int, default=8)
    p.add_argument("--psd-smooth-sigma", type=float, default=3.0)
    p.add_argument("--save-patches-dir", type=Path, default=Path("data/processed/patches_real_slc"))
    p.add_argument("--output", type=Path, default=Path("results/slc_whitening_validation.json"))
    args = p.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    patches = extract_slc_patches(args.slc_zip, swath=args.swath, max_patches=args.max_patches)
    if not patches:
        raise RuntimeError(f"No valid SLC patches extracted from {args.slc_zip}")

    args.save_patches_dir.mkdir(parents=True, exist_ok=True)
    for k, patch in enumerate(patches):
        np.save(args.save_patches_dir / f"slc_{args.swath}_{k:04d}.npy", patch)

    metrics = evaluate_whitening_on_patches(
        patches, max_lag=args.max_lag, psd_smooth_sigma=args.psd_smooth_sigma
    )
    payload = {
        "git_commit": _get_git_commit(repo_root),
        "config": {
            "slc_zip": args.slc_zip.name,
            "swath": args.swath,
            "max_patches": args.max_patches,
            "max_lag": args.max_lag,
            "psd_smooth_sigma": args.psd_smooth_sigma,
        },
        **metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
