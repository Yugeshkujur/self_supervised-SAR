"""
Patch extraction utility for Sentinel-1 GeoTIFF images.

Extracts overlapping 256×256 patches with 128-pixel stride,
filtering out patches with too many NaN or zero pixels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

__all__ = ["extract_patches", "save_patches", "load_s1_patch", "load_s2_rgb"]

PATCH_SIZE = 256
STRIDE     = 128
MIN_VALID  = 0.95   # minimum fraction of finite, non-zero pixels per patch


def extract_patches(
    image: np.ndarray,
    patch_size: int = PATCH_SIZE,
    stride: int = STRIDE,
    min_valid: float = MIN_VALID,
) -> list[np.ndarray]:
    """
    Extract overlapping patches from a 2-D image.

    Args:
        image:      Float32 array, shape (H, W).
        patch_size: Patch side length in pixels.
        stride:     Stride between adjacent patches.
        min_valid:  Minimum fraction of finite and positive pixels to accept patch.

    Returns:
        List of float32 patches, each shape (patch_size, patch_size).
    """
    if image.ndim != 2:
        raise ValueError(f"Expected 2-D image, got shape {image.shape}")

    H, W = image.shape
    patches: list[np.ndarray] = []
    for i in range(0, H - patch_size + 1, stride):
        for j in range(0, W - patch_size + 1, stride):
            patch = image[i : i + patch_size, j : j + patch_size]
            valid_frac = float(np.isfinite(patch).mean() * (patch > 0).mean())
            if valid_frac >= min_valid:
                patches.append(patch.astype(np.float32))
    return patches


def save_patches(
    patches: list[np.ndarray],
    out_dir: str | Path,
    prefix: str = "patch",
    start_idx: int = 0,
) -> None:
    """
    Save extracted patches as .npy files.

    Args:
        patches:   List of float32 patch arrays.
        out_dir:   Output directory (created if it does not exist).
        prefix:    Filename prefix.
        start_idx: Starting index for file numbering.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for k, patch in enumerate(patches):
        fname = out_path / f"{prefix}_{start_idx + k:06d}.npy"
        np.save(fname, patch)


def load_s1_patch(path: str | Path) -> np.ndarray:
    """
    Load a Sentinel-1 SAR patch from a GeoTIFF file.

    Returns the VV polarisation as a linear intensity float32 array.
    Assumes GRD data already calibrated to sigma0 (linear scale).

    Args:
        path: Path to .tif or .tiff file.

    Returns:
        vv: Float32 array, shape (H, W), linear intensity.
    """
    with rasterio.open(path) as src:
        vv = src.read(1).astype(np.float32)
    # If stored in dB, convert to linear:
    # Heuristic: if most values are negative, assume dB
    if float(vv[np.isfinite(vv)].mean()) < 0:
        vv = 10.0 ** (vv / 10.0)
    return vv


def load_s2_rgb(path: str | Path) -> np.ndarray:
    """
    Load Sentinel-2 RGB bands from a GeoTIFF patch.

    Bands 4, 3, 2 (R, G, B in Sentinel-2 ordering, 1-indexed).
    Returns float32 in [0, 1] after normalisation to 10000 (surface reflectance).

    Args:
        path: Path to Sentinel-2 .tif file (13-band or at least 4 bands).

    Returns:
        rgb: Float32 array, shape (3, H, W), values in [0, 1].
    """
    with rasterio.open(path) as src:
        r = src.read(4).astype(np.float32)
        g = src.read(3).astype(np.float32)
        b = src.read(2).astype(np.float32)
    rgb = np.stack([r, g, b], axis=0) / 10000.0
    return np.clip(rgb, 0.0, 1.0)
