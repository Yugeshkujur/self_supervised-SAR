"""
Synthetic speckle generation for controlled PSNR/SSIM evaluation.

All generators follow the Gamma speckle model:
    I = R · S,    S ~ Gamma(L, 1/L)

For correlated speckle, S is convolved with a Gaussian proxy for the
Sentinel-1 PSF before forming the intensity image.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import gamma as _gamma_dist

__all__ = [
    "add_speckle",
    "generate_paired_looks",
    "add_correlated_speckle",
    "make_gaussian_psf",
    "log_speckle_bias",
    "log_speckle_variance",
]


def log_speckle_bias(L: int | float) -> float:
    """
    Return ψ(L) − log L, the digamma bias of log-speckle.

    Always negative for L ≥ 1. Used for input normalisation
    and bias-corrected MSE target shifting.
    """
    from scipy.special import digamma
    return float(digamma(L) - np.log(L))


def log_speckle_variance(L: int | float) -> float:
    """Return ψ₁(L), the trigamma variance of log-speckle."""
    from scipy.special import polygamma
    return float(polygamma(1, L))


def add_speckle(R: np.ndarray, L: int = 1) -> np.ndarray:
    """
    Add multiplicative Gamma speckle to clean reflectivity map R.

    Args:
        R: Clean reflectivity, shape (H, W), positive float32.
        L: Number of looks (1 for SLC, >1 for GRD).

    Returns:
        I: Noisy intensity I = R · S, same shape and dtype as R.
    """
    S = _gamma_dist.rvs(a=L, scale=1.0 / L, size=R.shape).astype(np.float32)
    return (R * S).astype(np.float32)


def generate_paired_looks(
    R: np.ndarray, L: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate two independent noisy observations of the same scene.

    Used for Noise2Noise / bias-corrected MSE training.

    Args:
        R: Clean reflectivity map, shape (H, W).
        L: Number of looks.

    Returns:
        (I1, I2): Two independent intensity draws, each shape (H, W).
    """
    return add_speckle(R, L), add_speckle(R, L)


def make_gaussian_psf(
    sigma_az: float = 1.5,
    sigma_rg: float = 1.5,
    size: int = 7,
) -> np.ndarray:
    """
    Create a 2-D Gaussian PSF as a proxy for Sentinel-1 azimuth weighting.

    Args:
        sigma_az: Azimuth Gaussian std (pixels).
        sigma_rg: Range Gaussian std (pixels).
        size:     Kernel size (must be odd).

    Returns:
        psf: Float32 array of shape (size, size), normalised to sum 1.
    """
    half = size // 2
    y = np.arange(-half, half + 1, dtype=np.float32)
    x = np.arange(-half, half + 1, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    psf = np.exp(-(xx ** 2 / (2 * sigma_rg ** 2) + yy ** 2 / (2 * sigma_az ** 2)))
    psf /= psf.sum()
    return psf


def add_correlated_speckle(
    R: np.ndarray,
    L: int = 1,
    psf: np.ndarray | None = None,
) -> np.ndarray:
    """
    Add speckle correlated according to the system PSF.

    Args:
        R:   Clean reflectivity, shape (H, W).
        L:   Number of looks.
        psf: 2-D PSF kernel. Defaults to a 7×7 Gaussian (sigma=1.5 px).

    Returns:
        I: Correlated noisy intensity, same shape as R.

    Notes:
        Renormalises S_corr to preserve mean = 1 (mean-preserving speckle).
    """
    if psf is None:
        psf = make_gaussian_psf()

    S_white = _gamma_dist.rvs(a=L, scale=1.0 / L, size=R.shape).astype(np.float32)
    S_corr  = fftconvolve(S_white, psf, mode="same")
    # Renormalise to preserve E[S_corr] = 1
    mean_s = float(S_corr.mean())
    if mean_s > 1e-8:
        S_corr /= mean_s
    return (R * S_corr).astype(np.float32)
