"""
Spectral whitening for SLC SAR patches (Theorem 3).

Theorem 3 (Approximate independence after whitening):
    After dividing by √PSD, |Cov[S_w(x), S_w(x+Δx)]| → 0 as PSD estimate → true PSD.

Algorithm 1 (Spectral Whitening):
    1. Z = FFT2(z_complex)
    2. P = |Z|² (smooth with Gaussian for stability)
    3. W = 1 / √(P + ε)
    4. Z_w = Z · W
    5. I_w = |IFFT2(Z_w)|²

Algorithm 2 (Sub-pixel sampling for look pairs):
    Split SLC into 2×2 sub-pixel grid.
    Even/odd rows+cols → approximately independent looks.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter
from scipy.signal.windows import tukey

__all__ = [
    "spectral_whitening",
    "fit_speckle_filter",
    "whiten_with_speckle_filter",
    "sub_pixel_look_pair",
    "SpectralWhiteningModule",
]


def spectral_whitening(
    slc_patch: np.ndarray,
    eps: float = 1e-6,
    psd_smooth_sigma: float = 3.0,
) -> np.ndarray:
    """
    Whiten a complex SLC patch to decorrelate speckle (numpy, CPU).

    Args:
        slc_patch:        Complex64 array, shape (H, W).
        eps:              Regularisation constant to avoid division by zero.
        psd_smooth_sigma: Gaussian smoothing sigma for PSD estimation (Welch-like).

    Returns:
        intensity: Float32 whitened intensity image, shape (H, W).

    Notes:
        After whitening, neighbouring pixels have near-zero covariance
        (Theorem 3), satisfying the pixel-independence assumption of blind-spot
        training.
    """
    if slc_patch.ndim != 2:
        raise ValueError(f"Expected 2-D complex array, got shape {slc_patch.shape}")

    H, W = slc_patch.shape
    # Smooth 5% edge taper avoids periodic FFT wrap-around spikes at patch borders.
    win = np.outer(tukey(H, alpha=0.05), tukey(W, alpha=0.05)).astype(np.float32)
    Z = np.fft.fft2(slc_patch * win)
    P = np.abs(Z) ** 2

    # Smooth shifted PSD estimate with wrap-around boundary handling (periodic DFT).
    P_smooth = (
        np.fft.ifftshift(
            gaussian_filter(np.fft.fftshift(P), sigma=psd_smooth_sigma, mode="wrap")
        )
        + eps
    )

    W_filt = 1.0 / np.sqrt(P_smooth)
    Z_w = Z * W_filt
    z_w = np.fft.ifft2(Z_w)
    I_w = np.abs(z_w) ** 2
    return I_w.astype(np.float32)


def _doppler_center_shift(az_profile: np.ndarray, bh: int) -> int:
    ang = np.arange(bh, dtype=np.float64) * (2.0 * np.pi / bh)
    mu_ang = float(np.angle((az_profile * np.exp(1j * ang)).sum()))
    return int(round((mu_ang % (2.0 * np.pi)) / (2.0 * np.pi) * bh))


def _apply_block_filter(
    slc_patch: np.ndarray,
    W_base: np.ndarray,
    bh: int,
) -> np.ndarray:
    H, W = slc_patch.shape
    if W != W_base.shape[1] or H < bh:
        raise ValueError(
            f"SLC shape {slc_patch.shape} incompatible with filter shape {W_base.shape}."
        )
    step = max(bh // 2, 1)
    win = np.hanning(bh + 2)[1:-1][:, None].astype(np.float32)
    out = np.zeros_like(slc_patch, dtype=np.complex64)
    wsum = np.zeros((H, 1), dtype=np.float32)

    y_starts = list(range(0, H - bh + 1, step))
    if y_starts[-1] != H - bh:
        y_starts.append(H - bh)
    for y0 in y_starts:
        blk = slc_patch[y0 : y0 + bh, :]
        Z = np.fft.fft2(blk)
        az = (np.abs(Z) ** 2).mean(axis=1)
        shift = _doppler_center_shift(az, bh)
        zw = np.fft.ifft2(Z * np.roll(W_base, shift, axis=0))
        out[y0 : y0 + bh, :] += zw * win
        wsum[y0 : y0 + bh, :] += win
    out /= np.maximum(wsum, 1e-8)
    return (np.abs(out) ** 2).astype(np.float32)


def fit_speckle_filter(
    homogeneous_slc_patches: list[np.ndarray],
    block_height: int = 32,
    reg_frac: float = 0.005,
) -> np.ndarray:
    """
    Estimate a radiometrically calibrated whitening filter from homogeneous SLC ROIs.

    Averages Doppler-centered block power spectra across homogeneous patches so the
    filter captures only the SAR system speckle spectrum rather than scene structure.
    """
    if not homogeneous_slc_patches:
        raise ValueError("homogeneous_slc_patches must not be empty.")
    block_psds: list[np.ndarray] = []
    for z in homogeneous_slc_patches:
        if z.ndim != 2:
            raise ValueError(f"Expected 2-D complex array, got shape {z.shape}")
        zn = z / np.sqrt(float(np.mean(np.abs(z) ** 2)) + 1e-12)
        for y0 in range(0, z.shape[0] - block_height + 1, block_height):
            blk = zn[y0 : y0 + block_height, :]
            P = np.abs(np.fft.fft2(blk)) ** 2
            shift = _doppler_center_shift(P.mean(axis=1), block_height)
            block_psds.append(np.roll(P, -shift, axis=0))
    P_template = np.mean(block_psds, axis=0)
    Ps = np.fft.ifftshift(
        gaussian_filter(np.fft.fftshift(P_template), sigma=(1.0, 2.0), mode="wrap")
    )
    eps = reg_frac * float(np.median(Ps))
    W_base = 1.0 / np.sqrt(Ps + eps)
    ratios = [
        float(_apply_block_filter(z, W_base, block_height).mean() / (float(np.mean(np.abs(z) ** 2)) + 1e-12))
        for z in homogeneous_slc_patches
    ]
    W_base = W_base / np.sqrt(float(np.mean(ratios)) + 1e-12)
    return W_base.astype(np.float32)


def whiten_with_speckle_filter(
    slc_patch: np.ndarray,
    W_base: np.ndarray,
) -> np.ndarray:
    """
    Apply a pre-estimated homogeneous-ROI speckle whitening filter to an SLC patch.
    """
    if slc_patch.ndim != 2:
        raise ValueError(f"Expected 2-D complex array, got shape {slc_patch.shape}")
    return _apply_block_filter(slc_patch, W_base, bh=W_base.shape[0])


def sub_pixel_look_pair(
    slc_patch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate two approximately-independent intensity looks from a complex SLC patch
    using 2×2 sub-pixel interleaved sampling (Algorithm 2).

    Args:
        slc_patch: Complex64 array, shape (H, W).  H and W must be even.

    Returns:
        (I1, I2): Two float32 intensity arrays, each shape (H//2, W//2).

    Notes:
        Sub-sampled pixels are separated by 2× the original pixel spacing.
        For Sentinel-1 (IW SLC), correlation drops below 0.1 at 1 pixel
        separation in range; sub-sampling to 2 pixels effectively de-correlates.
    """
    if slc_patch.shape[0] % 2 != 0 or slc_patch.shape[1] % 2 != 0:
        raise ValueError("SLC patch dimensions must be even for 2×2 sub-sampling.")

    z00 = slc_patch[0::2, 0::2]   # even rows, even cols
    z01 = slc_patch[0::2, 1::2]   # even rows, odd cols

    I1 = np.abs(z00) ** 2
    I2 = np.abs(z01) ** 2
    return I1.astype(np.float32), I2.astype(np.float32)


def compute_autocorrelation_2d(
    patch: np.ndarray, max_lag: int = 20
) -> np.ndarray:
    """
    Compute normalised 2-D autocorrelation of an intensity patch.

    Used to verify Theorem 3: corr_after[Δ=1] should be near 0.

    Returns:
        autocorr: Float64 array, shape (2*max_lag+1, 2*max_lag+1).
                  Central element (max_lag, max_lag) = 1 by definition.
    """
    mu = patch.mean()
    centered = patch - mu
    var = float((centered ** 2).mean()) + 1e-12

    size = 2 * max_lag + 1
    autocorr = np.zeros((size, size), dtype=np.float64)
    for dy in range(-max_lag, max_lag + 1):
        for dx in range(-max_lag, max_lag + 1):
            shifted = np.roll(np.roll(centered, dy, axis=0), dx, axis=1)
            autocorr[dy + max_lag, dx + max_lag] = (centered * shifted).mean() / var
    return autocorr


class SpectralWhiteningModule(nn.Module):
    """
    Differentiable spectral whitening using torch.fft (batch, GPU-compatible).

    Args:
        eps:              Regularisation constant.
        psd_smooth_sigma: Unused in GPU path (smoothing via Gaussian is replaced
                          by average-pooling in frequency domain if needed).
    """

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, z_real: torch.Tensor, z_imag: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_real: Real part of SLC patch, shape (B, 1, H, W).
            z_imag: Imaginary part of SLC patch, shape (B, 1, H, W).

        Returns:
            I_whitened: Whitened intensity, shape (B, 1, H, W).
        """
        z = torch.complex(z_real, z_imag)                       # (B, 1, H, W)
        Z = torch.fft.fft2(z)
        P = Z.abs() ** 2 + self.eps
        W = 1.0 / P.sqrt()
        Z_w = Z * W
        z_w = torch.fft.ifft2(Z_w)
        I_w = z_w.abs() ** 2
        return I_w.real                                          # (B, 1, H, W)
