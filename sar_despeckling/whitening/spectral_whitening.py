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

__all__ = ["spectral_whitening", "sub_pixel_look_pair", "SpectralWhiteningModule"]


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

    Z = np.fft.fft2(slc_patch)
    P = np.abs(Z) ** 2

    # Smooth PSD estimate (reduces noise in the whitening filter)
    P_smooth = gaussian_filter(P, sigma=psd_smooth_sigma) + eps

    W = 1.0 / np.sqrt(P_smooth)
    Z_w = Z * W
    z_w = np.fft.ifft2(Z_w)
    I_w = np.abs(z_w) ** 2
    return I_w.astype(np.float32)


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
