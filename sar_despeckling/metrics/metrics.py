"""
Evaluation metrics for SAR despeckling.

Synthetic metrics (require clean ground truth R):
    psnr  — Peak Signal-to-Noise Ratio
    ssim  — Structural Similarity Index

No-reference metrics (real SAR data):
    enl                   — Equivalent Number of Looks
    ratio_image_stats     — Statistics of I_noisy / I_despeckled
    edge_preservation_index (EPI) — Gradient ratio
    radiometric_bias      — E[R̂] / R

All formulae from algorithms_and_formula.md §7.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import sobel
from skimage.metrics import (
    peak_signal_noise_ratio as _skimage_psnr,
    structural_similarity as _skimage_ssim,
)

__all__ = [
    "psnr",
    "ssim",
    "enl",
    "ratio_image_stats",
    "edge_preservation_index",
    "radiometric_bias",
    "SAREvaluator",
]


# ---------------------------------------------------------------------------
# Synthetic metrics (need ground truth)
# ---------------------------------------------------------------------------

def psnr(R_true: np.ndarray, R_hat: np.ndarray, data_range: float = 1.0) -> float:
    """
    PSNR between true reflectivity R and despeckled estimate R̂.

    Formula: 10 · log₁₀(MAX² / MSE)

    Args:
        R_true:     Clean reference image (ground truth reflectivity R).
        R_hat:      Despeckled estimate R̂.
        data_range: Maximum value of R (1.0 if normalised to [0, 1]).

    Returns:
        PSNR in dB (higher = better).
    """
    return float(_skimage_psnr(R_true, R_hat, data_range=data_range))


def ssim(R_true: np.ndarray, R_hat: np.ndarray, data_range: float = 1.0) -> float:
    """
    Structural Similarity Index (SSIM).

    Args:
        R_true:     Clean reference image.
        R_hat:      Despeckled estimate.
        data_range: Value range (1.0 for [0, 1] normalised images).

    Returns:
        SSIM in [−1, 1] (1.0 = perfect).
    """
    return float(_skimage_ssim(R_true, R_hat, data_range=data_range))


# ---------------------------------------------------------------------------
# No-reference metrics
# ---------------------------------------------------------------------------

def enl(roi: np.ndarray) -> float:
    """
    Equivalent Number of Looks from a homogeneous region.

    Formula: ENL = μ² / σ²

    Args:
        roi: 1-D or 2-D float array from a homogeneous region.

    Returns:
        ENL (higher = more speckle suppressed).

    Notes:
        Theoretical maximum for L-look SAR is ENL = L.
        A good despeckler should give ENL >> L on a homogeneous ROI.
    """
    mu = float(roi.mean())
    var = float(roi.var())
    if var < 1e-12:
        return float("inf")
    return mu ** 2 / var


def ratio_image_stats(
    noisy: np.ndarray, despeckled: np.ndarray
) -> dict[str, float]:
    """
    Statistics of the ratio image ρ = I_noisy / I_despeckled.

    Should satisfy:
        mean(ρ) ≈ 1  (no radiometric bias)
        ENL(ρ) ≈ 1   (no spatial structure introduced by despeckler)

    Args:
        noisy:       Original noisy intensity image.
        despeckled:  Despeckled output.

    Returns:
        dict with keys: mean, std, ENL_ratio.
    """
    ratio = noisy / (despeckled + 1e-8)
    return {
        "mean":      float(ratio.mean()),
        "std":       float(ratio.std()),
        "ENL_ratio": enl(ratio),
    }


def edge_preservation_index(
    despeckled: np.ndarray,
    reference: np.ndarray,
) -> float:
    """
    Edge Preservation Index (EPI).

    Formula: EPI = Σ|∇R̂| / Σ|∇R|

    Values close to 1 → good edge preservation.
    Values < 1 → over-smoothing.

    Args:
        despeckled: Despeckled output R̂.
        reference:  Reference image (clean R or noisy I — consistent across methods).

    Returns:
        EPI (float, ideally ≈ 1).
    """
    def _grad_mag(img: np.ndarray) -> np.ndarray:
        gx = sobel(img, axis=1)
        gy = sobel(img, axis=0)
        return np.sqrt(gx ** 2 + gy ** 2)

    return float(
        _grad_mag(despeckled).sum() / (_grad_mag(reference).sum() + 1e-8)
    )


def radiometric_bias(
    despeckled_roi: np.ndarray,
    noisy_roi: np.ndarray,
) -> float:
    """
    Radiometric bias: E[R̂] / R.

    For a homogeneous region, E[I] = R (true reflectivity),
    so noisy_roi.mean() is an unbiased estimate of R.

    Target: |bias − 1| < 0.05  (NFR-3 in prd.md).

    Args:
        despeckled_roi: Despeckled pixels from homogeneous region.
        noisy_roi:      Original noisy pixels from same region.

    Returns:
        Bias ratio (ideally ≈ 1.0).
    """
    return float(despeckled_roi.mean()) / (float(noisy_roi.mean()) + 1e-8)


# ---------------------------------------------------------------------------
# Convenience evaluator class
# ---------------------------------------------------------------------------

class SAREvaluator:
    """
    Full evaluation report for a single test scene.

    Usage:
        evaluator = SAREvaluator(hom_mask=water_mask, ref_image=noisy)
        report = evaluator.full_report(noisy, despeckled)
    """

    def __init__(
        self,
        hom_mask: np.ndarray | None = None,
        ref_image: np.ndarray | None = None,
    ) -> None:
        """
        Args:
            hom_mask:  Boolean mask selecting homogeneous pixels (for ENL / bias).
            ref_image: Reference image for EPI (usually the noisy input).
        """
        self.hom_mask  = hom_mask
        self.ref_image = ref_image

    def full_report(
        self,
        noisy: np.ndarray,
        despeckled: np.ndarray,
        R_true: np.ndarray | None = None,
        data_range: float = 1.0,
    ) -> dict[str, float]:
        """
        Compute all metrics and return as a dict.

        Args:
            noisy:       Noisy input image.
            despeckled:  Model output.
            R_true:      Clean ground truth (synthetic only). If provided,
                         PSNR and SSIM are also computed.
            data_range:  For PSNR / SSIM.

        Returns:
            Dictionary of metric names → values.
        """
        report: dict[str, float] = {}

        # Synthetic metrics
        if R_true is not None:
            report["PSNR"]  = psnr(R_true, despeckled, data_range)
            report["SSIM"]  = ssim(R_true, despeckled, data_range)

        # No-reference metrics
        ref = self.ref_image if self.ref_image is not None else noisy
        report["EPI"] = edge_preservation_index(despeckled, ref)

        ratio_stats = ratio_image_stats(noisy, despeckled)
        report.update(ratio_stats)

        if self.hom_mask is not None:
            hom_noisy = noisy[self.hom_mask]
            hom_desp  = despeckled[self.hom_mask]
            report["ENL_noisy"]    = enl(hom_noisy)
            report["ENL_despeckled"] = enl(hom_desp)
            report["RadiometricBias"] = radiometric_bias(hom_desp, hom_noisy)

        return report
