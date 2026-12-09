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
from scipy.ndimage import sobel, uniform_filter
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
    "touzi_edge_preservation",
    "gradient_correlation",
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


def _grad_mag(img: np.ndarray) -> np.ndarray:
    gx = sobel(img.astype(np.float64), axis=1)
    gy = sobel(img.astype(np.float64), axis=0)
    return np.hypot(gx, gy)


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = a.astype(np.float64).ravel()
    y = b.astype(np.float64).ravel()
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.sqrt((xc * xc).sum() * (yc * yc).sum()))
    if denom < 1e-12:
        return 0.0
    return float((xc * yc).sum() / denom)


def ratio_image_stats(
    noisy: np.ndarray,
    despeckled: np.ndarray,
    noisy_L: int | float | None = 1,
) -> dict[str, float]:
    """
    Statistics of the ratio image ρ = I_noisy / I_despeckled.

    For multiplicative L-look speckle S ~ Gamma(L, 1/L) with E[S] = 1 and
    Var[S] = 1 / L, an ideal despeckler (R̂ = R) produces ρ = S so that:
        mean(ρ)   ≈ 1
        ENL(ρ)    = μ_ρ² / σ_ρ² ≈ L   (the noisy input's number of looks)
        corr(ρ, |∇R̂|) ≈ 0             (no removed structural edges in ratio)

    Args:
        noisy:       Original noisy intensity image.
        despeckled:  Despeckled output.
        noisy_L:     Nominal number of looks L of the noisy input.

    Returns:
        dict with keys: mean, std, ratio_enl, ENL_ratio, noisy_L, ratio_grad_corr.
    """
    ratio = noisy.astype(np.float64) / (despeckled.astype(np.float64) + 1e-8)
    ratio_enl = enl(ratio)
    grad_desp = _grad_mag(despeckled)
    out = {
        "mean":            float(ratio.mean()),
        "std":             float(ratio.std()),
        "ratio_enl":       ratio_enl,
        "ENL_ratio":       ratio_enl,
        "ratio_grad_corr": _pearson_corr(ratio, grad_desp),
    }
    if noisy_L is not None:
        out["noisy_L"] = float(noisy_L)
    return out


def edge_preservation_index(
    despeckled: np.ndarray,
    reference: np.ndarray,
) -> float:
    """
    Legacy gradient-ratio EPI: Σ|∇R̂| / Σ|∇R| (retained only as ``grad_ratio_legacy``).
    Note: when ``reference`` is noisy intensity, speckle gradients dominate the denominator.
    """
    return float(
        _grad_mag(despeckled).sum() / (_grad_mag(reference).sum() + 1e-8)
    )


def _touzi_roa_map(img: np.ndarray, half_width: int = 5, gap: int = 1) -> np.ndarray:
    """Directional Ratio-of-Averages contrast map r(y,x) ∈ [0, 1)."""
    arr = np.maximum(img.astype(np.float64), 1e-12)
    h, w = arr.shape
    pad = half_width + gap
    padded = np.pad(arr, pad, mode="reflect")
    bw = half_width
    bh = 2 * half_width + 1
    off = bw // 2 + gap

    mx = uniform_filter(padded, size=(bh, bw), mode="nearest")
    mu_l = mx[pad : pad + h, pad - off : pad - off + w]
    mu_r = mx[pad : pad + h, pad + off : pad + off + w]

    my = uniform_filter(padded, size=(bw, bh), mode="nearest")
    mu_u = my[pad - off : pad - off + h, pad : pad + w]
    mu_d = my[pad + off : pad + off + h, pad : pad + w]

    r_x = 1.0 - np.minimum(mu_l / mu_r, mu_r / mu_l)
    r_y = 1.0 - np.minimum(mu_u / mu_d, mu_d / mu_u)
    return np.maximum(r_x, r_y)


def touzi_edge_preservation(
    despeckled: np.ndarray,
    noisy: np.ndarray,
    half_width: int = 5,
    gap: int = 1,
    edge_percentile: float = 95.0,
) -> float:
    """
    Touzi Ratio-of-Averages (RoA) edge preservation on real SAR edge ROIs.

    Derivation:
        At each pixel (y, x) and orientation θ ∈ {horizontal, vertical}, place two
        non-overlapping rectangular half-windows W_+^θ and W_-^θ of size
        (2k+1) × k separated by a 2·gap-pixel guard band (where k = ``half_width``):
            μ̂_+^θ(I) = mean_{W_+^θ}(I),    μ̂_-^θ(I) = mean_{W_-^θ}(I).
        Under multiplicative speckle I = R·S (E[S] = 1), averaging suppresses
        speckle variance by |W|, so the Touzi normalised contrast
            r(I) = max_θ (1 - min(μ̂_+^θ / μ̂_-^θ, μ̂_-^θ / μ̂_+^θ)) ∈ [0, 1)
        is invariant to multiplicative scale and converges to 1 - min(R_1/R_2, R_2/R_1)
        at true step edges. Restricting to edge pixels Ω_edge = {r(I) ≥ Q_p(r(I))},
            Touzi-EPI = mean_{Ω_edge}[r(R̂)] / mean_{Ω_edge}[r(I)]
        equals ≈ 1.0 for an ideal edge-preserving smoother and drops < 1 under blur.
    """
    r_noisy = _touzi_roa_map(noisy, half_width=half_width, gap=gap)
    r_desp = _touzi_roa_map(despeckled, half_width=half_width, gap=gap)
    mask = r_noisy >= np.percentile(r_noisy, edge_percentile)
    denom = float(r_noisy[mask].mean())
    if denom < 1e-12:
        return 0.0
    return float(r_desp[mask].mean() / denom)


def gradient_correlation(
    despeckled: np.ndarray,
    clean_ref: np.ndarray,
) -> float:
    """
    Gradient magnitude Pearson correlation against clean ground truth (synthetic SAR).

    Derivation:
        Compute Sobel gradient magnitudes g_{R̂} = |∇R̂| and g_R = |∇R| where
        |∇X| = sqrt((∂_x X)^2 + (∂_y X)^2). The normalised correlation
            ρ_∇ = sum[(g_{R̂} - ḡ_{R̂})(g_R - ḡ_R)] /
                  sqrt(sum(g_{R̂} - ḡ_{R̂})^2 · sum(g_R - ḡ_R)^2)
        equals 1.0 when edge locations and relative sharpnesses match R exactly,
        and decreases toward 0 under edge blurring or misplaced spurious gradients.
    """
    return _pearson_corr(_grad_mag(despeckled), _grad_mag(clean_ref))


def radiometric_bias(
    despeckled_roi: np.ndarray,
    noisy_roi: np.ndarray,
) -> float:
    """
    Radiometric bias: mean(despeckled_roi) / mean(reference_roi).

    - Real SAR (no clean reference): pass homogeneous ROI pixels for both
      ``despeckled_roi`` and ``noisy_roi`` (since E[I] = R on a homogeneous ROI).
    - Synthetic SAR: pass ``R_hat`` and clean ``R`` (mean(R_hat) / mean(R)).

    Target: |bias − 1| < 0.05  (NFR-3 in prd.md).

    Args:
        despeckled_roi: Despeckled pixels from homogeneous region (or R_hat).
        noisy_roi:      Noisy pixels from same homogeneous region (or clean R).

    Returns:
        Bias ratio (ideally = 1.0).
    """
    return float(despeckled_roi.mean()) / max(float(noisy_roi.mean()), 1e-12)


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
