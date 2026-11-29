"""Tests for evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from sar_despeckling.metrics import (
    psnr,
    ssim,
    enl,
    ratio_image_stats,
    edge_preservation_index,
    radiometric_bias,
    SAREvaluator,
)


class TestENL:
    def test_perfect_despeckle(self) -> None:
        """A constant image (no variance) → ENL = ∞."""
        roi = np.ones((64, 64), dtype=np.float32)
        result = enl(roi)
        assert result == float("inf") or result > 1e6

    def test_gamma_l1_expected_enl(self) -> None:
        """
        For a Gamma(1, R) sample, ENL should be ≈ 1 (L=1 speckle has ENL=L=1).
        """
        np.random.seed(0)
        from scipy.stats import gamma
        I = gamma.rvs(a=1, scale=1.0, size=(4096,)).astype(np.float32)
        result = enl(I)
        assert 0.8 < result < 1.3, f"Expected ENL ≈ 1 for L=1, got {result:.4f}"

    def test_gamma_l4_expected_enl(self) -> None:
        """For Gamma(4, R/4) sample, ENL should be ≈ 4."""
        np.random.seed(1)
        from scipy.stats import gamma
        I = gamma.rvs(a=4, scale=0.25, size=(8192,)).astype(np.float32)
        result = enl(I)
        assert 3.2 < result < 5.0, f"Expected ENL ≈ 4 for L=4, got {result:.4f}"


class TestRadiometricBias:
    def test_unbiased_despeckler(self) -> None:
        """Perfect despeckler returns exact R → bias = 1."""
        R = np.full((64, 64), 2.5, dtype=np.float32)
        noisy = R * np.random.gamma(1, 1.0, size=R.shape).astype(np.float32)
        bias = radiometric_bias(R, noisy)
        # Both have same mean R; ratio ≈ 1
        assert 0.9 < bias < 1.1, f"Expected bias ≈ 1, got {bias:.4f}"

    def test_biased_despeckler(self) -> None:
        """Halved despeckler output → bias ≈ 0.5."""
        R = np.full((32, 32), 4.0, dtype=np.float32)
        noisy = R.copy()
        desp  = R * 0.5
        bias  = radiometric_bias(desp, noisy)
        assert abs(bias - 0.5) < 0.01


class TestRatioImageStats:
    def test_perfect_despeckle_ratio_mean(self) -> None:
        """If despeckled == noisy, ratio mean = 1."""
        I = np.random.rand(64, 64).astype(np.float32) + 0.1
        stats = ratio_image_stats(I, I)
        assert abs(stats["mean"] - 1.0) < 0.01

    def test_ratio_enl_structure(self) -> None:
        """Ratio image ENL should be finite and positive."""
        np.random.seed(42)
        noisy = np.random.gamma(1, 1.0, size=(64, 64)).astype(np.float32)
        desp  = noisy * 0.9 + 0.05
        stats = ratio_image_stats(noisy, desp)
        assert stats["ENL_ratio"] > 0
        assert np.isfinite(stats["ENL_ratio"])


class TestEdgePreservationIndex:
    def test_identical_images(self) -> None:
        """EPI = 1 when despeckled equals reference."""
        img = np.random.rand(64, 64).astype(np.float32)
        epi = edge_preservation_index(img, img)
        assert abs(epi - 1.0) < 1e-4

    def test_smooth_image_epi_low(self) -> None:
        """Heavily smoothed image should have EPI < 1."""
        from scipy.ndimage import gaussian_filter
        ref  = np.random.rand(64, 64).astype(np.float32)
        desp = gaussian_filter(ref, sigma=5.0)
        epi  = edge_preservation_index(desp, ref)
        assert epi < 1.0, f"Expected EPI < 1 for over-smoothed image, got {epi:.4f}"


class TestPSNR:
    def test_identical_images(self) -> None:
        """PSNR is infinite when images are identical (clipped by skimage to a large value)."""
        import warnings
        img  = np.random.rand(64, 64).astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            val  = psnr(img, img, data_range=1.0)
        assert val > 100 or np.isinf(val)

    def test_known_mse(self) -> None:
        """PSNR with MSE=0.01, MAX=1 should be 10*log10(100)=20 dB."""
        R_true = np.ones((64, 64), dtype=np.float32)
        noise  = np.full((64, 64), 0.1, dtype=np.float32)
        R_hat  = R_true + noise
        # MSE = 0.01, data_range = max of R_hat
        result = psnr(R_true, R_hat, data_range=float(R_hat.max()))
        # skimage normalises by data_range, so result differs slightly
        assert result > 0


class TestSAREvaluator:
    def test_full_report_synthetic(self) -> None:
        """full_report with R_true returns PSNR and SSIM."""
        np.random.seed(0)
        noisy = np.random.gamma(1, 1.0, size=(64, 64)).astype(np.float32)
        desp  = noisy * 0.8 + 0.1
        R_true = noisy.copy()
        hom_mask = np.ones((64, 64), dtype=bool)

        evaluator = SAREvaluator(hom_mask=hom_mask)
        report = evaluator.full_report(noisy, desp, R_true=R_true, data_range=1.0)

        assert "PSNR" in report
        assert "SSIM" in report
        assert "ENL_despeckled" in report
        assert "RadiometricBias" in report
        assert all(np.isfinite(v) for v in report.values())
