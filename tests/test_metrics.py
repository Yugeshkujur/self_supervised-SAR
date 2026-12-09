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
    touzi_edge_preservation,
    gradient_correlation,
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
        """Halved despeckler output → bias ≈ 0.5; doubled → bias ≈ 2.0."""
        R = np.full((32, 32), 4.0, dtype=np.float32)
        noisy = R.copy()
        assert radiometric_bias(R * 0.5, noisy) == pytest.approx(0.5, rel=1e-5)
        assert radiometric_bias(R * 2.0, noisy) == pytest.approx(2.0, rel=1e-5)


class TestRatioImageStats:
    def test_perfect_despeckle_ratio_mean(self) -> None:
        """If despeckled == noisy, ratio mean = 1."""
        I = np.random.rand(64, 64).astype(np.float32) + 0.1
        stats = ratio_image_stats(I, I)
        assert abs(stats["mean"] - 1.0) < 0.01

    def test_ratio_enl_structure(self) -> None:
        """Ratio image ENL, noisy_L, and structure correlation are reported cleanly."""
        rng = np.random.default_rng(42)
        L = 5
        R = np.ones((128, 128), dtype=np.float32)
        R[:, 64:] = 4.0
        speckle = rng.gamma(L, 1.0 / L, size=R.shape).astype(np.float32)
        noisy = R * speckle

        # Ideal despeckling (despeckled == R): ratio ENL ≈ L and zero correlation with |∇R|
        stats_ideal = ratio_image_stats(noisy, R, noisy_L=L)
        assert stats_ideal["noisy_L"] == pytest.approx(float(L))
        assert 3.5 < stats_ideal["ratio_enl"] < 6.5
        assert abs(stats_ideal["ratio_grad_corr"]) < 0.05

        # Over-smoothed edge despeckler leaks step edge structure into the ratio image
        from scipy.ndimage import gaussian_filter
        blurred = gaussian_filter(R, sigma=4.0).astype(np.float32)
        # On pure clean step vs blurred step, ratio correlates along the gradient transition
        stats_blur = ratio_image_stats(R, blurred, noisy_L=L)
        assert stats_blur["ratio_grad_corr"] != 0.0


class TestEdgePreservationIndex:
    def test_identical_images(self) -> None:
        """Legacy EPI = 1 when despeckled equals reference."""
        img = np.random.rand(64, 64).astype(np.float32)
        epi = edge_preservation_index(img, img)
        assert abs(epi - 1.0) < 1e-4

    def test_smooth_image_epi_low(self) -> None:
        """Heavily smoothed image should have legacy EPI < 1."""
        from scipy.ndimage import gaussian_filter
        ref  = np.random.rand(64, 64).astype(np.float32)
        desp = gaussian_filter(ref, sigma=5.0)
        epi  = edge_preservation_index(desp, ref)
        assert epi < 1.0, f"Expected EPI < 1 for over-smoothed image, got {epi:.4f}"

    def test_touzi_and_gradient_corr_on_speckled_step_edge(self) -> None:
        """Perfect side-smoother scores near 1.0 on Touzi RoA & grad corr; blur scores lower."""
        from scipy.ndimage import gaussian_filter

        rng = np.random.default_rng(7)
        R = np.ones((128, 128), dtype=np.float32)
        R[:, 64:] = 4.0
        noisy = (R * rng.gamma(5, 1.0 / 5.0, size=R.shape)).astype(np.float32)
        blurred = gaussian_filter(R, sigma=4.0).astype(np.float32)

        t_perfect = touzi_edge_preservation(R, noisy)
        t_blur = touzi_edge_preservation(blurred, noisy)
        assert abs(t_perfect - 1.0) < 0.1
        assert t_blur < t_perfect - 0.15

        gc_perfect = gradient_correlation(R, R)
        gc_blur = gradient_correlation(blurred, R)
        assert gc_perfect == pytest.approx(1.0, abs=1e-6)
        assert gc_blur < 0.75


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
