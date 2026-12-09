"""Tests for spectral whitening and sub-pixel sampling."""

from __future__ import annotations

import numpy as np
import pytest

from sar_despeckling.whitening import spectral_whitening
from sar_despeckling.whitening.spectral_whitening import (
    compute_autocorrelation_2d,
    fit_speckle_filter,
    sub_pixel_look_pair,
    whiten_with_speckle_filter,
)


class TestSpectralWhitening:
    def test_output_shape(self) -> None:
        """Output must have the same shape as the input."""
        slc = (np.random.randn(64, 64) + 1j * np.random.randn(64, 64)).astype(
            np.complex64
        )
        I_w = spectral_whitening(slc)
        assert I_w.shape == (64, 64), f"Unexpected shape {I_w.shape}"

    def test_output_positive(self) -> None:
        """Whitened intensity must be non-negative."""
        slc = (np.random.randn(32, 32) + 1j * np.random.randn(32, 32)).astype(
            np.complex64
        )
        I_w = spectral_whitening(slc)
        assert (I_w >= 0).all(), "Whitened intensity contains negative values"

    def test_output_dtype(self) -> None:
        slc = (np.random.randn(32, 32) + 1j * np.random.randn(32, 32)).astype(
            np.complex64
        )
        I_w = spectral_whitening(slc)
        assert I_w.dtype == np.float32

    def test_requires_2d_input(self) -> None:
        """3-D input must raise ValueError."""
        with pytest.raises(ValueError):
            spectral_whitening(np.random.randn(2, 32, 32).astype(np.complex64))

    def test_flatter_spectrum_after_whitening(self) -> None:
        """
        Theorem 3 (empirical): after whitening, neighbour correlation should
        be smaller than before whitening.
        """
        np.random.seed(0)
        H, W = 128, 128
        # Correlated SLC: white noise convolved with a Gaussian kernel
        from scipy.ndimage import gaussian_filter
        raw_re = gaussian_filter(np.random.randn(H, W), sigma=3.0)
        raw_im = gaussian_filter(np.random.randn(H, W), sigma=3.0)
        slc = (raw_re + 1j * raw_im).astype(np.complex64)
        I_raw     = np.abs(slc) ** 2
        I_white   = spectral_whitening(slc)

        corr_before = compute_autocorrelation_2d(I_raw,   max_lag=5)
        corr_after  = compute_autocorrelation_2d(I_white, max_lag=5)

        # Neighbour correlation at lag=1 in azimuth
        c_before = abs(corr_before[5 + 1, 5])   # lag (1, 0)
        c_after  = abs(corr_after[5 + 1, 5])

        assert c_after < c_before, (
            f"Whitening did not reduce correlation: before={c_before:.4f}, "
            f"after={c_after:.4f}"
        )


class TestSubPixelLookPair:
    def test_output_shapes(self) -> None:
        slc = (np.random.randn(64, 64) + 1j * np.random.randn(64, 64)).astype(
            np.complex64
        )
        I1, I2 = sub_pixel_look_pair(slc)
        assert I1.shape == (32, 32)
        assert I2.shape == (32, 32)

    def test_output_positive(self) -> None:
        slc = (np.random.randn(32, 32) + 1j * np.random.randn(32, 32)).astype(
            np.complex64
        )
        I1, I2 = sub_pixel_look_pair(slc)
        assert (I1 >= 0).all()
        assert (I2 >= 0).all()

    def test_odd_dimensions_raises(self) -> None:
        """Odd-dimension patches must raise ValueError."""
        with pytest.raises(ValueError):
            sub_pixel_look_pair(
                (np.random.randn(33, 33) + 1j * np.random.randn(33, 33)).astype(
                    np.complex64
                )
            )

    def test_looks_are_different(self) -> None:
        """The two look arrays must differ (they sample different sub-pixel locations)."""
        slc = (np.random.randn(64, 64) + 1j * np.random.randn(64, 64)).astype(
            np.complex64
        )
        I1, I2 = sub_pixel_look_pair(slc)
        assert not np.allclose(I1, I2), "I1 and I2 should differ (different pixels)"


class TestHomogeneousSpeckleFilter:
    def test_fit_and_whiten_reduces_lags_1_to_3_and_preserves_mean(self) -> None:
        """Speckle filter estimated from homogeneous patches lowers lag 1-3 corr without crushing edge mean."""
        from scipy.ndimage import gaussian_filter

        rng = np.random.default_rng(123)
        H, W = 128, 128
        hom_patches = []
        for _ in range(6):
            re = gaussian_filter(rng.standard_normal((H, W)), sigma=1.5)
            im = gaussian_filter(rng.standard_normal((H, W)), sigma=1.5)
            hom_patches.append((re + 1j * im).astype(np.complex64))

        W_filt = fit_speckle_filter(hom_patches, block_height=32)

        # Verify lag 1-3 autocorrelation decreases on held-out homogeneous patch
        re_t = gaussian_filter(rng.standard_normal((H, W)), sigma=1.5)
        im_t = gaussian_filter(rng.standard_normal((H, W)), sigma=1.5)
        test_hom = (re_t + 1j * im_t).astype(np.complex64)
        I_raw = (np.abs(test_hom) ** 2).astype(np.float32)
        I_w = whiten_with_speckle_filter(test_hom, W_filt)

        ac_raw = compute_autocorrelation_2d(I_raw[8:-8, 8:-8], max_lag=3)
        ac_w = compute_autocorrelation_2d(I_w[8:-8, 8:-8], max_lag=3)
        for lag in (1, 2, 3):
            assert abs(ac_w[3, 3 + lag]) < abs(ac_raw[3, 3 + lag])
            assert abs(ac_w[3 + lag, 3]) < abs(ac_raw[3 + lag, 3])

        # Verify radiometric mean preservation on a step-edge patch (old per-patch crushes it by ~1/HW)
        amp_mask = np.ones((H, W), dtype=np.float32)
        amp_mask[:, W // 2 :] = 4.0
        edge_slc = test_hom * amp_mask
        I_edge_raw = (np.abs(edge_slc) ** 2).astype(np.float32)
        I_edge_w = whiten_with_speckle_filter(edge_slc, W_filt)
        mean_ratio = float(I_edge_w.mean() / I_edge_raw.mean())
        assert 0.5 < mean_ratio < 1.5, f"Expected radiometric preservation near 1.0, got {mean_ratio}"
