"""Tests for real SLC whitening validation script."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from scripts.validate_whitening_slc import evaluate_whitening_on_patches


def test_evaluate_whitening_reduces_psf_correlation() -> None:
    rng = np.random.default_rng(7)
    patches: list[np.ndarray] = []
    for _ in range(5):
        z_iid = (rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))) / np.sqrt(2.0)
        # Simulate Sentinel-1 SLC PSF spatial correlation
        z_corr = gaussian_filter(z_iid.real, sigma=0.85) + 1j * gaussian_filter(z_iid.imag, sigma=0.85)
        patches.append(z_corr.astype(np.complex64))

    res = evaluate_whitening_on_patches(patches, max_lag=5, psd_smooth_sigma=3.0)
    assert res["n_patches"] == 5
    assert res["before"]["lag1_range"] > 0.25
    assert abs(res["after"]["lag1_range"]) < 0.08
    assert abs(res["after"]["lag1_azimuth"]) < 0.08
