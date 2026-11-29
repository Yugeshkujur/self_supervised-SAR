"""Tests for synthetic speckle generation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import kstest, gamma as sp_gamma

from sar_despeckling.data.synthetic import (
    add_speckle,
    generate_paired_looks,
    add_correlated_speckle,
    log_speckle_bias,
    log_speckle_variance,
)


class TestAddSpeckle:
    @pytest.mark.parametrize("L", [1, 2, 4])
    def test_mean_preserved(self, L: int) -> None:
        """E[I] = R (speckle is mean-preserving)."""
        np.random.seed(0)
        R = np.full((512, 512), 3.0, dtype=np.float32)
        I = add_speckle(R, L)
        ratio = float(I.mean()) / 3.0
        assert 0.95 < ratio < 1.05, f"Mean not preserved for L={L}: ratio={ratio:.4f}"

    @pytest.mark.parametrize("L", [1, 2, 4])
    def test_variance_scales_with_L(self, L: int) -> None:
        """Var[S] = 1/L → Var[I]/R² = 1/L."""
        np.random.seed(1)
        R = np.full((1024, 1024), 1.0, dtype=np.float32)
        I = add_speckle(R, L)
        S = I   # R=1
        expected_var = 1.0 / L
        actual_var   = float(np.var(S))
        assert abs(actual_var - expected_var) / expected_var < 0.05, (
            f"L={L}: expected var={expected_var:.4f}, got {actual_var:.4f}"
        )

    def test_output_shape(self) -> None:
        R = np.ones((16, 32), dtype=np.float32)
        I = add_speckle(R, L=1)
        assert I.shape == (16, 32)

    def test_output_positive(self) -> None:
        R = np.ones((32, 32), dtype=np.float32)
        I = add_speckle(R, L=1)
        assert (I > 0).all()


class TestLogSpeckleBias:
    @pytest.mark.parametrize("L", [1, 2, 4])
    def test_negative_bias(self, L: int) -> None:
        """ψ(L) − log L < 0 for all L ≥ 1."""
        b = log_speckle_bias(L)
        assert b < 0, f"Bias should be negative for L={L}, got {b}"

    def test_l1_value(self) -> None:
        """For L=1, bias = -Euler-Mascheroni ≈ -0.5772."""
        b = log_speckle_bias(1)
        assert abs(b - (-0.5772)) < 0.001

    @pytest.mark.parametrize("L", [1, 2, 4])
    def test_empirical_log_speckle_mean(self, L: int) -> None:
        """
        Empirical mean of log(S) where S ~ Gamma(L, 1/L)
        should equal ψ(L) − log L.
        """
        np.random.seed(42)
        S = sp_gamma.rvs(a=L, scale=1.0 / L, size=100_000)
        empirical = float(np.log(S).mean())
        theoretical = log_speckle_bias(L)
        assert abs(empirical - theoretical) < 0.02, (
            f"L={L}: empirical={empirical:.5f}, theoretical={theoretical:.5f}"
        )


class TestGeneratePairedLooks:
    def test_independent_looks(self) -> None:
        """Two paired looks should not be identical."""
        np.random.seed(0)
        R = np.ones((64, 64), dtype=np.float32)
        I1, I2 = generate_paired_looks(R, L=1)
        assert not np.allclose(I1, I2), "Paired looks should be different draws"

    def test_same_shape(self) -> None:
        R = np.ones((16, 32), dtype=np.float32)
        I1, I2 = generate_paired_looks(R, L=1)
        assert I1.shape == I2.shape == R.shape
