"""Tests for loss functions — verify mathematical unbiasedness."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.special import digamma

from sar_despeckling.losses import gamma_nll_loss, bias_corrected_mse_loss
from sar_despeckling.losses.bias_corrected_mse import _bias_constant


# ---------------------------------------------------------------------------
# Gamma NLL loss — Theorem 2 tests
# ---------------------------------------------------------------------------

class TestGammaNLLLoss:
    """Verify that the Gamma NLL loss is unbiased (Theorem 2)."""

    @pytest.mark.parametrize("L", [1, 2, 4])
    def test_gradient_zero_at_true_r(self, L: int) -> None:
        """
        The analytic gradient ∂ℓ/∂r = L·(1/r − I/r²) is zero when r = I.
        Since E[I] = R, the loss is unbiased.

        We verify numerically: set r = I and check the gradient is 0.
        """
        torch.manual_seed(0)
        R = torch.ones(1, 1, 8, 8) * 2.5   # arbitrary true reflectivity
        I = R.clone() * torch.distributions.Gamma(L, 1.0 / L).sample(R.shape)
        # At r = I: gradient is exactly 0
        r = I.clone().requires_grad_(True)
        loss = gamma_nll_loss(r, I.detach(), L)
        loss.backward()
        # grad = L*(1/r - I/r²) = L*(1/I - I/I²) = 0
        assert r.grad is not None
        np.testing.assert_allclose(
            r.grad.numpy(), np.zeros_like(r.grad.numpy()), atol=1e-5,
            err_msg=f"Gradient not zero at r=I for L={L}"
        )

    @pytest.mark.parametrize("L", [1, 2, 4])
    def test_unbiasedness_empirical(self, L: int) -> None:
        """
        Train a 1-parameter model (output=constant) on synthetic data
        and verify the learned constant converges to E[I] = R.
        """
        np.random.seed(42)
        torch.manual_seed(42)
        R_true = 3.0
        n = 2000
        # Gamma(L, R/L) samples
        from scipy.stats import gamma as sp_gamma
        I_samples = sp_gamma.rvs(a=L, scale=R_true / L, size=(n, 1, 1, 1))
        I_tensor  = torch.tensor(I_samples, dtype=torch.float32)

        # Learnable scalar "reflectivity estimate"
        log_r = torch.nn.Parameter(torch.zeros(1))

        opt = torch.optim.Adam([log_r], lr=0.1)
        for _ in range(400):
            opt.zero_grad()
            r = torch.exp(log_r).expand_as(I_tensor)
            loss = gamma_nll_loss(r, I_tensor, L)
            loss.backward()
            opt.step()

        learned_r = float(torch.exp(log_r).item())
        # Allow ±10% tolerance given finite samples
        assert abs(learned_r - R_true) / R_true < 0.10, (
            f"L={L}: learned r={learned_r:.4f}, expected R={R_true}"
        )

    def test_clamping_prevents_nan(self) -> None:
        """NaN/Inf inputs should not propagate (clamped to 1e-7)."""
        pred  = torch.tensor([[[[0.0, -1.0, 1e-10]]]])
        noisy = torch.tensor([[[[0.0, 0.5, 2.0]]]])
        loss = gamma_nll_loss(pred, noisy, L=1)
        assert torch.isfinite(loss).all(), "Loss should be finite after clamping"

    def test_output_shape(self) -> None:
        """Loss must be a scalar."""
        pred  = torch.rand(4, 1, 32, 32).clamp(min=1e-6)
        noisy = torch.rand(4, 1, 32, 32).clamp(min=1e-6)
        loss = gamma_nll_loss(pred, noisy, L=1)
        assert loss.shape == torch.Size([]), f"Expected scalar, got {loss.shape}"


# ---------------------------------------------------------------------------
# Bias-corrected MSE loss — Theorem 1 tests
# ---------------------------------------------------------------------------

class TestBiasCorrectedMSELoss:
    """Verify that the bias-corrected MSE loss has minimiser log R (Theorem 1)."""

    @pytest.mark.parametrize("L", [1, 2, 4])
    def test_bias_constant_matches_formula(self, L: int) -> None:
        """ψ(L) − log L must be negative for L ≥ 1."""
        bias = _bias_constant(L)
        expected = float(digamma(L) - np.log(L))
        np.testing.assert_allclose(bias, expected, rtol=1e-6)
        assert bias < 0, f"Bias should be negative for L={L}, got {bias}"

    @pytest.mark.parametrize("L", [1, 2, 4])
    def test_unbiasedness_empirical(self, L: int) -> None:
        """
        Train a scalar log-domain model on synthetic log-intensity pairs.
        The learned constant should converge to log R.
        """
        np.random.seed(42)
        torch.manual_seed(42)
        R_true    = 3.0
        log_R     = np.log(R_true)
        n         = 2000
        from scipy.stats import gamma as sp_gamma

        # Two independent noisy log-intensity draws
        y2_samples = np.log(
            sp_gamma.rvs(a=L, scale=R_true / L, size=(n, 1, 1, 1))
        ).astype(np.float32)
        y2_tensor = torch.tensor(y2_samples)

        log_r_param = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.Adam([log_r_param], lr=0.05)
        for _ in range(600):
            opt.zero_grad()
            pred = log_r_param.expand_as(y2_tensor)
            loss = bias_corrected_mse_loss(pred, y2_tensor, L)
            loss.backward()
            opt.step()

        learned = float(log_r_param.item())
        assert abs(learned - log_R) < 0.15, (
            f"L={L}: learned log_r={learned:.4f}, expected log R={log_R:.4f}"
        )

    def test_output_shape(self) -> None:
        pred      = torch.rand(4, 1, 32, 32)
        noisy_log = torch.rand(4, 1, 32, 32)
        loss = bias_corrected_mse_loss(pred, noisy_log, L=1)
        assert loss.shape == torch.Size([]), f"Expected scalar, got {loss.shape}"
