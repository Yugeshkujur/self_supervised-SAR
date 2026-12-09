"""Task 2: Numerical minimizer verification for BiasCorrectedMSE, GammaNLL, and StandardMSE."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.special import digamma

from train import TrainConfig, _build_loss, _compute_loss


def test_compute_loss_minimizers_match_theorem_1_and_2() -> None:
    """
    With R = 1.0, L = 1 and N = 50,000 speckle draws:
    - Gamma NLL minimizer -> E[R_hat]/R within 1% of 1.0
    - Bias-corrected MSE minimizer -> E[R_hat]/R within 1% of 1.0 (no double-bias)
    - Standard log-domain N2N MSE minimizer -> exp(psi(1) - log 1) = 0.56146 (Theorem 1)
    """
    rng = np.random.default_rng(42)
    L = 1
    R_true = 1.0
    bias = float(digamma(L) - np.log(L))  # -0.57721566...
    speckle = rng.gamma(shape=L, scale=1.0 / L, size=(1, 1, 200, 250)).astype(np.float32)
    I2_raw = R_true * speckle
    # SyntheticSARDataset / SARPatchDataset yields y2 = log(I2_raw) - bias
    I2_dataset = torch.from_numpy(np.log(np.maximum(I2_raw, 1e-7)) - bias)

    def _fit_scalar(loss_name: str) -> float:
        cfg = TrainConfig(loss=loss_name, L=L, input_domain="log")
        crit = _build_loss(cfg)
        log_r = torch.tensor([0.0], requires_grad=True)
        opt = torch.optim.Adam([log_r], lr=0.05)
        for _ in range(300):
            opt.zero_grad()
            pred = torch.exp(log_r).view(1, 1, 1, 1).expand_as(I2_dataset)
            loss = _compute_loss(pred, I2_dataset, crit, cfg)
            loss.backward()
            opt.step()
        return float(torch.exp(log_r).item())

    r_gamma = _fit_scalar("gamma_nll")
    r_bc_mse = _fit_scalar("bias_corrected_mse")
    r_std_mse = _fit_scalar("standard_mse")

    assert r_gamma / R_true == pytest.approx(1.0, rel=0.01)
    assert r_bc_mse / R_true == pytest.approx(1.0, rel=0.01)
    expected_thm1 = float(np.exp(bias))  # 0.561459...
    assert r_std_mse / R_true == pytest.approx(expected_thm1, rel=0.01)
