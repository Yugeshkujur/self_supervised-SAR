"""
Bias-corrected log-domain MSE loss (Theorem 1).

Derivation:
    Standard N2N minimiser: f*(y₁) = E[y₂|y₁] = log R + ψ(L) − log L  (biased).

    Fix: subtract bias constant from the target before computing MSE.
    Corrected target: ỹ₂ = y₂ − (ψ(L) − log L)

    Then:
        E[f(y₁) − ỹ₂ | y₁] = 0  at  f*(y₁) = log R  ✓

    The bias constant ψ(L) − log L is always negative for L ≥ 1.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.special import digamma
from torch import Tensor

__all__ = ["BiasCorrectedMSELoss", "bias_corrected_mse_loss"]


def _bias_constant(L: int | float) -> float:
    """Return ψ(L) − log L, the digamma correction term."""
    return float(digamma(L) - np.log(L))


def bias_corrected_mse_loss(
    pred_log_r: Tensor,
    noisy_log_i2: Tensor,
    L: int | float,
) -> Tensor:
    """
    Bias-corrected MSE in log-intensity domain.

    Args:
        pred_log_r:   Network log-reflectivity prediction f(y₁), shape (B, 1, H, W).
        noisy_log_i2: Second-look log-intensity y₂ = log I₂, shape (B, 1, H, W).
        L:            Number of looks.

    Returns:
        Scalar mean loss.

    Mathematical guarantee:
        argmin_f E[loss] = log R  (true log-reflectivity).
    """
    bias = _bias_constant(L)                         # ψ(L) − log L  (negative)
    corrected_target = noisy_log_i2 - bias           # shift target to remove bias
    return torch.mean((pred_log_r - corrected_target) ** 2)


class BiasCorrectedMSELoss(nn.Module):
    """
    nn.Module wrapper for the bias-corrected MSE loss.

    Args:
        L: Number of looks. Can be overridden per-call.
    """

    def __init__(self, L: int | float = 1) -> None:
        super().__init__()
        self.L = L
        # Cache bias as a buffer-like float (not a parameter)
        self._bias: float = _bias_constant(L)

    def forward(
        self,
        pred_log_r: Tensor,
        noisy_log_i2: Tensor,
        L: int | float | None = None,
    ) -> Tensor:
        L_eff = L if L is not None else self.L
        return bias_corrected_mse_loss(pred_log_r, noisy_log_i2, L_eff)

    def extra_repr(self) -> str:
        return f"L={self.L}, bias={self._bias:.5f}"
