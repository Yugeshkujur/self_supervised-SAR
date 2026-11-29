"""
Gamma Negative Log-Likelihood Loss — intensity-domain unbiased loss.

Derivation (Theorem 2):
    I ~ Gamma(L, R/L)  =>  -log p(I; r) = L*(log r + I/r) + const
    d/dr [L*(log r + I/r)] = L*(1/r - I/r^2) = 0  =>  r* = I
    E[r*] = E[I] = R  =>  unbiased estimator of true reflectivity R.

Proof of unbiasedness at the population level:
    E_I[argmin_r E[L*(log r + I/r)]] = E[I] = R  since E[S] = 1.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["GammaNLLLoss", "gamma_nll_loss"]


def gamma_nll_loss(pred_r: Tensor, noisy_I: Tensor, L: int | float) -> Tensor:
    """
    Gamma NLL loss in intensity domain.

    Args:
        pred_r:  Network intensity prediction R̂, shape (B, 1, H, W). Must be positive.
        noisy_I: Observed noisy intensity I₁ or I₂, shape (B, 1, H, W).
        L:       Number of looks (scalar, ≥ 1).

    Returns:
        Scalar mean loss.

    Mathematical guarantee:
        argmin_r E[loss] = R  (true reflectivity).
    """
    pred_r = pred_r.clamp(min=1e-7)
    noisy_I = noisy_I.clamp(min=1e-7)
    # ℓ(r; I) = L · (log r + I/r)   — constants dropped
    return (L * (pred_r.log() + noisy_I / pred_r)).mean()


class GammaNLLLoss(nn.Module):
    """
    nn.Module wrapper for the Gamma NLL loss.

    Args:
        L: Number of looks. Can be overridden per-call.
    """

    def __init__(self, L: int | float = 1) -> None:
        super().__init__()
        self.L = L

    def forward(
        self,
        pred_r: Tensor,
        noisy_I: Tensor,
        L: int | float | None = None,
    ) -> Tensor:
        return gamma_nll_loss(pred_r, noisy_I, L if L is not None else self.L)

    def extra_repr(self) -> str:
        return f"L={self.L}"
