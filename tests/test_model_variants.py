"""Tests for upgraded U-Net variants, temporal change weights, and reflect-padded inference."""

from __future__ import annotations

import torch

from evaluate import _predict_reflect_padded
from sar_despeckling.model import SARDespeckleUNet
from train import _temporal_change_weights


def test_refined_unet_variant_forward_and_grad() -> None:
    model = SARDespeckleUNet(
        in_channels=1,
        base_channels=16,
        depth=4,
        input_domain="log",
        blind_spot=False,
        upsample_mode="bilinear",
        residual=True,
    )
    x = torch.randn(2, 1, 64, 64, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 1, 64, 64)
    assert torch.isfinite(y).all()
    assert (y > 0).all()
    y.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_reflect_padded_inference_removes_border_halo_on_constant_input() -> None:
    model = SARDespeckleUNet(in_channels=1, base_channels=8, depth=4, input_domain="log")
    model.eval()
    x = torch.full((1, 1, 128, 128), -3.5)
    with torch.no_grad():
        direct = model(x)
        reflected = _predict_reflect_padded(model, x, pad=32)

    interior_val = float(direct[:, :, 48:80, 48:80].mean())
    direct_border_err = float((direct[:, :, 0, :] - interior_val).abs().mean())
    reflect_border_err = float((reflected[:, :, 0, :] - interior_val).abs().mean())
    assert reflect_border_err < direct_border_err


def test_temporal_change_weights_downweight_changed_region_and_stay_positive() -> None:
    i1 = torch.zeros(1, 1, 32, 32)
    i2 = torch.zeros(1, 1, 32, 32)
    i2[:, :, 16:, :] = 2.5
    w = _temporal_change_weights(i1, i2, tau=0.5, sigma=0.5)
    assert w.shape == (1, 1, 32, 32)
    assert float(w.min()) >= 0.05 - 1e-6
    assert float(w[:, :, :10, :].mean()) > float(w[:, :, 20:, :].mean())
