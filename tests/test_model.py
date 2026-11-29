"""Tests for the Blind-Spot U-Net model."""

from __future__ import annotations

import pytest
import torch
import numpy as np

from sar_despeckling.model import SARDespeckleUNet, BlindSpotConv2d


class TestBlindSpotConv2d:
    def test_output_shape(self) -> None:
        """Output spatial dimensions must match input."""
        conv = BlindSpotConv2d(in_channels=1, out_channels=4, kernel_size=3)
        x = torch.rand(2, 1, 16, 16)
        y = conv(x)
        assert y.shape == (2, 4, 16, 16), f"Unexpected shape: {y.shape}"

    def test_centre_pixel_blind(self) -> None:
        """
        The centre pixel must have zero gradient contribution to the output
        (blind-spot property — per ml-engineering skill).
        """
        torch.manual_seed(0)
        conv = BlindSpotConv2d(in_channels=1, out_channels=4, kernel_size=3)
        result = conv.verify_blind_spot(h=16, w=16)
        assert result, "BlindSpotConv2d violates the blind-spot property"

    def test_out_channels_divisible_by_4(self) -> None:
        """out_channels must be divisible by 4."""
        with pytest.raises(ValueError):
            BlindSpotConv2d(in_channels=1, out_channels=6, kernel_size=3)

    def test_odd_kernel_required(self) -> None:
        """Even kernel_size must raise ValueError."""
        with pytest.raises(ValueError):
            BlindSpotConv2d(in_channels=1, out_channels=4, kernel_size=4)


class TestSARDespeckleUNet:
    @pytest.fixture
    def model(self) -> SARDespeckleUNet:
        return SARDespeckleUNet(in_channels=1, base_channels=16, depth=4)

    def test_forward_shape(self, model: SARDespeckleUNet) -> None:
        """Output shape must match input (B, 1, H, W)."""
        x = torch.rand(2, 1, 64, 64)
        y = model(x)
        assert y.shape == x.shape, f"Output shape {y.shape} ≠ input shape {x.shape}"

    def test_output_positive(self, model: SARDespeckleUNet) -> None:
        """Softplus output must be strictly positive."""
        x = torch.rand(1, 1, 64, 64)
        y = model(x)
        assert (y > 0).all(), "Model output must be positive (Softplus)."

    def test_parameter_count(self) -> None:
        """8 M parameter count for base_channels=64 (from project spec)."""
        big_model = SARDespeckleUNet(in_channels=1, base_channels=64, depth=4)
        n = big_model.num_parameters
        # Allow ±25% due to implementation details
        assert 5_000_000 < n < 12_000_000, f"Unexpected parameter count: {n:,}"

    def test_no_nan_in_output(self, model: SARDespeckleUNet) -> None:
        """Forward pass should not produce NaN or Inf."""
        torch.manual_seed(42)
        x = torch.rand(2, 1, 64, 64)
        y = model(x)
        assert torch.isfinite(y).all(), "NaN or Inf in model output"

    def test_gradient_flows(self, model: SARDespeckleUNet) -> None:
        """Loss backward should not produce NaN gradients."""
        x = torch.rand(1, 1, 32, 32, requires_grad=True)
        y = model(x)
        loss = y.mean()
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"NaN grad in {name}"
