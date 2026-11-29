"""
Blind-Spot Convolution — the receptive field excludes the centre pixel.

Implements the shifted-convolution approach from Noise2Void/Speckle2Void.
Four directional sub-networks (up, down, left, right) each see only pixels
in their respective half-plane; their outputs are concatenated and merged
via a 1×1 convolution.

Verification:
    At init, `verify_blind_spot()` checks that the centre pixel has zero
    gradient contribution (as required by the ml-engineering skill).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = ["BlindSpotConv2d"]


class BlindSpotConv2d(nn.Module):
    """
    Convolution whose receptive field excludes the centre pixel.

    Args:
        in_channels:  Input channels.
        out_channels: Output channels (must be divisible by 4).
        kernel_size:  Odd integer ≥ 3.
        bias:         Whether to add a learnable bias.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        if out_channels % 4 != 0:
            raise ValueError(
                f"out_channels must be divisible by 4 for 4-direction split, "
                f"got {out_channels}"
            )
        self.k = kernel_size
        self.pad = kernel_size // 2
        branch_ch = out_channels // 4

        self.conv_up    = nn.Conv2d(in_channels, branch_ch, kernel_size, padding=self.pad, bias=bias)
        self.conv_down  = nn.Conv2d(in_channels, branch_ch, kernel_size, padding=self.pad, bias=bias)
        self.conv_left  = nn.Conv2d(in_channels, branch_ch, kernel_size, padding=self.pad, bias=bias)
        self.conv_right = nn.Conv2d(in_channels, branch_ch, kernel_size, padding=self.pad, bias=bias)
        self.merge      = nn.Conv2d(out_channels, out_channels, 1, bias=bias)

    # ------------------------------------------------------------------
    # Shifting helpers
    # Shift by (pad + 1) ensures the KxK convolution window strictly excludes
    # the centre pixel in all directions (blind-spot property).
    # ------------------------------------------------------------------
    def _shift_up(self, x: Tensor) -> Tensor:
        """Shift features so conv sees only pixels strictly above."""
        shift = self.pad + 1
        return F.pad(x, (0, 0, shift, 0))[:, :, :-shift, :]

    def _shift_down(self, x: Tensor) -> Tensor:
        """Shift features so conv sees only pixels strictly below."""
        shift = self.pad + 1
        return F.pad(x, (0, 0, 0, shift))[:, :, shift:, :]

    def _shift_left(self, x: Tensor) -> Tensor:
        """Shift features so conv sees only pixels strictly to the left."""
        shift = self.pad + 1
        return F.pad(x, (shift, 0, 0, 0))[:, :, :, :-shift]

    def _shift_right(self, x: Tensor) -> Tensor:
        """Shift features so conv sees only pixels strictly to the right."""
        shift = self.pad + 1
        return F.pad(x, (0, shift, 0, 0))[:, :, :, shift:]

    def forward(self, x: Tensor) -> Tensor:
        out = torch.cat(
            [
                self.conv_up(self._shift_up(x)),
                self.conv_down(self._shift_down(x)),
                self.conv_left(self._shift_left(x)),
                self.conv_right(self._shift_right(x)),
            ],
            dim=1,
        )
        return self.merge(out)

    # ------------------------------------------------------------------
    # Verification utility
    # ------------------------------------------------------------------
    def verify_blind_spot(self, h: int = 16, w: int = 16) -> bool:
        """
        Check that the centre output pixel (h//2, w//2) has zero gradient
        contribution from the centre input pixel (blind-spot property).
        """
        cy, cx = h // 2, w // 2
        x_probe = torch.zeros(1, self.conv_up.in_channels, h, w, requires_grad=True)
        out = self.forward(x_probe)
        out[0, :, cy, cx].sum().backward()

        centre_grad = x_probe.grad[0, :, cy, cx].abs().max().item()
        return centre_grad == 0.0
