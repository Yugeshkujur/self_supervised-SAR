"""
Blind-Spot U-Net for self-supervised SAR despeckling.

Architecture (project_spec.md §5):
    Encoder: 4 levels, channels 1→64→128→256→512
    Bottleneck: Conv(256→512)
    Decoder:    3 upsampling levels with skip connections (concat)
    Head:       Conv(64→1) + Softplus  → positive intensity R̂

The blind-spot is enforced only at the first encoder layer (enc1).
Subsequent layers have a standard receptive field — the blind-spot in
enc1 is preserved through the network because no later layer re-introduces
the centre pixel directly.

Output domain: intensity (positive), apply log before bias-corrected MSE.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from .blind_spot import BlindSpotConv2d

__all__ = ["SARDespeckleUNet", "ConvBlock"]


class ConvBlock(nn.Module):
    """
    Double-convolution block: Conv → BN → ReLU → Conv → BN → ReLU.

    Args:
        in_ch:      Input channels.
        out_ch:     Output channels.
        blind_spot: If True, the first conv is a BlindSpotConv2d.
    """

    def __init__(self, in_ch: int, out_ch: int, blind_spot: bool = False) -> None:
        super().__init__()

        if blind_spot:
            # out_ch must be divisible by 4 for the 4-direction split
            first_conv: nn.Module = BlindSpotConv2d(in_ch, out_ch, kernel_size=3)
        else:
            first_conv = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)

        self.block = nn.Sequential(
            first_conv,
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class SARDespeckleUNet(nn.Module):
    """
    Blind-Spot U-Net for self-supervised SAR despeckling.

    Args:
        in_channels:   Number of input channels (1 for single-pol SAR).
        base_channels: Channels in the first encoder block (default 64).
        depth:         Number of encoder levels (default 4, giving 64→512).
        input_domain:  'log' or 'intensity' (affects preprocessing only;
                       the network architecture is identical either way).

    Input:
        x: Noisy SAR patch, shape (B, in_channels, H, W).
           Use log-intensity or intensity depending on chosen loss.

    Output:
        R̂: Positive reflectivity estimate, shape (B, 1, H, W).
            Use exp() to convert from log if needed.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        depth: int = 4,
        input_domain: str = "log",
    ) -> None:
        super().__init__()
        self.input_domain = input_domain
        ch = base_channels

        # ---- Encoder ----
        # enc1 uses BlindSpotConv2d; out_ch must be divisible by 4
        self.enc1 = ConvBlock(in_channels, ch,     blind_spot=True)
        self.enc2 = ConvBlock(ch,          ch * 2, blind_spot=False)
        self.enc3 = ConvBlock(ch * 2,      ch * 4, blind_spot=False)
        self.enc4 = ConvBlock(ch * 4,      ch * 8, blind_spot=False)   # bottleneck

        self.pool = nn.MaxPool2d(2, 2)

        # ---- Decoder ----
        self.up3  = nn.ConvTranspose2d(ch * 8, ch * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(ch * 8, ch * 4, blind_spot=False)   # concat: ch*4+ch*4
        self.up2  = nn.ConvTranspose2d(ch * 4, ch * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(ch * 4, ch * 2, blind_spot=False)
        self.up1  = nn.ConvTranspose2d(ch * 2, ch,     kernel_size=2, stride=2)
        self.dec1 = ConvBlock(ch * 2, ch,     blind_spot=False)

        # ---- Output head ----
        self.head = nn.Sequential(
            nn.Conv2d(ch, 1, kernel_size=1),
            nn.Softplus(),   # ensures R̂ > 0
        )

    def forward(self, x: Tensor) -> Tensor:
        # Encoder
        e1 = self.enc1(x)                     # (B, ch,   H,   W  )
        e2 = self.enc2(self.pool(e1))          # (B, ch*2, H/2, W/2)
        e3 = self.enc3(self.pool(e2))          # (B, ch*4, H/4, W/4)
        e4 = self.enc4(self.pool(e3))          # (B, ch*8, H/8, W/8) — bottleneck

        # Decoder with skip connections
        d3 = self.dec3(torch.cat([self.up3(e4), e3], dim=1))   # (B, ch*4, H/4, W/4)
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))   # (B, ch*2, H/2, W/2)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))   # (B, ch,   H,   W  )

        return self.head(d1)   # (B, 1, H, W) — positive reflectivity R̂

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
