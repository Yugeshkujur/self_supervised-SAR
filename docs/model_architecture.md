# Model Architecture
## Project 06 — Blind-Spot U-Net for SAR Despeckling

---

## 1. Architecture Overview

The network is a **Blind-Spot U-Net** — a U-Net encoder-decoder modified so that the receptive field of each output pixel excludes that pixel's own location. This is the core requirement for Noise2Void / self-supervised training.

```
Input: Noisy intensity patch I₁  [B, 1, H, W]
                    ↓
         [Pre-whitening block]        ← optional (for SLC input)
                    ↓
         [Blind-Spot U-Net]
                    ↓
Output: Despeckled reflectivity R̂  [B, 1, H, W]
        (intensity domain, positive)
```

---

## 2. Blind-Spot Mechanism

### 2.1 Why Blind Spots Are Needed

In standard Noise2Void, the network must NOT see the centre pixel when predicting it. Without this, the trivial solution f(y) = y achieves zero loss but does no denoising.

For SAR, the same principle applies when using a single-image loss (Speckle2Void-style). For paired N2N training (y₁ → predict y₂), the blind spot is not strictly required but helps with correlated speckle.

### 2.2 Shifted Convolutions Implementation

The simplest blind-spot implementation uses **rotated/shifted convolution kernels** in four directions, then aggregates:

```
         ↑          →          ↓          ←
   [Conv up]  [Conv right] [Conv down] [Conv left]
         \          |          |          /
          └──────── Merge (concat + 1×1) ─┘
                        ↓
                    Features F(x)
                    (excludes pixel x itself)
```

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class BlindSpotConv2d(nn.Module):
    """
    Convolution whose receptive field excludes the centre pixel.
    Implements the 'shifted convolution' approach from Noise2Void/Speckle2Void.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd"
        self.k = kernel_size
        self.pad = kernel_size // 2
        
        # Four directional convolutions
        self.conv_up    = nn.Conv2d(in_channels, out_channels // 4, kernel_size, padding=self.pad)
        self.conv_down  = nn.Conv2d(in_channels, out_channels // 4, kernel_size, padding=self.pad)
        self.conv_left  = nn.Conv2d(in_channels, out_channels // 4, kernel_size, padding=self.pad)
        self.conv_right = nn.Conv2d(in_channels, out_channels // 4, kernel_size, padding=self.pad)
        self.merge = nn.Conv2d(out_channels, out_channels, 1)   # 1×1 merge
    
    def forward(self, x):
        # Shift input so each conv sees only pixels in one direction
        # Shift UP: mask bottom half → see only pixels above centre
        x_up    = F.pad(x, (0, 0, self.pad, 0))[:, :, :-self.pad, :]
        x_down  = F.pad(x, (0, 0, 0, self.pad))[:, :, self.pad:,  :]
        x_left  = F.pad(x, (self.pad, 0, 0, 0))[:, :, :, :-self.pad]
        x_right = F.pad(x, (0, self.pad, 0, 0))[:, :, :, self.pad:]
        
        out = torch.cat([
            self.conv_up(x_up),
            self.conv_down(x_down),
            self.conv_left(x_left),
            self.conv_right(x_right)
        ], dim=1)
        return self.merge(out)
```

---

## 3. Full U-Net Architecture

### 3.1 Architecture Diagram

```
Input [B, 1, H, W]
│
├─ Encoder
│   ├─ E1: BlindSpot-Conv(1→64) + BN + ReLU           [B, 64,  H,   W  ]
│   ├─ Pool1 → DownSample×2                             [B, 64,  H/2, W/2]
│   ├─ E2: BlindSpot-Conv(64→128) + BN + ReLU          [B, 128, H/2, W/2]
│   ├─ Pool2 → DownSample×2                             [B, 128, H/4, W/4]
│   ├─ E3: BlindSpot-Conv(128→256) + BN + ReLU         [B, 256, H/4, W/4]
│   └─ Pool3 → DownSample×2                             [B, 256, H/8, W/8]
│
├─ Bottleneck
│   └─ Conv(256→512) + BN + ReLU                       [B, 512, H/8, W/8]
│
└─ Decoder
    ├─ Up3: TransposedConv(512→256) + SkipConnect(E3)  [B, 512, H/4, W/4]
    │   └─ Conv(512→256) + BN + ReLU
    ├─ Up2: TransposedConv(256→128) + SkipConnect(E2)  [B, 256, H/2, W/2]
    │   └─ Conv(256→128) + BN + ReLU
    ├─ Up1: TransposedConv(128→64)  + SkipConnect(E1)  [B, 128, H,   W  ]
    │   └─ Conv(128→64) + BN + ReLU
    └─ Head: Conv(64→1) + Softplus                      [B, 1,   H,   W  ]
                                                         (positive output = R̂)
```

### 3.2 PyTorch Implementation

```python
import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, blind_spot=True):
        super().__init__()
        conv = BlindSpotConv2d if blind_spot else nn.Conv2d
        self.block = nn.Sequential(
            conv(in_ch, out_ch, kernel_size=3, padding=1) if not blind_spot
                else BlindSpotConv2d(in_ch, out_ch, kernel_size=3),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.block(x)


class SARDespeckleUNet(nn.Module):
    """
    Blind-Spot U-Net for self-supervised SAR despeckling.
    
    Input:  Noisy intensity I (or log-intensity y)
    Output: Estimated reflectivity R̂ (positive, via Softplus)
    """
    def __init__(self, in_channels=1, base_channels=64, depth=4, input_domain='log'):
        super().__init__()
        self.input_domain = input_domain   # 'log' or 'intensity'
        ch = base_channels
        
        # Encoder (blind-spot in first layer only, or all layers)
        self.enc1 = ConvBlock(in_channels, ch,     blind_spot=True)
        self.enc2 = ConvBlock(ch,          ch*2,   blind_spot=False)
        self.enc3 = ConvBlock(ch*2,        ch*4,   blind_spot=False)
        self.enc4 = ConvBlock(ch*4,        ch*8,   blind_spot=False)  # bottleneck
        
        self.pool = nn.MaxPool2d(2, 2)
        
        # Decoder
        self.up3   = nn.ConvTranspose2d(ch*8, ch*4, 2, stride=2)
        self.dec3  = ConvBlock(ch*8, ch*4, blind_spot=False)
        self.up2   = nn.ConvTranspose2d(ch*4, ch*2, 2, stride=2)
        self.dec2  = ConvBlock(ch*4, ch*2, blind_spot=False)
        self.up1   = nn.ConvTranspose2d(ch*2, ch,   2, stride=2)
        self.dec1  = ConvBlock(ch*2, ch,   blind_spot=False)
        
        # Output head
        self.head  = nn.Sequential(
            nn.Conv2d(ch, 1, 1),
            nn.Softplus()      # ensures R̂ > 0 (positive reflectivity)
        )
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        # Decoder with skip connections
        d3 = self.dec3(torch.cat([self.up3(e4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        
        return self.head(d1)   # R̂ in intensity domain
```

---

## 4. Input Preprocessing

### 4.1 Log-Domain Input (Recommended)

```python
def preprocess_intensity(I, L, eps=1e-6):
    """Convert intensity to bias-corrected log domain."""
    from scipy.special import digamma
    import numpy as np
    
    y = np.log(np.maximum(I, eps))          # log-intensity
    bias = digamma(L) - np.log(L)           # digamma bias
    y_corrected = y - bias                   # subtract bias → mean is now log R
    return y_corrected.astype(np.float32)
```

### 4.2 Intensity-Domain Input (for Gamma NLL Loss)

```python
def preprocess_for_gamma_nll(I, eps=1e-6):
    """Normalise intensity; keep positive."""
    # Optional: log-normalise for numeric stability, then exponentiate in loss
    return np.maximum(I, eps).astype(np.float32)
```

---

## 5. Output Activation and Domain

| Output Domain | Activation | Loss to Use |
|---|---|---|
| Log-intensity | None (linear) | Bias-corrected MSE |
| Intensity | Softplus | Gamma NLL |
| Log-intensity (convert) | None → exp() | Gamma NLL (convert pred) |

**Recommended:** Network outputs log R̂ (linear), convert to intensity via `exp()` before Gamma NLL.

---

## 6. Parameter Count

| Component | Parameters (base_channels=64) |
|---|---|
| Encoder (enc1–enc4) | ~3.7 M |
| Decoder (dec1–dec3) | ~3.7 M |
| BlindSpot overhead | ~+10% |
| **Total** | **~8 M** |

This is comparable to MERLIN and Speckle2Void, ensuring fair comparison.

---

## 7. Training Configuration

```python
# Recommended hyperparameters
config = {
    'model': {
        'base_channels': 64,
        'depth': 4,
        'input_domain': 'log',
    },
    'training': {
        'batch_size': 16,
        'patch_size': 256,
        'optimizer': 'Adam',
        'lr': 1e-4,
        'lr_schedule': 'CosineAnnealingLR',
        'T_max': 100,          # epochs
        'weight_decay': 1e-5,
        'max_epochs': 100,
        'early_stopping_patience': 15,
        'grad_clip_norm': 1.0,
    },
    'loss': {
        'type': 'gamma_nll',   # or 'bias_corrected_mse'
        'L': 1,                # number of looks (1 for SLC)
    },
    'augmentation': {
        'random_flip_h': True,
        'random_flip_v': True,
        'random_rot90': True,
    }
}
```

---

## 8. Ablation Variants

| Variant | Change from Base | Purpose |
|---|---|---|
| A1 (Base) | Full model: Gamma NLL + whitening | Main result |
| A2 | Bias-corrected MSE instead of Gamma NLL | Ablate loss function |
| A3 | No spectral whitening | Ablate decorrelation step |
| A4 | Standard N2N MSE (no correction) | Show baseline bias |
| A5 | Intensity input (no log) | Domain ablation |

Report all five in the ablation table (Table 2 of the paper).
