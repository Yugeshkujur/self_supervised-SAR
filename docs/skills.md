# Skills & Prerequisites
## Project 06 — Self-Supervised SAR Despeckling with Exact Gamma-Statistics

---

## 1. Mathematical Foundations

### 1.1 Probability Distributions
| Skill | Depth Required | Why It Matters |
|---|---|---|
| Gamma distribution Γ(L, 1/L) | Derivation-level | Models intensity speckle S |
| Log-Gamma / Fisher-Tippett | Derivation-level | Models log-intensity noise s |
| Digamma function ψ(L) | Computation-level | Exact bias constant in log domain |
| MLE and moment estimation | Application-level | Estimating L from real SAR data |
| Conditional expectations | Derivation-level | Proving minimiser of Noise2Noise loss |

**Key identity to know cold:**
```
E[s] = ψ(L) − log L   where s = log S, S ~ Γ(L, 1/L)
```

### 1.2 Signal Processing
| Skill | Depth Required | Why It Matters |
|---|---|---|
| Autocorrelation / power spectral density | Understanding-level | Modelling speckle spatial correlation |
| Spectral whitening / pre-whitening filters | Implementation-level | Decorrelation of SLC pixels |
| Point spread function (PSF) | Conceptual-level | Source of inter-pixel correlation |
| Fourier transforms (2D FFT) | Implementation-level | Whitening in frequency domain |
| Convolution and deconvolution | Understanding-level | PSF-induced correlation model |

---

## 2. SAR Imaging Fundamentals

### 2.1 Core Concepts
- **Single Look Complex (SLC):** Complex-valued, full resolution; speckle is spatially correlated due to PSF.
- **Ground Range Detected (GRD):** Multi-look, power-detected; reduced speckle but lower resolution.
- **Number of looks L:** Statistical averaging count; controls Gamma shape parameter.
- **Backscatter / reflectivity R:** The true scene quantity the despeckler must recover.
- **Speckle:** Coherent interference artifact; multiplicative in intensity: I = R · S.

### 2.2 Sentinel-1 Specifics
- C-band (5.4 GHz), 12-day repeat cycle
- Modes: IW (Interferometric Wide Swath), EW, SM
- SLC: complex, ~5×20 m resolution; GRD: detected, ~10×10 m
- Multi-temporal stacks: same scene, independent acquisitions → independent speckle realisations

### 2.3 Concepts to Distinguish
```
SLC pixel ~ complex Gaussian  →  intensity = |SLC|² ~ Gamma(1, R)
GRD pixel ~ L-look average    →  intensity ~ Gamma(L, R/L)
Log-intensity = log(I)        →  noise mean ≠ 0 (bias = ψ(L) − log L)
```

---

## 3. Self-Supervised Denoising Theory

### 3.1 Noise2Noise (Lehtinen et al., ICML 2018)
- Train with pairs of noisy observations of the same scene
- Loss minimiser equals conditional expectation E[y₂ | y₁]
- Requires: noise is **zero-mean** and **independent** across the pair
- **SAR violation:** log-speckle has non-zero mean → bias; pixels are spatially correlated → violates independence

### 3.2 Noise2Void / Blind-Spot Networks (Krull et al., CVPR 2019)
- Single noisy image; predict each pixel from its neighbours (blind spot in receptive field)
- Requires: noise is **pixel-independent** (spatially white)
- **SAR violation:** SLC speckle is correlated → need whitening pre-processing

### 3.3 MERLIN (Dalsasso et al., IEEE TGRS 2022)
- Uses real and imaginary parts of SLC as two independent noisy looks
- Closest prior work; this project must go beyond it via exact Gamma statistics + provable decorrelation

### 3.4 SAR2SAR and Speckle2Void
- SAR2SAR: multi-temporal pair training; assumes temporal independence
- Speckle2Void: blind-spot network adapted for SAR; baseline to beat

---

## 4. Deep Learning & Implementation

### 4.1 Architecture Skills
| Skill | Depth Required |
|---|---|
| U-Net encoder-decoder | Implementation-level |
| Skip connections | Implementation-level |
| Receptive field analysis | Understanding-level |
| Blind-spot masking in conv layers | Implementation-level |
| Batch normalisation vs. layer normalisation | Understanding-level |

### 4.2 PyTorch Skills
```python
# Key components needed:
torch.nn.Module          # Custom loss functions
torch.autograd           # Gradient verification
torch.fft                # Spectral whitening
DataLoader + Dataset     # Sentinel-1 patch loading
torch.optim.Adam         # Standard optimiser
AMP (torch.cuda.amp)     # Mixed precision for large patches
```

### 4.3 Custom Loss Implementation
You must implement two loss functions from scratch:
1. **Log-domain MSE with bias correction:** subtract ψ(L) − log L from target
2. **Gamma negative log-likelihood (intensity domain):**
   ```
   ℓ(r; I) = L · (log r + I/r)
   ```
   Verify: ∂ℓ/∂r = 0 at r = I → minimiser is reflectivity R

---

## 5. Evaluation & Metrics

### 5.1 Synthetic Data Metrics
- **PSNR** (Peak Signal-to-Noise Ratio): `10 · log10(MAX² / MSE)` in intensity domain
- **SSIM**: Structural similarity; use implementation from `skimage.metrics`

### 5.2 Real Data No-Reference Metrics
| Metric | What It Measures |
|---|---|
| ENL (Equivalent Number of Looks) | `(μ/σ)²` in homogeneous region; higher = better speckle suppression |
| Ratio image mean | Mean of I_noisy / I_despeckled; should be ≈ 1 (no radiometric bias) |
| Ratio image ENL | Should be ≈ 1 (despeckler shouldn't add structure) |
| Edge preservation index | Ratio of gradient magnitudes; higher = better detail retention |
| Radiometric bias | `E[R̂] / R`; should be ≈ 1 |

### 5.3 Homogeneous Region Selection
Use flat agricultural fields or calm water bodies in Sentinel-1 images; manually delineate ROIs for ENL computation.

---

## 6. Tools & Libraries

```
Python 3.10+
PyTorch 2.x + CUDA
numpy, scipy          # Gamma distribution, FFT, statistics
rasterio / GDAL       # Reading Sentinel-1 GeoTIFF/SAFE files
pyroSAR               # Sentinel-1 preprocessing pipeline
matplotlib            # Visualisation
scikit-image          # SSIM, edge detection
h5py                  # SEN12MS dataset loading
sentinelsat           # Copernicus API download
```

---

## 7. Skill Acquisition Path

```
Week 1  →  Gamma/log-Gamma distributions + digamma identities
Week 1  →  Noise2Noise theory; read MERLIN paper in full
Week 2  →  SAR basics; download and inspect one Sentinel-1 SLC scene
Week 2  →  Implement bias-corrected MSE loss; unit-test with synthetic data
Week 3  →  Autocorrelation modelling; implement spectral whitening
Week 3  →  Build blind-spot U-Net in PyTorch
Week 4  →  Gamma NLL loss; verify unbiasedness analytically and empirically
Week 4–6 → Training on synthetic + real Sentinel-1; evaluation suite
```
