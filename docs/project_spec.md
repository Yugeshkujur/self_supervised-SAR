# Project Specification
## CS1503 — Problem 06: Self-Supervised SAR Despeckling
### NIT Jamshedpur

---

## 1. Project Identity

| Field | Detail |
|---|---|
| **Title** | Self-Supervised SAR Despeckling with Exact Gamma-Statistics: Unbiased Losses for Correlated Speckle |
| **Course** | CS1503, NIT Jamshedpur |
| **Problem Number** | 06 |
| **Domain** | Remote Sensing (SAR), Self-Supervised Deep Learning |
| **Target Venues** | IEEE TGRS (primary) · IEEE GRSL · IGARSS · ICIP · IEEE JSTARS |
| **Paper Length** | 8–10 pages, IEEE two-column format |

---

## 2. The Core Problem

### 2.1 Why Radar Images Are Noisy

Synthetic Aperture Radar (SAR) images are corrupted by **multiplicative speckle** — a coherent interference pattern that arises from the coherent nature of radar illumination. Unlike additive Gaussian noise (found in optical sensors), speckle follows a precise statistical law:

```
Intensity:     I = R · S,    S ~ Gamma(L, 1/L)
Log-intensity: y = log I = log R + s,  E[s] = ψ(L) − log L ≠ 0
```

This non-zero log-domain mean is the **central problem** this paper addresses.

### 2.2 Why Self-Supervised

Clean SAR images do not exist — there is no way to observe the true reflectivity R without speckle. Supervised training is impossible on real data. Self-supervised methods (Noise2Noise, Noise2Void) train only on noisy images but require:

1. **Zero-mean noise** — violated because E[log S] = ψ(L) − log L ≠ 0.
2. **Spatially independent noise** — violated because SLC speckle is correlated by the sensor PSF.

### 2.3 This Paper's Contribution

Three provable fixes:

| Contribution | Technical Content |
|---|---|
| **C1: Bias-corrected loss** | Exact debiasing constant; corrected N2N MSE whose minimiser is log R |
| **C2: Gamma NLL loss** | Intensity-domain loss whose minimiser is exactly R |
| **C3: Whitening decorrelation** | Spectral whitening of SLC data; provable bound on residual correlation |

---

## 3. Formal Problem Statement

**Input:** Observed SAR intensity image I where:
```
I = R · S
S ~ Gamma(L, 1/L)   (independent for independent looks)
```

**Goal:** Design a loss function L(f) such that:
```
f* = argmin L(f)  satisfies  f*(y) = R  (or log R in log domain)
```
using only noisy observations — no clean ground truth.

**Constraint:** The loss must remain valid when speckle is spatially correlated (SLC images).

---

## 4. Three Mathematical Results

### Result 1: Log-Domain Bias
```
The minimiser of E‖f(y₁) − y₂‖² is:
   f*(y₁) = E[y₂|y₁] = log R + ψ(L) − log L  ≠  log R

The bias is exactly: ψ(L) − log L  (always negative for L ≥ 1)
```

### Result 2: Gamma NLL Unbiasedness
```
The loss ℓ(r; I) = L(log r + I/r) has minimiser r* = R.
Proof: ∂ℓ/∂r = L(1/r − I/r²) = 0 ⟹ r* = I; E[I] = R.  □
```

### Result 3: Whitening Restores Independence
```
After spectral whitening by W(f) = 1/√P(f):
|Cov[S_w(x), S_w(x+Δx)]| ≤ ε  for |Δx| ≥ 1

where ε → 0 as PSD estimate P̂ → P (true PSD).
```

---

## 5. Architecture Specification

| Component | Specification |
|---|---|
| Base model | U-Net with 4 encoder + 4 decoder levels |
| Blind-spot | 4-directional shifted convolutions in encoder input |
| Channels | 64 → 128 → 256 → 512 (encoder); reverse (decoder) |
| Skip connections | Concatenate encoder to decoder |
| Output activation | Softplus (ensures positive reflectivity estimate) |
| Total parameters | ~8 M |

---

## 6. Training Configuration

| Parameter | Value |
|---|---|
| Patch size | 256 × 256 pixels |
| Batch size | 16 |
| Optimiser | Adam, lr=1e-4 |
| Schedule | CosineAnnealingLR, T_max=100 |
| Epochs | 100 (early stop patience=15) |
| Augmentation | Random flip H/V, random rotate 90° |
| Primary loss | Gamma NLL |
| Secondary loss | Bias-corrected MSE (ablation) |

---

## 7. Datasets

| Dataset | Role | Size |
|---|---|---|
| Sentinel-1 SLC/GRD | Training + evaluation | Free, Copernicus |
| SEN12MS | Synthetic ground truth | ~421 GB (use subset) |
| TerraSAR-X / MERLIN stacks | Cross-sensor test | Contact MERLIN authors |
| Synthetic speckle | Controlled PSNR evaluation | Generated locally |

---

## 8. Evaluation Protocol

### Synthetic Data
- PSNR and SSIM against known R
- Test for L ∈ {1, 2, 4} looks

### Real SAR Data (no-reference)
- Equivalent Number of Looks (ENL) in homogeneous regions
- Ratio image statistics: mean ≈ 1, ENL ≈ 1
- Edge Preservation Index (EPI)
- Radiometric bias: E[R̂]/R

### Baselines
SAR-BM3D · PPB · SAR-CNN · MERLIN · SAR2SAR · Speckle2Void

---

## 9. Novelty Statement

This paper goes beyond MERLIN (the closest prior work) in two ways:

1. **Exact Gamma NLL loss** — MERLIN uses the real/imaginary SLC split and an approximate loss. This paper derives the exact Gamma NLL and proves it is unbiased for any L.

2. **Provable decorrelation bound** — MERLIN acknowledges correlation but does not provide a theorem bounding residual correlation after whitening. This paper does.

The combination of exact statistical loss + provable decorrelation + Sentinel-1 experiments constitutes a complete, publishable contribution.

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| Close paper on arXiv | Search monthly; adjust angle if needed |
| MERLIN already has Gamma NLL | Verify by reading code; if so, focus on whitening theorem |
| No clean ground truth on real SAR | Standard practice; use ENL and ratio metrics |
| SLC preprocessing complexity | Use pyroSAR + SNAP; test on small area first |

---

## 11. File Structure (Repository)

```
sar_despeckling/
├── README.md
├── environment.yml
├── data/
│   ├── download_s1.py
│   ├── preprocess_s1.py
│   └── sar_dataset.py
├── model/
│   ├── model.py              # Blind-spot U-Net
│   └── blind_spot.py         # BlindSpotConv2d
├── losses/
│   ├── gamma_nll.py
│   └── bias_corrected_mse.py
├── whitening/
│   └── spectral_whitening.py
├── metrics/
│   └── metrics.py            # PSNR, SSIM, ENL, EPI, radiometric bias
├── train.py
├── evaluate.py
├── configs/
│   └── default.yaml
├── experiments/
│   ├── synthetic/
│   ├── real_s1/
│   └── ablation/
└── paper/
    └── figures/
```

---

## 12. References (Canonical)

1. Goodman, J.W. (1976). Some fundamental properties of speckle. JOSA 66(11).
2. Argenti et al. (2013). A tutorial on speckle reduction in SAR images. IEEE GRSM 1(3).
3. Lehtinen et al. (2018). Noise2Noise: Learning image restoration without clean data. ICML.
4. Krull et al. (2019). Noise2Void. CVPR.
5. Dalsasso et al. (2022). MERLIN. IEEE TGRS 60.
6. Dalsasso et al. (2021). SAR2SAR. IEEE JSTARS 14.
7. Molini et al. (2022). Speckle2Void. IEEE TGRS 60.
8. Parrilli et al. (2012). SAR-BM3D. IEEE TGRS 50(2).
9. Chierchia et al. (2017). SAR-CNN. IGARSS.

> Confirm all volume/page numbers before submission. Dataset links: https://dataspace.copernicus.eu · https://mediatum.ub.tum.de/1474000
