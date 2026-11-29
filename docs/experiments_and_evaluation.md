# Experiments & Evaluation Protocol
## Project 06 — SAR Despeckling

---

## 1. Experiment Structure

```
Exp 1: Synthetic Benchmark
  → Controlled PSNR/SSIM evaluation with known ground truth

Exp 2: Real Sentinel-1 GRD (Multi-temporal)
  → Primary real-data result; no-reference metrics

Exp 3: Real Sentinel-1 SLC (Whitening validation)
  → Validates decorrelation claim; core technical contribution

Exp 4: TerraSAR-X (Cross-sensor generalisation)
  → Tests generalisability; compares against MERLIN test set

Exp 5: Ablation Study
  → Isolates each contribution (bias correction, Gamma NLL, whitening)
```

---

## 2. Experiment 1 — Synthetic Benchmark

### 2.1 Setup

| Item | Specification |
|---|---|
| Clean images | SEN12MS Sentinel-2 patches (256×256), winter season, N=500 |
| Speckle model | Multiplicative Gamma: I = R · S, S ~ Γ(L, 1/L) |
| Looks L tested | L ∈ {1, 2, 4} |
| Train/val/test split | 400 / 50 / 50 patches |
| Patch normalisation | Per-patch min-max to [0,1] |

### 2.2 Baselines

| Method | Type | Reference |
|---|---|---|
| SAR-BM3D | Classical | Parrilli et al., IEEE TGRS 2012 |
| PPB | Classical | Deledalle et al. |
| SAR-CNN | Supervised CNN | Chierchia et al., IGARSS 2017 |
| MERLIN | Self-supervised | Dalsasso et al., IEEE TGRS 2022 |
| SAR2SAR | Self-supervised | Dalsasso et al., IEEE JSTARS 2021 |
| Speckle2Void | Self-supervised | Molini et al., IEEE TGRS 2022 |
| **Ours** | Self-supervised (Gamma NLL + whitening) | This paper |

### 2.3 Metrics

```python
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import numpy as np

def evaluate_synthetic(R_hat, R_true):
    """
    R_hat, R_true: float32 arrays, same shape, normalised to [0,1]
    """
    psnr = peak_signal_noise_ratio(R_true, R_hat, data_range=1.0)
    ssim = structural_similarity(R_true, R_hat, data_range=1.0)
    return {'PSNR': psnr, 'SSIM': ssim}
```

### 2.4 Expected Results Table (Paper Table 1)

```
Method         | L=1 PSNR | L=1 SSIM | L=4 PSNR | L=4 SSIM
---------------|----------|----------|----------|----------
Noisy input    |   XX.X   |   0.XXX  |   XX.X   |   0.XXX
SAR-BM3D       |   XX.X   |   0.XXX  |   XX.X   |   0.XXX
SAR-CNN        |   XX.X   |   0.XXX  |   XX.X   |   0.XXX
MERLIN         |   XX.X   |   0.XXX  |   XX.X   |   0.XXX
SAR2SAR        |   XX.X   |   0.XXX  |   XX.X   |   0.XXX
Speckle2Void   |   XX.X   |   0.XXX  |   XX.X   |   0.XXX
Ours           |   XX.X†  |   0.XXX† |   XX.X†  |   0.XXX†
† Best self-supervised; ‡ Requires clean reference
```

---

## 3. Experiment 2 — Real Sentinel-1 GRD

### 3.1 Scene Selection

| Scene | Region | Mode | Acquisitions | Purpose |
|---|---|---|---|---|
| S1 | Po Valley, Italy | IW GRD | 15 | Agriculture; ENL evaluation |
| S2 | Lake Constance | IW GRD | 12 | Water; ENL ground truth |
| S3 | Frankfurt urban | IW GRD | 10 | Edge preservation |
| S4 | Amazon forest | IW GRD | 10 | Texture preservation |
| T1 (test) | Tuscany | IW GRD | 8 | Held-out test scene |
| T2 (test) | Singapore | IW GRD | 8 | Urban held-out |

### 3.2 Training Protocol

```
1. Download all acquisitions for training scenes S1–S4
2. Preprocess: calibrate → terrain correct → export float32 GeoTIFF
3. Extract 256×256 patches with 128-pixel stride
4. Use first acquisition as y₁, second as y₂ (N2N pair)
   OR use Speckle2Void single-image mode
5. Train for 100 epochs; validate on S1 val subset
6. Evaluate on T1, T2 (never seen during training)
```

### 3.3 No-Reference Metrics

```python
import numpy as np
from scipy.ndimage import sobel

class SAREvaluator:
    def __init__(self, homogeneous_roi, edge_roi):
        """
        homogeneous_roi: array from flat region (water/agriculture)
        edge_roi:        array containing clear edges (urban/field boundary)
        """
        self.hom = homogeneous_roi
        self.edge = edge_roi
    
    def enl(self, arr):
        """Equivalent Number of Looks."""
        mu, sig2 = arr.mean(), arr.var()
        return mu**2 / sig2
    
    def ratio_image_stats(self, noisy, despeckled):
        """Statistics of I_noisy / I_despeckled."""
        ratio = noisy / (despeckled + 1e-8)
        return {
            'mean':  ratio.mean(),       # should be ≈ 1
            'std':   ratio.std(),
            'ENL':   self.enl(ratio)     # should be ≈ 1
        }
    
    def edge_preservation(self, noisy, despeckled):
        def grad_mag(img):
            return np.sqrt(sobel(img, axis=0)**2 + sobel(img, axis=1)**2)
        return grad_mag(despeckled).sum() / (grad_mag(noisy).sum() + 1e-8)
    
    def radiometric_bias(self, noisy_hom, despeckled_hom):
        return despeckled_hom.mean() / noisy_hom.mean()
    
    def full_report(self, noisy, despeckled):
        return {
            'ENL_noisy':         self.enl(noisy[self.hom]),
            'ENL_despeckled':    self.enl(despeckled[self.hom]),
            'ENL_ratio':         self.ratio_image_stats(noisy, despeckled)['ENL'],
            'Ratio_mean':        self.ratio_image_stats(noisy, despeckled)['mean'],
            'EPI':               self.edge_preservation(noisy, despeckled),
            'RadiometricBias':   self.radiometric_bias(noisy[self.hom], despeckled[self.hom]),
        }
```

### 3.4 Expected Results Table (Paper Table 2)

```
Method        | ENL↑  | Ratio_mean | ENL_ratio↑ | EPI↑  | RadBias
--------------|-------|------------|------------|-------|--------
Noisy input   |  1.0  |    1.00    |    —       |  1.00 |  1.00
SAR-BM3D      | XX.X  |    X.XX    |   X.XX     |  0.XX |  X.XX
MERLIN        | XX.X  |    X.XX    |   X.XX     |  0.XX |  X.XX
SAR2SAR       | XX.X  |    X.XX    |   X.XX     |  0.XX |  X.XX
Speckle2Void  | XX.X  |    X.XX    |   X.XX     |  0.XX |  X.XX
Ours          | XX.X† |    X.XX†   |   X.XX†    |  0.XX |  X.XX
```

---

## 4. Experiment 3 — Whitening Validation (SLC)

### 4.1 Purpose

Verify that spectral whitening approximately restores pixel independence — this is the theoretical backbone of Theorem 3.

### 4.2 Protocol

```python
import numpy as np
import matplotlib.pyplot as plt

def compute_autocorrelation_2d(patch: np.ndarray, max_lag: int = 20):
    """Compute normalised 2D autocorrelation of intensity patch."""
    mu = patch.mean()
    centered = patch - mu
    var = (centered**2).mean()
    
    autocorr = np.zeros((2*max_lag+1, 2*max_lag+1))
    H, W = patch.shape
    for dy in range(-max_lag, max_lag+1):
        for dx in range(-max_lag, max_lag+1):
            shifted = np.roll(np.roll(centered, dy, axis=0), dx, axis=1)
            autocorr[dy+max_lag, dx+max_lag] = (centered * shifted).mean() / var
    return autocorr

# Measure correlation before and after whitening
raw_slc = load_slc_patch(...)
I_raw = np.abs(raw_slc)**2

I_whitened = spectral_whitening(raw_slc)

corr_before = compute_autocorrelation_2d(I_raw)
corr_after  = compute_autocorrelation_2d(I_whitened)

# Paper figure: show corr_before and corr_after as heatmaps
# Key result: corr_after[center ± 1] should be near 0
```

### 4.3 Metric: Correlation Reduction Ratio

```
CRR = (1 − |corr_after(Δ=1)|) / (1 − |corr_before(Δ=1)|)

CRR → 1 means whitening fully removed neighbour correlation
CRR < 1 means partial reduction (acceptable if <0.1 residual)
```

---

## 5. Experiment 4 — TerraSAR-X Cross-Sensor

### 5.1 Setup
- Use MERLIN published test stacks (TerraSAR-X, 1–3 m resolution)
- Apply model trained on Sentinel-1 **without fine-tuning** (zero-shot)
- Also fine-tune on 2 TerraSAR-X scenes and re-evaluate

### 5.2 Metrics
Same as Experiment 2. Compare directly against MERLIN's published numbers on the same images.

---

## 6. Ablation Study

### 6.1 Ablation Table Design

```
Variant | Whitening | Loss Function         | PSNR(L=1) | ENL(real)
--------|-----------|------------------------|-----------|----------
A1      |     ✓     | Gamma NLL             |   best    |   best    ← Ours
A2      |     ✓     | Bias-corrected MSE    |   -0.X    |   -X.X
A3      |     ✗     | Gamma NLL             |   -X.X    |   -X.X
A4      |     ✗     | Standard N2N MSE      |   worst   |   worst
A5      |     ✓     | Gamma NLL (intensity) |   ±0.X    |   ±X.X
```

### 6.2 Bias Verification Experiment

Explicitly verify Theorem 1 and Theorem 2 empirically:

```python
# Generate 1000 synthetic pairs
R = np.ones((256, 256))   # unit reflectivity
L = 1

predictions_standard   = []
predictions_corrected  = []
predictions_gamma_nll  = []

for _ in range(1000):
    I1, I2 = generate_paired_looks(R, L)
    y1, y2 = np.log(I1), np.log(I2)
    
    # Train minimal 1-layer network on each loss...
    # Record E[R̂] after convergence

bias_standard  = np.mean(predictions_standard) / 1.0   # should be != 1
bias_corrected = np.mean(predictions_corrected) / 1.0  # should be ≈ 1
bias_gamma_nll = np.mean(predictions_gamma_nll) / 1.0  # should be ≈ 1

print(f"Standard N2N bias:    {bias_standard:.4f}")
print(f"Corrected MSE bias:   {bias_corrected:.4f}")
print(f"Gamma NLL bias:       {bias_gamma_nll:.4f}")
```

---

## 7. Figures for the Paper

| Figure | Content | Location in Paper |
|---|---|---|
| Fig 1 | Speckle statistics: Gamma PDF, log-speckle histogram vs. theory | §II (Model) |
| Fig 2 | Whitening effect: autocorrelation before/after (2D heatmap) | §III (Method) |
| Fig 3 | Architecture diagram (U-Net with blind-spot notation) | §III (Method) |
| Fig 4 | Synthetic visual comparison: noisy → baselines → ours | §IV (Experiments) |
| Fig 5 | Real Sentinel-1 visual: detail crop with ratio image | §IV (Experiments) |
| Fig 6 | Ablation bar chart: ENL and PSNR by variant | §IV (Ablation) |
| Fig 7 | Radiometric bias scatter plot: E[R̂]/R across ROIs | §IV (Experiments) |

---

## 8. Compute Requirements

| Task | Hardware | Estimated Time |
|---|---|---|
| Synthetic training (Exp 1) | 1× A100 or V100 | 4–6 hours |
| Sentinel-1 GRD training (Exp 2) | 1× A100 | 12–18 hours |
| SLC whitening experiments (Exp 3) | CPU | 2–4 hours |
| Baseline reproductions | Varies | 8–10 hours total |
| All ablations (5×) | 1× A100 | 20–30 hours |
| **Total** | | **~2–3 GPU-days** |

---

## 9. Reproducibility Checklist

Before paper submission, verify:
- [ ] Fixed random seed (`torch.manual_seed(42)`, `np.random.seed(42)`)
- [ ] All baselines run with their published hyperparameters
- [ ] ENL computed on same manually annotated ROIs for all methods
- [ ] Radiometric bias reported on ≥ 2 independent homogeneous regions
- [ ] Code pushes to GitHub with README and conda `environment.yml`
- [ ] All Sentinel-1 scene IDs listed in appendix for reproducibility
