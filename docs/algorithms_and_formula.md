# Algorithms & Formulae
## Project 06 — SAR Despeckling Mathematical Core

---

## 1. The SAR Speckle Model

### 1.1 Intensity Domain

The observed intensity image I is the product of true scene reflectivity R and speckle S:

```
I = R · S

where S ~ Γ(L, 1/L)   (shape=L, scale=1/L)
```

**Gamma distribution facts:**
```
E[S]   = 1              (speckle is mean-preserving in intensity)
Var[S] = 1/L            (variance decreases with more looks)
PDF:   f(s) = (L^L / Γ(L)) · s^(L-1) · exp(-L·s)   for s > 0
```

### 1.2 Log-Intensity Domain

Taking the logarithm:
```
y = log I = log R + log S = log R + s

where s = log S
```

**Key statistics of log-speckle s:**
```
E[s]    = ψ(L) − log L         ← NON-ZERO (digamma bias)
Var[s]  = ψ₁(L)                ← polygamma of order 1

ψ(L)  = digamma function = d/dL [log Γ(L)]
ψ₁(L) = trigamma function = d²/dL² [log Γ(L)]
```

**Numerical values for common L:**
| L | ψ(L) − log L | ψ₁(L) |
|---|---|---|
| 1 | −γ ≈ −0.5772 | π²/6 ≈ 1.6449 |
| 2 | 0.5 − log 2 ≈ −0.1931 | π²/6 − 1 ≈ 0.6449 |
| 4 | 11/12 − log 4 ≈ −0.4680 → needs exact computation | varies |

```python
from scipy.special import digamma, polygamma
import numpy as np

def log_speckle_bias(L):
    return digamma(L) - np.log(L)

def log_speckle_variance(L):
    return polygamma(1, L)   # trigamma
```

---

## 2. Noise2Noise Loss — Bias Problem & Correction

### 2.1 Standard N2N Loss

Given two independent noisy observations y₁, y₂ of the same scene:
```
L_N2N(f) = E[‖f(y₁) − y₂‖²]
```

**Minimiser derivation:**
```
δL_N2N/δf = 2·E[f(y₁) − y₂ | y₁] = 0

⟹  f*(y₁) = E[y₂ | y₁]
           = E[log R + s₂ | y₁]
           = log R + E[s₂]        (s₂ independent of y₁)
           = log R + (ψ(L) − log L)
```

**Problem:** The minimiser is NOT log R — it is biased by the digamma constant.

### 2.2 Bias-Corrected Log-Domain Loss

**Theorem 1 (Log-domain unbiasedness):**
Define the corrected loss:
```
L_corr(f) = E[‖f(y₁) − y₂‖²]   with target ỹ₂ = y₂ − (ψ(L) − log L)

Equivalently:
L_corr(f) = E[‖f(y₁) − y₂ + ψ(L) − log L‖²]
```

Then f* = argmin L_corr satisfies f*(y₁) = log R.

**Proof sketch:**
```
E[f(y₁) − y₂ + c | y₁] = 0   at f* = y₁

⟹  f*(y₁) = E[y₂] − c = (log R + ψ(L) − log L) − (ψ(L) − log L) = log R  ✓
```

**Implementation:**
```python
def bias_corrected_mse_loss(pred_log_r, noisy_log_i2, L):
    """
    pred_log_r: network output f(y1), shape (B,1,H,W)
    noisy_log_i2: second look log I2, shape (B,1,H,W)
    L: number of looks (scalar)
    """
    from scipy.special import digamma
    import numpy as np
    import torch
    
    bias = digamma(L) - np.log(L)   # scalar, negative for all L
    corrected_target = noisy_log_i2 - bias
    return torch.mean((pred_log_r - corrected_target) ** 2)
```

---

## 3. Gamma NLL Loss — Intensity Domain

### 3.1 Derivation

Given I ~ Gamma(L, R/L) with mean R, the negative log-likelihood is:

```
−log p(I; r) = −L·log(L) + log Γ(L) + L·log(r) + L·I/r − (L−1)·log(I)

Dropping constants (terms not depending on r):
ℓ(r; I) = L·(log r + I/r)
```

**Theorem 2 (Intensity-domain unbiasedness):**
The minimiser of E[ℓ(r; I)] with respect to r is r* = R.

**Proof:**
```
∂ℓ/∂r = L·(1/r − I/r²) = 0
⟹  r* = I

E_I[r* = I] = E[I] = R   (since E[S] = 1)   ✓
```

**Implementation:**
```python
def gamma_nll_loss(pred_r, noisy_I, L):
    """
    pred_r:   network output in intensity domain (apply exp if output is log)
    noisy_I:  observed intensity I1 or I2
    L:        number of looks
    """
    import torch
    # Clamp for numerical stability
    pred_r = torch.clamp(pred_r, min=1e-6)
    noisy_I = torch.clamp(noisy_I, min=1e-6)
    
    loss = L * (torch.log(pred_r) + noisy_I / pred_r)
    return torch.mean(loss)
```

### 3.2 Connection to Fisher-Tippett

In the log domain, log(I) follows a Fisher-Tippett distribution. The Gamma NLL in intensity is equivalent to a specific weighted loss in log domain, providing a bridge between the two formulations.

---

## 4. Speckle Correlation Model

### 4.1 Source of Correlation

SLC speckle is correlated because the SAR system's point-spread function (PSF) h(x) smears complex returns across adjacent pixels:

```
z(x) = ∫ g(x') · h(x − x') dx'   (complex-valued)

where g(x) is the complex scene reflectance (white process)
```

The intensity speckle autocorrelation is:
```
R_S(Δx) = Cov[S(x), S(x+Δx)] = |∫ H(f)|² · e^(j2πfΔx) df|²
```

where H(f) is the Fourier transform of h(x).

**For Sentinel-1 (IW mode), the PSF is approximately:**
```
h(x) ≈ sinc(B_az · x / v)   in azimuth
h(r) ≈ sinc(B_rg · r / c)   in range

B_az ≈ 300 Hz (azimuth bandwidth)
B_rg ≈ 56.5 MHz (range bandwidth)
```

### 4.2 Spectral Whitening Algorithm

**Algorithm 1: Spectral Whitening of SLC Patches**

```
Input:  Complex SLC patch z, shape (H, W)
Output: Whitened patch z_w with approximately flat power spectrum

1. Compute 2D FFT:
   Z = FFT2(z)

2. Estimate power spectral density:
   P(f) = |Z(f)|²   (or smooth with Gaussian kernel for stability)

3. Whitening filter:
   W(f) = 1 / sqrt(P(f) + ε)   where ε = 1e-6 (regularisation)

4. Apply filter:
   Z_w = Z · W

5. Inverse FFT:
   z_w = IFFT2(Z_w)

6. Intensity image:
   I_w = |z_w|²

Output: I_w has approximately white (spatially independent) speckle
```

```python
import numpy as np

def spectral_whitening(slc_patch: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Whiten SLC complex patch to decorrelate speckle.
    
    Args:
        slc_patch: Complex64 array, shape (H, W)
        eps: Regularisation constant
    Returns:
        intensity: Float32 array, shape (H, W), whitened intensity
    """
    Z = np.fft.fft2(slc_patch)
    P = np.abs(Z) ** 2
    
    # Smooth PSD estimate (Welch-like)
    from scipy.ndimage import gaussian_filter
    P_smooth = gaussian_filter(P, sigma=3.0) + eps
    
    W = 1.0 / np.sqrt(P_smooth)
    Z_w = Z * W
    
    z_w = np.fft.ifft2(Z_w)
    I_w = np.abs(z_w) ** 2
    return I_w.astype(np.float32)
```

**Theorem 3 (Approximate independence after whitening):**
After spectral whitening, the correlation between neighbouring pixels satisfies:
```
|Cov[S_w(x), S_w(x+Δx)]| ≤ ε_corr   for |Δx| ≥ 1 pixel

where ε_corr → 0 as the PSD estimate P̂ → P (true PSD)
```
*Proof:* By the Wiener-Khinchin theorem, dividing by the PSD flattens the spectrum, making the autocorrelation a Dirac delta (white noise). With finite-sample PSD estimation, the residual is bounded by the PSD estimation error.

---

## 5. Sub-Pixel Sampling for Blind-Spot Training

For SLC images where correlation extends beyond 1 pixel, use sub-sampling:

**Algorithm 2: Correlated SLC to Independent Look Pairs**

```
1. Take complex SLC patch z, shape (H, W)
2. Split into 2×2 sub-pixel grid:
   z₀₀ = z[0::2, 0::2]   # even rows, even cols  → shape (H/2, W/2)
   z₀₁ = z[0::2, 1::2]   # even rows, odd cols
   z₁₀ = z[1::2, 0::2]   # odd rows, even cols
   z₁₁ = z[1::2, 1::2]   # odd rows, odd cols

3. Compute two look pairs:
   I₁ = |z₀₀|²   (or combine z₀₀, z₁₁ via MERLIN-style complex split)
   I₂ = |z₀₁|²

4. Approximate independence: adjacent sub-sampled pixels are
   separated by 2× the original spacing, reducing correlation
   from ~1 pixel to ~0 pixels for most SAR modes.
```

---

## 6. Radiometric Bias Metric

After training, verify the network preserves mean backscatter:

```
Bias = E[R̂] / R

where R̂ = network output (despeckled reflectivity estimate)
      R  = true reflectivity (known for synthetic; estimated for real)
```

**For real data (homogeneous region):**
```python
def radiometric_bias(despeckled_roi, noisy_roi):
    """
    Estimate radiometric bias on a homogeneous region.
    
    For a homogeneous region: E[I] = R (true reflectivity)
    So R_estimated ≈ mean(noisy_roi)
    """
    R_hat = despeckled_roi.mean()
    R_true = noisy_roi.mean()   # unbiased estimate of R
    return R_hat / R_true       # should be ≈ 1.0
```

---

## 7. Evaluation Metrics — Formulae

### 7.1 PSNR (synthetic only)
```
PSNR(R, R̂) = 10 · log₁₀(MAX² / MSE)

where MSE = (1/N) · Σ (R̂ᵢ − Rᵢ)²
      MAX  = maximum value of R (e.g., 1.0 for normalised intensity)
```

### 7.2 Equivalent Number of Looks (ENL)
```
ENL = μ² / σ²

where μ = mean intensity over homogeneous ROI
      σ² = variance of intensity over same ROI

Theoretical: ENL_max = L (the true number of looks)
Better despeckler → higher ENL (more speckle suppressed)
```

### 7.3 Ratio Image Metric
```
ρ = I_noisy / I_despeckled

Should satisfy: E[ρ] ≈ 1   (no radiometric bias)
               Var[ρ] ≈ 1/L (consistent with speckle)
               ENL(ρ) ≈ 1   (no spatial structure introduced)
```

### 7.4 Edge Preservation Index (EPI)
```
EPI = Σ |∇ R̂| / Σ |∇ R|

where ∇ is the image gradient (Sobel or Prewitt operator)
Values close to 1 indicate good edge preservation
Values < 1 indicate over-smoothing
```

```python
from scipy.ndimage import sobel
import numpy as np

def edge_preservation_index(despeckled, reference):
    """reference is noisy or clean ground-truth image"""
    def gradient_magnitude(img):
        gx = sobel(img, axis=1)
        gy = sobel(img, axis=0)
        return np.sqrt(gx**2 + gy**2)
    
    grad_desp = gradient_magnitude(despeckled)
    grad_ref  = gradient_magnitude(reference)
    return grad_desp.sum() / (grad_ref.sum() + 1e-8)
```

---

## 8. Summary Table of Loss Functions

| Loss | Domain | Minimiser | Requires |
|---|---|---|---|
| Standard N2N MSE | Log | log R + ψ(L)−log L (biased) | Paired looks |
| Bias-corrected N2N MSE | Log | log R (unbiased) ✓ | Paired looks + known L |
| Gamma NLL | Intensity | R (unbiased) ✓ | Paired looks + known L |
| Speckle2Void NLL | Intensity | R (approximately) | Single image, whitening |

**Recommended:** Use Gamma NLL as primary loss; bias-corrected MSE as ablation.
