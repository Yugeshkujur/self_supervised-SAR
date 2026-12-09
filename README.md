# Self-Supervised SAR Despeckling with Exact Gamma-Statistics

**CS1503 · NIT Jamshedpur · Project 06**  
Target venues: IEEE TGRS · IEEE GRSL · IGARSS · ICIP · IEEE JSTARS

---

## Overview

This repository implements a self-supervised SAR image despeckling framework with **exact Gamma-statistical loss functions** and **provable speckle decorrelation**, addressing two fundamental violations of standard Noise2Noise assumptions on real SAR data:

1. **Non-zero log-speckle mean** — log-intensity speckle has bias `ψ(L) − log L ≠ 0`.
2. **Spatially correlated speckle** — SLC speckle is correlated by the sensor's PSF.

### Three Contributions

| Contribution | Technical Content |
|---|---|
| **C1: Bias-corrected MSE** | Exact debiasing constant; corrected N2N MSE whose minimiser is `log R` |
| **C2: Gamma NLL loss** | Intensity-domain loss whose minimiser is exactly `R` |
| **C3: Spectral whitening** | Decorrelation of SLC data with provable bound on residual correlation |

---

## Repository Structure

```
self_supervised-SAR/
├── docs/                        # Project documentation
│   ├── prd.md                   # Product Requirements Document
│   ├── project_spec.md          # Technical specification
│   ├── algorithms_and_formula.md
│   ├── model_architecture.md
│   ├── experiments_and_evaluation.md
│   ├── implementation_plan.md
│   ├── dataset.md
│   └── skills.md
├── skills/                      # Agent skills
├── sar_despeckling/             # Main Python package
│   ├── losses/
│   │   ├── gamma_nll.py         # Gamma NLL loss (Theorem 2)
│   │   └── bias_corrected_mse.py # Bias-corrected MSE (Theorem 1)
│   ├── whitening/
│   │   └── spectral_whitening.py # Spectral whitening (Theorem 3)
│   ├── model/
│   │   ├── blind_spot.py        # BlindSpotConv2d
│   │   └── model.py             # SARDespeckleUNet
│   ├── metrics/
│   │   └── metrics.py           # PSNR, SSIM, ENL, EPI, radiometric bias
│   └── data/
│       ├── synthetic.py         # Gamma speckle generator
│       ├── sar_dataset.py       # PyTorch Dataset classes
│       └── patch_extractor.py   # GeoTIFF → .npy patch extraction
├── configs/
│   ├── default.yaml             # Main experiment (Gamma NLL + whitening)
│   ├── ablation_a2.yaml         # Bias-corrected MSE
│   ├── ablation_a3.yaml         # No whitening
│   └── ablation_a4.yaml         # Standard N2N MSE (baseline)
├── tests/
│   ├── test_losses.py           # Mathematical unbiasedness tests
│   ├── test_model.py            # Architecture + blind-spot tests
│   ├── test_whitening.py        # Decorrelation tests
│   ├── test_metrics.py          # Metric formula tests
│   └── test_synthetic.py        # Speckle generator tests
├── train.py                     # Training script
├── evaluate.py                  # Evaluation script
└── environment.yml              # Conda environment
```

---

## Setup

```bash
conda env create -f environment.yml
conda activate sar-despeckling
```

---

## Quick Start

### 1. Run all tests (verify installation)

```bash
pytest tests/ -q --tb=short
```

### 2. Generate benchmark synthetic data & train

```bash
# Generate synthetic clean reflectivity patches (train/val/test)
python scripts/generate_synthetic_data.py

# Quick verification run (< 1 minute on Mac)
python train.py --config configs/quickstart.yaml

# Full training run (Gamma NLL + whitening)
python train.py --config configs/default.yaml
```

### 3. Train ablation variants

```bash
python train.py --config configs/ablation_a2.yaml   # bias-corrected MSE
python train.py --config configs/ablation_a3.yaml   # no whitening
python train.py --config configs/ablation_a4.yaml   # standard MSE
```

### 4. Evaluate a trained model

```bash
python evaluate.py \
    --checkpoint checkpoints/gamma_nll__L1__ws1__seed42/best.pt \
    --clean-dir data/processed/patches/clean_test \
    --L 1 \
    --output results/gamma_nll_L1.json
```

### 5. Open the Results Dashboard

```bash
cd dashboard
npm install        # first time only
npm run dev        # opens Vite server at http://localhost:5173
```

To verify or serve a production build:

```bash
npm run typecheck
npm run lint
npm test
npm run build
npm run preview
```

---

## Mathematical Foundations

### Theorem 1 — Log-domain bias

The minimiser of the standard N2N MSE in log-intensity is:
$$f^*(y_1) = \mathbb{E}[y_2 \mid y_1] = \log R + \underbrace{\psi(L) - \log L}_{\text{digamma bias}}$$

The bias is always negative for $L \geq 1$. The bias-corrected loss subtracts this constant from the target, restoring $f^* = \log R$.

### Theorem 2 — Gamma NLL unbiasedness

The loss $\ell(r; I) = L(\log r + I/r)$ has minimiser $r^* = R$:
$$\frac{\partial \ell}{\partial r} = L\left(\frac{1}{r} - \frac{I}{r^2}\right) = 0 \implies r^* = I; \quad \mathbb{E}[I] = R \checkmark$$

### Theorem 3 — Whitening restores independence

After dividing by $\sqrt{\hat{P}(f)}$ in frequency space:
$$|\text{Cov}[S_w(x), S_w(x + \Delta x)]| \leq \varepsilon_\text{corr} \to 0 \text{ as } \hat{P} \to P$$

---

## Datasets

| Dataset | Access | Role |
|---|---|---|
| Sentinel-1 SLC/GRD | [Copernicus](https://dataspace.copernicus.eu) | Primary training + evaluation |
| SEN12MS | [TUM mediaTUM](https://mediatum.ub.tum.de/1474000) | Synthetic benchmark |
| TerraSAR-X (MERLIN) | Contact MERLIN authors | Cross-sensor test |

See [`docs/dataset.md`](docs/dataset.md) for preprocessing instructions.

---

## Baselines

SAR-BM3D · PPB · SAR-CNN · MERLIN · SAR2SAR · Speckle2Void

---

## Reproducibility

```bash
# Fixed seed in every training run (seed=42)
python train.py --config configs/default.yaml --seed 42
```

All Sentinel-1 scene IDs used in experiments are listed in `experiments/real_s1/scene_ids.txt`.

---

## Citation

```
@inproceedings{project06_2026,
  title   = {Self-Supervised SAR Despeckling with Exact Gamma-Statistics},
  author  = {...},
  year    = {2026},
  note    = {NIT Jamshedpur CS1503 Project 06}
}
```

---

## References

1. Goodman, J.W. (1976). Some fundamental properties of speckle. JOSA 66(11).
2. Lehtinen et al. (2018). Noise2Noise. ICML.
3. Dalsasso et al. (2022). MERLIN. IEEE TGRS 60.
4. Dalsasso et al. (2021). SAR2SAR. IEEE JSTARS 14.
5. Molini et al. (2022). Speckle2Void. IEEE TGRS 60.
6. Parrilli et al. (2012). SAR-BM3D. IEEE TGRS 50(2).
