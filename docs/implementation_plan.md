# Implementation Plan
## Project 06 — Self-Supervised SAR Despeckling
### 10-Week Roadmap

---

## Overview

```
Weeks 1–2:   Mathematical foundations + theory proofs
Weeks 3–4:   Data pipeline + loss function implementation
Weeks 5–6:   Training + baseline reproduction
Weeks 7–8:   Full experiments + ablation
Weeks 9–10:  Paper writing + revision
```

---

## Week 1 — Mathematical Foundations

### Goals
Prove Theorems 1–3 on paper before writing any code.

### Tasks

| Task | Output |
|---|---|
| Study Gamma distribution: PDF, moments, MLE for L | Handwritten derivations |
| Derive E[s] = ψ(L) − log L for log-speckle | Theorem 1 proof (draft) |
| Prove minimiser of bias-corrected MSE is log R | Theorem 1 (complete) |
| Derive Gamma NLL and show minimiser is R | Theorem 2 proof |
| Read MERLIN paper in full; identify gaps vs. this proposal | 1-page comparison note |
| Search arXiv/Google Scholar for last 12 months on exact topic | Literature gap confirmed |

### Key Reading
- Goodman (1976) — speckle fundamentals
- Dalsasso et al. (2022) — MERLIN (read source code if available)
- Lehtinen et al. (2018) — Noise2Noise theory

---

## Week 2 — Correlation Theory + Environment Setup

### Goals
Prove Theorem 3 (whitening) and set up the codebase.

### Tasks

| Task | Output |
|---|---|
| Derive speckle autocorrelation from PSF (Sentinel-1 sinc PSF) | Theorem 3 (draft) |
| Bound residual correlation after whitening | Theorem 3 (complete) |
| Set up conda environment + verify GPU access | `environment.yml` |
| Install SNAP/ESA toolbox or pyroSAR | Sentinel-1 preprocessing pipeline |
| Download 2 Sentinel-1 SLC scenes (small test area) | Raw .SAFE files |
| Implement spectral whitening module + unit tests | `whitening.py`, `test_whitening.py` |

### Deliverable
Theorem 3 proof + spectral whitening code with verified flat output spectrum.

---

## Week 3 — Loss Functions + Synthetic Data

### Goals
Implement and verify both custom loss functions on synthetic data.

### Tasks

| Task | Output |
|---|---|
| Implement `bias_corrected_mse_loss()` in PyTorch | `losses.py` |
| Implement `gamma_nll_loss()` in PyTorch | `losses.py` |
| Unit test: verify gradient is zero at true R analytically | `test_losses.py` |
| Implement synthetic speckle generator (white + correlated) | `synthetic.py` |
| Run mini-training (100 steps) to confirm loss decreases | Sanity check log |
| Implement evaluation metrics: PSNR, SSIM, ENL | `metrics.py` |

### Critical Test
```python
# Verify unbiasedness: train on 10,000 synthetic samples, check E[R̂] ≈ R
R = np.ones((128, 128))   # unit reflectivity
# Train with standard N2N MSE → E[R̂] ≠ 1
# Train with Gamma NLL       → E[R̂] ≈ 1
# Record both biases in lab notebook
```

---

## Week 4 — Data Pipeline

### Goals
Build a complete, robust data pipeline for Sentinel-1.

### Tasks

| Task | Output |
|---|---|
| Sentinel-1 download script using sentinelsat | `download_s1.py` |
| Preprocessing pipeline: calibrate → terrain correct → GeoTIFF | `preprocess_s1.py` |
| Patch extraction with valid-pixel filter | `patch_extractor.py` |
| PyTorch Dataset class for SLC and GRD | `sar_dataset.py` |
| Homogeneous ROI annotation (manual, 3 regions per scene) | `rois/scene_name.geojson` |
| Download SEN12MS subset (winter season) | Patches ready |

### File Structure
```
data/
├── raw/
│   ├── sentinel1/
│   │   ├── scene_S1/   (10 acquisitions)
│   │   └── scene_S2/
│   └── sen12ms/
├── processed/
│   ├── patches/
│   └── rois/
└── synthetic/          (generated on-the-fly)
```

---

## Week 5 — Blind-Spot U-Net + Training Pipeline

### Goals
Implement the full model and train on synthetic data end-to-end.

### Tasks

| Task | Output |
|---|---|
| Implement `BlindSpotConv2d` with 4-directional shifting | `model.py` |
| Implement `SARDespeckleUNet` with skip connections | `model.py` |
| Implement training loop with validation | `train.py` |
| Add learning rate scheduling (CosineAnnealing) | `train.py` |
| Run synthetic Experiment 1 (all L values) | Results logged to WandB or CSV |
| Checkpoint saving + early stopping | `checkpointing.py` |

### Hyperparameter Grid (synthetic)
```python
grid = {
    'lr': [1e-3, 1e-4],
    'batch_size': [8, 16],
    'base_channels': [32, 64],
    'loss': ['gamma_nll', 'bias_corrected_mse']
}
```

---

## Week 6 — Baseline Reproduction

### Goals
Reproduce all 6 baselines on the same synthetic test set.

### Tasks

| Baseline | Action |
|---|---|
| SAR-BM3D | Run official MATLAB code or Python port |
| PPB | Run available implementation |
| SAR-CNN | Train on same synthetic data with supervision |
| MERLIN | Use official PyTorch code; train on same SLC scenes |
| SAR2SAR | Use official code; multi-temporal training |
| Speckle2Void | Use official code |

**Rule:** All baselines use the same test patches, same L values. Report numbers in Table 1.

---

## Week 7 — Real Sentinel-1 Training + Evaluation

### Goals
Full real-data experiment (Experiment 2).

### Tasks

| Task | Output |
|---|---|
| Train on Sentinel-1 GRD multi-temporal stacks (scenes S1–S4) | Model checkpoint |
| Evaluate on test scenes T1, T2 | ENL, ratio stats, EPI, radiometric bias |
| Generate visual comparison figure | Paper Fig 5 |
| Run Experiment 3 (SLC whitening validation) | Autocorrelation plots |
| Measure CRR before/after whitening | Paper Fig 2 |

---

## Week 8 — Ablation Study + TerraSAR-X

### Goals
Complete ablation (Experiment 5) and cross-sensor test (Experiment 4).

### Tasks

| Task | Output |
|---|---|
| Train variants A2–A5 (ablation models) | 4 more checkpoints |
| Evaluate all ablation variants on synthetic and real data | Ablation Table |
| Apply Sentinel-1 model to TerraSAR-X (zero-shot) | Cross-sensor results |
| Fine-tune on 2 TerraSAR-X scenes and re-evaluate | Fine-tuned results |
| Verify radiometric bias claim on ≥ 2 ROIs for all methods | Bias scatter plot |

---

## Week 9 — Paper Writing

### Goals
Write 8–10 page IEEE paper.

### Paper Structure

```
§I   Introduction          (1 page)
     Problem, motivation, contributions (3 bullets)

§II  Background            (1 page)
     SAR model, Gamma statistics, N2N, prior work

§III Proposed Method       (2 pages)
     Theorem 1 (bias correction)
     Theorem 2 (Gamma NLL)
     Theorem 3 (whitening)
     Architecture (brief)

§IV  Experiments           (3 pages)
     Table 1: Synthetic PSNR/SSIM
     Table 2: Real Sentinel-1 no-reference metrics
     Table 3: Ablation
     Figs 2–7

§V   Conclusion            (0.5 page)
     3 contributions, 1 limitation, future work

References (0.5 page, ≤ 30 refs)
```

### Writing Schedule
```
Day 1–2: §II, §III (mathematics, already drafted)
Day 3–4: §IV (copy tables from notebooks, write captions)
Day 5:   §I (write last; states contributions concretely)
Day 6:   §V + references
Day 7:   First full draft review
```

---

## Week 10 — Revision + Submission

### Tasks

| Task |
|---|
| Internal review: check all theorem proofs are complete |
| Verify page count: 8–10 pages IEEE format |
| Confirm all figures are ≥ 300 DPI, fonts ≥ 8pt |
| Check references: volume/page numbers, download links |
| Run plagiarism check |
| Upload to target venue (IEEE TGRS or GRSL) |
| Push code to GitHub with README |

---

## Dependency Graph

```
Week 1 ─────────────────────────────► Theorems 1–3
Week 2 ─────────────────────────────► whitening.py + env
              ↓
Week 3 ─────► losses.py + metrics.py
              ↓
Week 4 ─────► sar_dataset.py
              ↓
Week 5 ─────► model.py + train.py
         ↙           ↘
Week 6             Week 7
(baselines)        (real data)
         ↘           ↙
          Week 8 (ablation)
              ↓
          Week 9 (paper)
              ↓
          Week 10 (submit)
```

---

## Risk Buffer

| Risk | Buffer Plan |
|---|---|
| Sentinel-1 download slow (Copernicus quota) | Start download in Week 1; use sentinelsat batch API |
| MERLIN code not public | Email authors Week 1; implement from paper if no reply |
| Theorems harder than expected | Allocate Week 2 buffer; consult advisor |
| ArXiv clash found | Adjust contribution in Week 1; notify advisor |
| GPU unavailable | Pre-book HPC allocation; use Google Colab as fallback |
