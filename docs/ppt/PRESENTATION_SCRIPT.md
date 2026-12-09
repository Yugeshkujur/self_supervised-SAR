# Presentation Script & 5-Member Responsibility Guide

**Deck File:** [`SAR_Despeckling_MVI_Lab.pptx`](SAR_Despeckling_MVI_Lab.pptx) (13 slides, 16:9 widescreen — speaker notes are also embedded inside every slide)  
**Target Time:** ~12–15 minutes total (~2.5–3.0 minutes per member)

---

## 5-Member Ownership & Slide Split

| Member | Engineering Ownership | Assigned Slides | Time |
|---|---|---|---|
| **Member 1** | Problem formulation, literature survey (`SAR-BM3D`, `SAR-CNN`, `SAR2SAR`, `MERLIN`, `Speckle2Void`), project scoping | **Slides 1, 2, 3** | ~2.5 min |
| **Member 2** | Gamma speckle statistics, Theorems 1–2 (`gamma_nll.py`, `bias_corrected_mse.py`), CDSE ingestion, calibration & GDAL TPS geocoding (`preprocess_s1_grd.py`) | **Slides 4, 5** | ~3.0 min |
| **Member 3** | `BlindSpotConv2d`, `SARDespeckleUNet` (`A1` vs `A1 Refined`), homogeneous-ROI FFT whitening (`spectral_whitening.py`), `train.py` | **Slides 6, 7** | ~3.0 min |
| **Member 4** | Evaluation protocol, Real S1 GRD/SLC & Synthetic evaluation (`evaluate.py`, `infer.py`, `run_baselines.py`), Touzi EPI, Water ENL, ROI RadBias | **Slides 8, 9, 10, 11** | ~3.5 min |
| **Member 5** | React 19 + TypeScript + Vite dashboard (`dashboard/`), `92` Pytest + `14` Vitest QA tests, applications & deployment roadmap | **Slides 12, 13** | ~2.5 min |

*(Before presenting, replace `[Student Name 1..5]` and `[Instructor / Advisor Name]` on Slide 1 of `SAR_Despeckling_MVI_Lab.pptx`.)*

---

## Word-for-Word Spoken Script

### Member 1 — Slides 1, 2, 3 (~2.5 min)

- **Slide 1 (Title):**  
  "Good morning/afternoon everyone. We are Group 06 from the Machine Vision and Intelligence Lab at NIT Jamshedpur, and today we are presenting our project: *Self-Supervised SAR Image Despeckling with Exact Gamma-Statistics and Spectral Whitening*. My teammates [Names of Members 2–5] and I will walk you through the problem, mathematical theory, engineering pipeline, quantitative and visual results, and our interactive React evaluation dashboard."

- **Slide 2 (Problem Statement):**  
  "Synthetic Aperture Radar, or SAR, lets us image the Earth day and night through clouds. However, coherent radar interference produces severe multiplicative **speckle noise** governed by a Gamma distribution—$I = R \cdot S$. Unlike optical cameras, orbital satellites like Sentinel-1 have no clean, speckle-free ground truth $R$, so standard supervised deep learning cannot train directly on real data.  
  If you apply standard self-supervised Noise2Noise MSE in the log-intensity domain, you hit a mathematical trap: log-speckle has a **non-zero negative mean**, $\psi(L) - \log L$. On single-look imagery, that systematically darkens predictions to $0.5615\,R$ (nearly $-44\%$), and on 5-look GRD it pulls predictions down to $0.766\,R$. On top of that, single-look complex (SLC) pixels are correlated by the sensor's PSF (`0.45–0.52` lag-1), and naive blind-spot convolutions cause bright-target ringing in urban areas (`Urban RadBias = 2.0423`)."

- **Slide 3 (Literature Review & Objectives):**  
  "Existing methods leave clear gaps: classical filters like SAR-BM3D oversmooth sharp edges; supervised SAR-CNN overflows on bright 5-look GRD urban reflectors; SAR2SAR breaks when look counts mismatch (`9.76 dB` on $L=1$); and MERLIN carries a `+12.6%` positive bias from its upstream normalization constant (`1.1264`).  
  Our project sets four clear objectives: **C1**, digamma bias-corrected MSE (Theorem 1); **C2**, exact intensity-domain Gamma NLL (Theorem 2); **C3**, homogeneous-ROI spectral whitening for correlated SLC (Theorem 3); and **C4**, a refined non-blind log-residual U-Net (`A1 Refined`) verified with scene-disjoint splits and an interactive React dashboard. I'll now hand over to [Member 2] for the mathematical proofs and data pipeline."

---

### Member 2 — Slides 4, 5 (~3.0 min)

- **Slide 4 (Mathematical Foundations):**  
  "Thank you, [Member 1]. Slide 4 summarizes our three mathematical theorems.  
  Since speckle $S \sim \Gamma(L, 1/L)$, log-speckle $s = \log S$ has expectation $\psi(L) - \log L$ (`-0.5772` at $L=1$). In **Theorem 1**, subtracting this exact digamma constant from the target $y_2$ shifts the MSE minimiser from biased $\log R + \psi(L) - \log L$ back to exact $\log R$.  
  In **Theorem 2**, we optimize Gamma Negative Log-Likelihood directly in the intensity domain: $\ell(\hat{R}; I_2) = L(\log \hat{R} + I_2 / \hat{R})$. Setting the derivative to zero gives $\hat{R}^* = \mathbb{E}[I_2] = R$—guaranteeing exact unbiasedness without exponential re-biasing.  
  In **Theorem 3**, for correlated SLC imagery, `fit_speckle_filter()` averages Doppler-centered 32-row block spectra strictly across **homogeneous calm-water ROIs**, producing $W(f) = 1/\sqrt{\hat{P}(f) + \varepsilon}$. Fitting on homogeneous water removes the sensor's PSF correlation without destroying low-frequency edge contrast."

- **Slide 5 (Datasets & Scene-Disjoint Pipeline):**  
  "To evaluate honestly, we built an automated ingestion and calibration pipeline around 8 Sentinel-1A Orbit 168 GRDH scenes over Verona, Lake Garda, and the Po Valley ($L=5$). Using `download_s1_cdse.py` and `preprocess_s1_grd.py`, raw DN pixels are calibrated via ESA's XML `sigmaNought` lookup tables and terrain-warped with GDAL Thin-Plate Splines onto a 10-meter UTM grid (`EPSG:32632`). Crucially, our splits are **strictly scene-disjoint by acquisition date** (`2024-06-02` to `2024-08-25`)—giving `4,446` training pairs, `1,482` validation patches, and `1,482` held-out test patches with zero scene-ID overlap, audited across 8 annotated GeoJSON ROIs. Alongside this, we test on `60` IW2 SLC patches and `140` synthetic SEN12MS patches. Over to [Member 3] for workflow and architecture."

---

### Member 3 — Slides 6, 7 (~3.0 min)

- **Slide 6 (Workflow & File Structure):**  
  "Thanks, [Member 2]. Slide 6 maps our five-stage workflow directly to our codebase. Data ingestion and calibration live in `scripts/`, dataset loaders and Gamma speckle generators live in `sar_despeckling/data/`, our theorems are cleanly modularized in `losses/` and `whitening/`, and `train.py` and `evaluate.py` are driven by reproducible YAML configs in `configs/` (`seed=42`). Every module is verified by `92` pytest tests and outputs commit-stamped JSONs into `results/` for our React dashboard."

- **Slide 7 (Model Architecture & Refinements):**  
  "Zooming into `SARDespeckleUNet` (`64→128→256→512` channels), we support two complementary modes:  
  First, **`A1` Blind-Spot** (`7,703,233` params) uses our 4-direction shifted `BlindSpotConv2d` at `enc1`, `ConvTranspose2d`, and a `Softplus` head for single-image training.  
  Second, for multi-temporal paired training, **`A1 Refined`** (`8,558,721` params) removes center-pixel masking (`Conv3×3`), replaces `ConvTranspose2d` with **Bilinear Upsampling + Conv3×3** to eliminate checkerboard blotches, and predicts a **log-residual** $\hat{R} = \exp(\text{clamp}(x - f_\theta(x), -18, 12))$. Combined with **hollow `5×5` temporal-change weights** (`min=0.05`) and **32-pixel reflection padding** at inference, this eliminates urban distortion and border halos. [Member 4] will now walk through the results."

---

### Member 4 — Slides 8, 9, 10, 11 (~3.5 min)

- **Slide 8 (Evaluation Protocol & Baselines):**  
  "Thank you, [Member 3]. Before reviewing our quantitative results, Slide 8 outlines our **Evaluation Protocol**. On synthetic SEN12MS imagery, where true reflectivity is known, we evaluate **PSNR and SSIM in the intensity domain**. On real Sentinel-1 imagery, where no clean reference exists, we measure **ratio-image statistics** (mean, ENL, and homogeneity of the ratio image), **Equivalent Number of Looks (ENL)** in homogeneous regions, **edge preservation** (Touzi EPI), and **radiometric bias** across land covers. Our baseline suite spans **SAR-BM3D, PPB, SAR-CNN, MERLIN, SAR2SAR, and Speckle2Void**."

- **Slide 9 (Quantitative Benchmarks & Convergence):**  
  "On Slide 9, the synthetic $L=1$ chart proves Theorems 1 and 2: Standard N2N MSE (`A4`) collapses radiometric bias to `0.6712` (`12.51 dB` PSNR), whereas Bias-Corrected MSE (`19.05 dB`, `1.0877` bias) and Gamma NLL (`21.01 dB`, `1.0450` bias) restore unbiased reflectivity.  
  On the `1,482` real Sentinel-1 GRD test patches (`L=5`), `A1` Blind-Spot achieves `448.39` Water ENL but distorts urban scatterers (`Urban RadBias = 2.0423`). `A1 Refined` fixes this completely—bringing **Urban RadBias to `1.0090`**, lifting **Touzi edge preservation to `0.9922`** (matching SAR2SAR's `0.9985`), boosting Water ENL to **`232.71`**, and keeping ratio structure correlation near zero (`0.0456`)."

- **Slide 10 (Visual Previews & ROI Bias):**  
  "Slide 10 shows the actual preview panels from our dashboard across Verona, Lake Garda, and Po Valley field boundaries. `A1 Refined` keeps building corners and river bridges razor-sharp while smoothing water cleanly, and its `RdBu_r` ratio image ($I/\hat{R}$) resembles pure white speckle. The ROI bias chart confirms `A1 Refined` stays tightly anchored around `1.0` across water, agriculture, and urban regions, whereas blind-spot models overshoot above `2.0` in urban centers."

- **Slide 11 (Whitening & Border-Halo Diagnostics):**  
  "Slide 11 verifies our physical diagnostics. On `60` Sentinel-1 IW2 SLC patches, homogeneous-ROI spectral whitening drops lag-1 range autocorrelation from `0.3147` to `0.0611` while keeping `91%` of edge contrast (unlike per-patch whitening). On Lake Garda Sirmione, `32`-pixel reflection padding removes the `8.04%` zero-pad border halo down to `1.54%`. Now [Member 5] will present the interactive observatory and conclusions."

---

### Member 5 — Slides 12, 13 (~2.5 min)

- **Slide 12 (Dashboard, QA & Applications):**  
  "Thanks, [Member 4]. Our 5-screen React 19 + TypeScript + Vite dashboard lets analysts audit every run with commit-stamped provenance, inspect before/after split sliders across shared-dB and ratio maps, sort dataset-grouped leaderboards, track epoch convergence, and verify ROI radiometric fidelity—backed by `92` Pytest and `14` Vitest passing tests. These properties directly support cloud-free flood mapping, precision agriculture, and urban target monitoring. Noting rapid harvest change on `agri_po_east`, our roadmap includes hybrid single/multi-temporal training, full IW1/IW3 SLC swathes, and ONNX/TensorRT mosaic export."

- **Slide 13 (Conclusion):**  
  "In conclusion, exact Gamma-statistics eliminate radiometric bias while non-blind log-residual learning with reflection padding delivers sharp, artifact-free SAR imagery across both synthetic and 1,482 real Sentinel-1 test patches. Thank you—we are now open for questions."
