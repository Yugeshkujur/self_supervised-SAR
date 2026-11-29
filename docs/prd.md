# Product Requirements Document
## Project 06 — Self-Supervised SAR Despeckling with Exact Gamma-Statistics

**Course:** CS1503 | NIT Jamshedpur  
**Target Venues:** IEEE TGRS · IEEE GRSL · IGARSS · ICIP · IEEE JSTARS  
**Paper Size:** 8–10 pages

---

## 1. Problem Statement

Radar (SAR) images are corrupted by multiplicative speckle noise governed by a precise statistical law — Gamma for intensity, Fisher-Tippett for log-intensity. Existing self-supervised denoisers (Noise2Noise family) assume noise that is **independent** and **zero-mean**, both of which fail for real SAR data:

1. Log-speckle has a **non-zero mean** equal to the digamma bias `ψ(L) − log L`.
2. SLC speckle is **spatially correlated** due to the sensor's point-spread function.

This project designs loss functions that are **exactly unbiased** under the true Gamma speckle law and adds a **provable decorrelation step** to restore the independence assumption needed for blind-spot training.

---

## 2. Goals

### 2.1 Primary Goals
- **G1:** Derive an unbiased log-domain loss with exact bias correction constant.
- **G2:** Derive a Gamma negative log-likelihood loss unbiased in the intensity domain.
- **G3:** Model speckle spatial autocorrelation from the system PSF and show that spectral whitening approximately restores pixel independence.
- **G4:** Demonstrate improved despeckling on real Sentinel-1 SLC and GRD data versus all baselines.

### 2.2 Secondary Goals
- **G5:** Provide a radiometric bias guarantee: `E[R̂]/R ≈ 1` across heterogeneous scenes.
- **G6:** Release reproducible PyTorch code with dataset preprocessing scripts.

---

## 3. Non-Goals

- Real-time / on-device inference (not required for paper contribution).
- Polarimetric SAR (PolSAR) extension — out of scope for this paper.
- Super-resolution or change detection — separate tasks.
- InSAR phase preservation — not addressed.

---

## 4. User Stories

| ID | As a… | I want to… | So that… |
|---|---|---|---|
| US-1 | Remote sensing researcher | run the despeckler on a Sentinel-1 SLC scene | I get a radiometrically unbiased despeckled image without clean reference data |
| US-2 | Machine learning researcher | use a theoretically justified loss function | I can trust that the network minimiser converges to true reflectivity R |
| US-3 | Paper reviewer | see quantitative comparison against SAR-BM3D, MERLIN, SAR2SAR, Speckle2Void | I can verify the claimed improvement |
| US-4 | Practitioner | have a bias check metric E[R̂]/R | I can validate radiometric integrity before downstream analysis |

---

## 5. Functional Requirements

### 5.1 Mathematical Derivations (must be in paper)
- **FR-1:** Closed-form proof that the minimiser of `E‖f(y₁) − y₂‖²` is `E[y₂|y₁] = log R + ψ(L) − log L`, not `log R`.
- **FR-2:** Derivation of bias-corrected log-domain loss: `ℓ_log(f; y₁, y₂) = ‖f(y₁) − y₂‖² + 2f(y₁)·(ψ(L)−log L)` (or equivalent exact form).
- **FR-3:** Derivation of Gamma NLL loss `ℓ(r; I) = L(log r + I/r)` and proof its minimiser is R.
- **FR-4:** Autocorrelation model of SLC speckle as function of PSF; bound on residual correlation after whitening.

### 5.2 Implementation
- **FR-5:** Spectral whitening module for SLC sub-sampling; output must have near-flat power spectrum.
- **FR-6:** Blind-spot U-Net with configurable depth; receptive field must exclude the centre pixel.
- **FR-7:** Both loss functions implemented in PyTorch with unit tests verifying E[∇ℓ] = 0 at true R.
- **FR-8:** Training pipeline accepting Sentinel-1 SLC SAFE files and SEN12MS patches.
- **FR-9:** Evaluation suite: PSNR/SSIM on synthetic; ENL, ratio-image stats, edge preservation, radiometric bias on real data.

### 5.3 Experiments
- **FR-10:** Synthetic experiment: add multiplicative Gamma noise to optical images with known R; report PSNR and SSIM.
- **FR-11:** Real Sentinel-1 GRD experiment: multi-temporal stack training; compare all baselines.
- **FR-12:** Ablation: bias-corrected MSE vs. Gamma NLL; with vs. without whitening.

---

## 6. Non-Functional Requirements

| ID | Requirement | Target |
|---|---|---|
| NFR-1 | Training time (single Sentinel-1 scene stack) | ≤ 24 h on one A100 or equivalent |
| NFR-2 | Inference time | ≤ 5 s per 512×512 patch on GPU |
| NFR-3 | Radiometric bias | `|E[R̂]/R − 1| < 0.05` on homogeneous regions |
| NFR-4 | ENL improvement | ≥ 20% over SAR-BM3D on flat-water ROIs |
| NFR-5 | Code reproducibility | Fixed random seed; Docker or conda environment provided |
| NFR-6 | Paper length | 8–10 pages IEEE two-column format |

---

## 7. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| A close paper appears on arXiv before submission | Medium | High | Search Google Scholar + arXiv monthly; adjust contribution angle if needed |
| MERLIN already covers bias correction | Medium | High | Confirm MERLIN does NOT use exact Gamma NLL; this paper's whitening proof is novel |
| No clean ground truth on real SAR | Certain | Medium | Use well-validated no-reference metrics (ENL, ratio image); standard in field |
| Spectral whitening imperfect; residual correlation breaks blind-spot | Medium | High | Provide theoretical bound on residual correlation; empirical check on power spectrum |
| Overfitting to Sentinel-1 acquisition geometry | Low | Medium | Evaluate on TerraSAR-X MERLIN test stacks |

---

## 8. Success Criteria

The paper is ready for submission when:
1. All three mathematical results (FR-1 through FR-4) are proved and typeset.
2. The despeckler outperforms all 6 baselines on at least one real-data metric.
3. Radiometric bias `|E[R̂]/R − 1| < 0.05` is verified on ≥ 2 homogeneous ROIs.
4. Code runs end-to-end from raw Sentinel-1 SAFE download to evaluation table.
5. Paper is within 8–10 pages IEEE format with all figures and references.

---

## 9. Milestones

| Milestone | Deliverable | Target Week |
|---|---|---|
| M1 | Mathematical derivations complete (FR-1 to FR-4) | Week 2 |
| M2 | Synthetic experiment baseline reproduced | Week 3 |
| M3 | Full training pipeline on Sentinel-1 | Week 5 |
| M4 | All baselines evaluated | Week 6 |
| M5 | Ablation study complete | Week 7 |
| M6 | Paper draft (8–10 pages) | Week 8 |
| M7 | Internal review + revision | Week 9 |
| M8 | Submission | Week 10 |
