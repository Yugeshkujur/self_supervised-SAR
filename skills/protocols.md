# Federated Learning Protocols — Reference

Load this file when SKILL.md says to. Do not load on every federated-learning task — only when the specific section is needed.

## Table of contents
1. FedAvg derivation
2. FedProx proximal term
3. Secure aggregation steps
4. Communication cost analysis
5. Non-IID data strategies for SAR

---

## 1. FedAvg Derivation

FedAvg (McMahan et al., 2017) minimises:
```
min_w  Σ_k (n_k / n) · F_k(w)

where F_k(w) = (1/n_k) Σ_{i ∈ D_k} ℓ(w; xᵢ, yᵢ)
```
Each client runs SGD for E epochs on its local objective, then the server averages:
```
w_{t+1} = Σ_k (n_k / n) · w_k^{t+1}
```
Convergence requires: data is IID across clients, or heterogeneity is bounded.

---

## 2. FedProx Proximal Term

FedProx (Li et al., 2020) modifies the local objective:
```
min_w  F_k(w) + (μ/2) ‖w − w_global‖²
```
- μ = 0 recovers FedAvg.
- Recommended μ: 0.01–0.1 for heterogeneous SAR scenes.
- The proximal term prevents local models from drifting too far, stabilising convergence under non-IID data.

```python
def fedprox_loss(base_loss, model, global_params, mu=0.01):
    prox = sum(
        ((p - g) ** 2).sum()
        for p, g in zip(model.parameters(), global_params)
    )
    return base_loss + (mu / 2) * prox
```

---

## 3. Secure Aggregation Steps (Bonawitz et al., 2017)

1. **Setup**: server distributes random seed pairs (s_u, s_v) among client pairs using Diffie-Hellman.
2. **Masking**: each client u sends `g_u + Σ_{v>u} PRG(s_{uv}) − Σ_{v<u} PRG(s_{vu})`.
3. **Unmasking**: server reconstructs the sum; individual masks cancel.
4. **Result**: server learns `Σ g_u` without seeing any individual gradient.

Implementation: use `PySyft` or `TensorFlow Federated` if available; otherwise the sketch above is sufficient for simulation.

---

## 4. Communication Cost Analysis

Per round (R rounds total, K clients, model size M parameters):
```
Uplink:   K × M × 4 bytes  (float32 gradients)
Downlink: K × M × 4 bytes  (global model broadcast)
Total:    2 × K × M × 4 × R bytes
```
For the SAR U-Net (~8M params, K=10 clients, R=100 rounds):
```
≈ 2 × 10 × 8×10⁶ × 4 × 100 = 64 GB total transfer
```
Compression strategies to log in experiments:
- Top-k sparsification (k=1% of params): 100× reduction
- 8-bit quantisation: 4× reduction
- Gradient checkpointing: reduces memory, not bandwidth

---

## 5. Non-IID SAR Data Strategies

Sentinel-1 scenes differ by region, season, and incidence angle — a natural source of heterogeneity.

| Strategy | Description | When to use |
|---|---|---|
| Label-skew partition | Each client holds only 1–2 land-cover types | Simulating agency-level specialisation |
| Quantity skew | Clients have unequal numbers of temporal acquisitions | Simulating ground station coverage |
| Feature shift | Different incidence angles across clients | Simulating polar vs. equatorial stations |

Recommended diagnostic: measure client distribution shift using KL-divergence of intensity histograms before federation.
