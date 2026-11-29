---
name: ml-engineering
description: >
  Apply when implementing PyTorch models, loss functions, training loops, or
  evaluation metrics for the SAR despeckling project. Covers the blind-spot U-Net,
  Gamma NLL loss, bias-corrected MSE, spectral whitening, and all no-reference SAR
  metrics (ENL, EPI, radiometric bias). Also use for mathematical validation of any
  ML algorithm before coding it. Does NOT cover experiment orchestration or logging
  (ml-experimentation) or federated/distributed training (federated-learning).
---

# ML Engineering

## Mathematical validation first
Before implementing any loss or metric, derive its minimiser analytically and document it in a docstring.

```python
def gamma_nll_loss(pred_r: Tensor, noisy_I: Tensor, L: int) -> Tensor:
    """
    Gamma negative log-likelihood loss.

    Derivation:
        I ~ Gamma(L, R/L)  =>  -log p(I; r) = L*(log r + I/r) + const
        d/dr [L*(log r + I/r)] = L*(1/r - I/r^2) = 0  =>  r* = I
        E[r*] = E[I] = R  =>  unbiased estimator of true reflectivity R.
    """
    pred_r = pred_r.clamp(min=1e-7)
    return L * (pred_r.log() + noisy_I / pred_r).mean()
```

Never report a computed metric unless it was computed from an actual model run on real or synthetic data.

## PyTorch conventions
- Use `nn.Module` subclasses for all models and loss functions.
- Register buffers (non-parameter tensors like lookup tables) with `register_buffer`.
- Use `torch.no_grad()` for all inference and evaluation code.
- Mixed precision: wrap training step with `torch.cuda.amp.autocast()` and use `GradScaler`.
- Gradient clipping: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.

## Model structure rules
- Encoder and decoder blocks are symmetric; skip connections use `torch.cat`, not addition.
- Blind-spot property: verify at init that the centre pixel has zero gradient contribution.
- Output activation: `nn.Softplus()` for intensity-domain output (ensures positivity).
- Use `nn.BatchNorm2d` in training mode; switch to `nn.InstanceNorm2d` if batch size < 4.

## Training loop skeleton
```python
for epoch in range(cfg.max_epochs):
    model.train()
    for I1, I2 in train_loader:
        I1, I2 = I1.to(device), I2.to(device)
        with torch.cuda.amp.autocast():
            pred = model(I1)
            loss = criterion(pred, I2)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    scheduler.step()
    # validate after every epoch; log real metrics only
```

## Evaluation metrics — implementations
See `algorithms_and_formula.md` for the full derivations. All implementations live in `metrics/metrics.py`.

```python
def enl(roi: np.ndarray) -> float:
    """Equivalent Number of Looks. Higher = better speckle suppression."""
    mu = roi.mean()
    return (mu / roi.std()) ** 2

def radiometric_bias(desp_hom: np.ndarray, noisy_hom: np.ndarray) -> float:
    """E[R_hat]/R. Should be ≈ 1.0."""
    return desp_hom.mean() / (noisy_hom.mean() + 1e-8)
```

## Tests (run after every change)
```
pytest tests/test_losses.py tests/test_metrics.py -q
```
Tests must verify:
- Loss gradient is zero at true R (numerical check, not just forward pass).
- ENL and radiometric bias return expected values on synthetic data with known L.
- Model forward pass preserves spatial dimensions.

## What this skill does NOT cover
- General Python patterns → `python-engineering`
- Experiment logging, hyperparameter search → `ml-experimentation`
- Multi-node / federated training → `federated-learning`
