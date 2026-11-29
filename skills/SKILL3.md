---
name: ml-experimentation
description: >
  Apply when designing experiments, setting up hyperparameter sweeps, logging
  training runs, managing checkpoints, or producing the ablation study for the
  SAR despeckling paper. Use when the user mentions: experiment tracking, MLflow,
  Weights & Biases, wandb, ablation, hyperparameter search, run comparison, or
  checkpoint management. Does NOT cover model implementation (ml-engineering).
---

# ML Experimentation

## Experiment design rules
- Every experiment must be reproducible: fix `torch.manual_seed`, `np.random.seed`, and `random.seed` at the top of every training script.
- Record the git commit hash in every run log. No result is reportable without a reproducible commit.
- Never compare runs with different random seeds unless variance analysis is the explicit goal.
- Each ablation variant trains independently — no weight sharing, no copied results.

## Tracking: Weights & Biases (preferred) or MLflow
```python
import wandb

wandb.init(
    project="sar-despeckling",
    name=f"{cfg.loss}__L{cfg.L}__seed{cfg.seed}",
    config=vars(cfg),
    tags=["sentinel1", cfg.loss],
)

# Log real metrics every epoch — never fabricated values
wandb.log({
    "epoch": epoch,
    "train/loss": train_loss,
    "val/psnr": val_psnr,       # computed by metrics.psnr()
    "val/enl":  val_enl,        # computed by metrics.enl()
})

wandb.finish()
```

## Config management (Hydra or YAML)
```python
# configs/default.yaml — single source of truth
loss: gamma_nll
L: 1
lr: 1.0e-4
batch_size: 16
max_epochs: 100
seed: 42
```
Load with `TrainConfig.from_yaml("configs/default.yaml")`. Override on CLI with `--loss bias_corrected_mse`.

## Checkpoint discipline
```python
# Save only when val metric improves
if val_psnr > best_psnr:
    best_psnr = val_psnr
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": vars(cfg),
        "val_psnr": val_psnr,
    }, f"checkpoints/{run_name}_best.pt")
```
Keep: best checkpoint + final checkpoint. Delete intermediate checkpoints after run.

## Ablation study structure
Five variants (see `model_architecture.md` §8):

| Variant | loss | whitening | notes |
|---|---|---|---|
| A1 | gamma_nll | True | main result |
| A2 | bias_corrected_mse | True | loss ablation |
| A3 | gamma_nll | False | whitening ablation |
| A4 | standard_mse | False | full baseline |
| A5 | gamma_nll_intensity | True | domain ablation |

Run all variants with the same seed, same data split, same number of epochs. Report mean ± std across 3 seeds for the main result.

## Hyperparameter search
Use Optuna (already in env or add to dev deps):
```python
import optuna

def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    mu = trial.suggest_float("mu", 0.0, 0.1)   # FedProx only
    # train, return val_enl
    return val_enl

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)
```
Run search only on the validation set. Lock hyperparameters before evaluating on the test set.

## Reporting rule
When summarising results, only include numbers that exist in a logged run. Format:
```
Metric: value ± std  (n=3 seeds, epoch=best_val)
```
