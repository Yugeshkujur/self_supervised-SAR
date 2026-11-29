---
name: federated-learning
description: >
  Apply when the task involves distributed or federated training across multiple
  data nodes, privacy-preserving ML (differential privacy, secure aggregation),
  or multi-silo SAR data scenarios where raw data cannot leave its source node.
  Also use when discussing FedAvg, FedProx, or gradient compression in this project.
  Do NOT use for standard single-node PyTorch training (ml-engineering handles that).
---

# Federated Learning

## When this applies to the SAR project
Sentinel-1 data may be held by multiple regional ground stations or agencies that cannot share raw imagery. Federated training allows a shared despeckling model to be trained across these silos without centralising data.

## Core concepts (load `references/protocols.md` for full detail)
- **FedAvg**: clients train locally for E epochs, server averages weights weighted by dataset size.
- **FedProx**: adds a proximal term `(μ/2)‖w − w_global‖²` to handle heterogeneous data.
- **Differential Privacy**: add calibrated Gaussian noise to gradients before aggregation.
- **Secure Aggregation**: server learns only the aggregate, not individual client updates.

## Implementation skeleton (PyTorch + single-process simulation)
```python
def fedavg_round(
    global_model: nn.Module,
    client_loaders: list[DataLoader],
    cfg: FedConfig,
    device: torch.device,
) -> nn.Module:
    client_weights = []
    client_sizes   = []

    for loader in client_loaders:
        local = copy.deepcopy(global_model).to(device)
        local = local_train(local, loader, cfg)          # E local epochs
        client_weights.append({k: v.cpu() for k, v in local.state_dict().items()})
        client_sizes.append(len(loader.dataset))

    # Weighted average
    total = sum(client_sizes)
    new_state = {}
    for key in client_weights[0]:
        new_state[key] = sum(
            w[key] * (n / total)
            for w, n in zip(client_weights, client_sizes)
        )
    global_model.load_state_dict(new_state)
    return global_model
```

## Privacy: differential privacy gradient clipping
```python
# Per-sample gradient clipping (Opacus library, already in env if dp is needed)
from opacus import PrivacyEngine

privacy_engine = PrivacyEngine()
model, optimizer, loader = privacy_engine.make_private(
    module=model,
    optimizer=optimizer,
    data_loader=loader,
    noise_multiplier=1.0,
    max_grad_norm=1.0,
)
```

## Rules
- Never fabricate convergence numbers. Run actual federation rounds.
- Validate that FedAvg reduces to centralised training when num_clients=1.
- Document the privacy budget ε spent per round in experiment logs.

## Read `references/protocols.md` for
- FedProx proximal term derivation
- Secure aggregation protocol steps
- Communication cost analysis (uplink/downlink per round)
- Heterogeneous data (non-IID Sentinel-1 scenes) strategies
