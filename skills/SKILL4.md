---
name: python-engineering
description: >
  Apply when writing, refactoring, or reviewing Python code in this project —
  including data pipelines, preprocessing scripts, CLI tools, and utility modules.
  Covers typing, packaging, testing with pytest, and idiomatic Python patterns.
  Do not use for ML model definitions (ml-engineering) or experiment orchestration
  (ml-experimentation) — those skills build on this one.
---

# Python Engineering

## Style and idioms
- Python 3.10+. Use `match`, walrus operator, and `|` union types where they improve clarity.
- Type-annotate all public functions and class methods. Run `mypy --strict` on changed files.
- Prefer `pathlib.Path` over `os.path`. Prefer `dataclasses` or `pydantic` over plain dicts for structured config.
- Raise specific exceptions with descriptive messages. Never `except Exception: pass`.
- Use `__all__` in every module that exports symbols.

## Packaging and dependencies
- Check `environment.yml` / `requirements.txt` before adding a package. Use what's already installed.
- Pin versions in `requirements.txt`; use `~=` for minor-version flexibility.
- Keep `requirements-dev.txt` separate from runtime deps.

## Functions and modules
- One concern per function. Max ~40 lines; extract helpers past that.
- No mutable default arguments. No global state outside of `config` objects.
- Prefer generators over lists for large sequences. Use `itertools` and `functools` before writing custom loops.

## Testing
- Tests live in `tests/` mirroring the source tree. File: `test_<module>.py`.
- Use `pytest` with `pytest-cov`. Target ≥ 80% coverage on all non-script modules.
- Parametrise with `@pytest.mark.parametrize` rather than copy-paste test bodies.
- Mock external I/O (file, network, GPU) in unit tests. Integration tests are tagged `@pytest.mark.integration`.
- Run before committing: `pytest tests/<changed_module>/ -q --tb=short`

## Common patterns in this project
```python
# Config via dataclass + YAML
from dataclasses import dataclass, field
import yaml

@dataclass
class TrainConfig:
    lr: float = 1e-4
    batch_size: int = 16
    patch_size: int = 256
    loss: str = "gamma_nll"

    @classmethod
    def from_yaml(cls, path: str) -> "TrainConfig":
        with open(path) as f:
            return cls(**yaml.safe_load(f))

# Path handling
from pathlib import Path

def load_patch(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Patch not found: {path}")
    ...
```

## What this skill does NOT cover
- PyTorch model definitions → `ml-engineering`
- Experiment tracking / logging → `ml-experimentation`
- Frontend build tooling → `react-typescript`
