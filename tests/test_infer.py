"""Unit tests for infer.py (Stage 1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from infer import (
    invert_preprocess,
    load_checkpoint_and_model,
    load_sar_input,
    preprocess_input,
    run_inference,
    tiled_infer,
)
from sar_despeckling.model.model import SARDespeckleUNet


class _IdentityNet(nn.Module):
    """Constant-preserving network with BatchNorm behavior check via training flag."""

    def __init__(self) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(1)
        self.saw_training: list[bool] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.saw_training.append(self.training)
        return x


@pytest.mark.parametrize("domain,L", [("log", 1), ("log", 5), ("intensity", 4)])
def test_preprocess_inverse_round_trip(domain: str, L: int) -> None:
    rng = np.random.default_rng(123)
    arr = rng.uniform(0.01, 2.5, size=(32, 32)).astype(np.float32)
    pre = preprocess_input(arr, input_domain=domain, L=L)
    rec = invert_preprocess(pre, input_domain=domain, L=L, undo_bias=True)
    np.testing.assert_allclose(rec, arr, rtol=1e-5, atol=1e-6)


def test_tiled_infer_equals_full_on_constant_and_preserves_shape() -> None:
    net = _IdentityNet()
    net.train()  # verify tiled_infer forces eval()
    const_val = 2.75
    img = np.full((310, 420), const_val, dtype=np.float32)

    out = tiled_infer(net, img, device=torch.device("cpu"), tile_size=128, overlap=32)
    assert out.shape == img.shape
    np.testing.assert_allclose(out, img, rtol=1e-5, atol=1e-5)
    assert net.training is False
    assert all(flag is False for flag in net.saw_training)


def test_missing_checkpoint_config_raises(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "no_cfg.pt"
    torch.save({"model": {}}, ckpt_path)
    with pytest.raises(ValueError, match="missing a valid 'config'"):
        load_checkpoint_and_model(ckpt_path, torch.device("cpu"))


def test_input_validation_nan_empty_and_8bit_warning(tmp_path: Path) -> None:
    nan_path = tmp_path / "nan.npy"
    np.save(nan_path, np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="NaN or Inf"):
        load_sar_input(nan_path)

    empty_path = tmp_path / "empty.npy"
    empty_path.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        load_sar_input(empty_path)

    png_path = tmp_path / "img.png"
    Image.fromarray(np.full((32, 32), 128, dtype=np.uint8), mode="L").save(png_path)
    with pytest.warns(UserWarning, match="NOT radiometrically valid"):
        arr, meta = load_sar_input(png_path)
    assert arr.shape == (32, 32)
    assert meta["is_radiometrically_valid"] is False


def test_end_to_end_run_inference_outputs(tmp_path: Path) -> None:
    model = SARDespeckleUNet(in_channels=1, base_channels=8, depth=2, input_domain="log")
    ckpt_path = tmp_path / "model.pt"
    torch.save(
        {
            "epoch": 1,
            "model": model.state_dict(),
            "config": {
                "base_channels": 8,
                "depth": 2,
                "input_domain": "log",
                "L": 5,
                "whitening": True,
                "loss": "gamma_nll",
            },
        },
        ckpt_path,
    )

    in_path = tmp_path / "noisy.npy"
    rng = np.random.default_rng(0)
    noisy = rng.uniform(0.05, 0.8, size=(100, 140)).astype(np.float32)
    np.save(in_path, noisy)

    out_dir = tmp_path / "out"
    info = run_inference(
        checkpoint_path=ckpt_path,
        input_path=in_path,
        output_dir=out_dir,
        tile_size=64,
        overlap=16,
    )

    desp = np.load(out_dir / "despeckled.npy")
    assert desp.shape == noisy.shape
    assert desp.dtype == np.float32
    assert (out_dir / "noisy_preview.png").is_file()
    assert (out_dir / "despeckled_preview.png").is_file()
    assert (out_dir / "ratio_preview.png").is_file()
    saved_info = json.loads((out_dir / "run_info.json").read_text(encoding="utf-8"))
    assert saved_info["image_shape"] == [100, 140]
    assert saved_info["whitening_applied"] is False
    assert "clean_metrics" not in info
