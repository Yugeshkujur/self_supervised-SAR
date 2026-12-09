"""Tests for real Sentinel-1 evaluation in evaluate.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from evaluate import evaluate_real
from sar_despeckling.model import SARDespeckleUNet


def test_evaluate_real_computes_scene_and_roi_metrics(tmp_path: Path) -> None:
    model = SARDespeckleUNet(in_channels=1, base_channels=8, depth=2, input_domain="log")
    ckpt_path = tmp_path / "best.pt"
    torch.save(
        {
            "epoch": 1,
            "model": model.state_dict(),
            "config": {"base_channels": 8, "depth": 2, "input_domain": "log"},
        },
        ckpt_path,
    )

    test_dir = tmp_path / "test"
    test_dir.mkdir()
    rng = np.random.default_rng(1)
    for k in range(2):
        np.save(test_dir / f"test_{k:06d}.npy", rng.uniform(0.05, 0.5, size=(64, 64)).astype(np.float32))

    index_path = tmp_path / "test_patch_index.json"
    index_path.write_text(
        json.dumps(
            {
                "patches": [
                    {"file": "test_000000.npy", "x_min": 0.0, "y_min": 0.0, "x_max": 640.0, "y_max": 640.0},
                    {"file": "test_000001.npy", "x_min": 640.0, "y_min": 0.0, "x_max": 1280.0, "y_max": 640.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    roi_path = tmp_path / "rois.geojson"
    roi_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {
                            "id": "water_1",
                            "land_cover": "water",
                            "utm32_bounds": [100.0, 100.0, 400.0, 400.0],
                            "test_patches": ["test_000000.npy"],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    out_json = tmp_path / "out.json"
    res = evaluate_real(
        checkpoint_path=ckpt_path,
        test_dir=test_dir,
        L=5,
        batch_size=2,
        num_workers=0,
        patch_index_path=index_path,
        roi_geojson_path=roi_path,
        output=out_json,
    )
    assert out_json.exists()
    assert res["n_patches"] == 2
    assert "git_commit" in res
    assert "EPI_mean" not in res
    assert "Touzi_EPI_mean" in res and "grad_ratio_legacy" in res
    assert "ratio_enl" in res and res["noisy_L"] == 5 and "ratio_grad_corr_mean" in res
    assert "RadBias_mean" in res
    assert "water_1" in res["rois"]
    assert "mean_water" in res["rois"]


def test_evaluate_real_doubles_bias_when_output_scaled_by_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scaling model output by 2 must exactly double homogeneous ROI RadBias_mean to 2.0."""
    import evaluate as ev

    class _DoublingModel(torch.nn.Module):
        def __init__(self, L: int) -> None:
            super().__init__()
            from sar_despeckling.data.synthetic import log_speckle_bias
            self.bias = log_speckle_bias(L)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return 2.0 * torch.exp(x + self.bias)

    monkeypatch.setattr(
        ev,
        "_load_model",
        lambda *_args, **_kwargs: (_DoublingModel(L=5), {"input_domain": "log"}),
    )

    test_dir = tmp_path / "test"
    test_dir.mkdir()
    rng = np.random.default_rng(7)
    np.save(test_dir / "test_000000.npy", rng.uniform(0.01, 0.2, size=(64, 64)).astype(np.float32))

    index_path = tmp_path / "test_patch_index.json"
    index_path.write_text(
        json.dumps({"patches": [{"file": "test_000000.npy", "x_min": 0.0, "y_min": 0.0, "x_max": 640.0, "y_max": 640.0}]}),
        encoding="utf-8",
    )
    roi_path = tmp_path / "rois.geojson"
    roi_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {
                            "id": "water_1",
                            "land_cover": "water",
                            "utm32_bounds": [100.0, 100.0, 400.0, 400.0],
                            "test_patches": ["test_000000.npy"],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    res = evaluate_real(
        checkpoint_path=tmp_path / "unused.pt",
        test_dir=test_dir,
        L=5,
        batch_size=1,
        num_workers=0,
        patch_index_path=index_path,
        roi_geojson_path=roi_path,
    )
    assert res["RadBias_mean"] == pytest.approx(2.0, rel=1e-4)


def test_evaluate_real_status_distinguishes_refined_from_a3_ablation(tmp_path: Path) -> None:
    test_dir = tmp_path / "test"
    test_dir.mkdir()
    np.save(test_dir / "test_000000.npy", np.full((64, 64), 0.1, dtype=np.float32))

    refined_model = SARDespeckleUNet(
        in_channels=1, base_channels=8, depth=2, input_domain="log",
        blind_spot=False, upsample_mode="bilinear", residual=True,
    )
    refined_ckpt = tmp_path / "refined.pt"
    torch.save(
        {
            "epoch": 1,
            "model": refined_model.state_dict(),
            "config": {
                "run_name": "real_a1_refined",
                "loss": "gamma_nll",
                "whitening": False,
                "base_channels": 8,
                "depth": 2,
                "input_domain": "log",
                "blind_spot": False,
                "upsample_mode": "bilinear",
                "residual": True,
            },
        },
        refined_ckpt,
    )
    res_refined = evaluate_real(refined_ckpt, test_dir, L=5, batch_size=1, num_workers=0)
    assert res_refined["status"] == "ok"
    assert res_refined["status_reason"] is None

    a3_model = SARDespeckleUNet(in_channels=1, base_channels=8, depth=2, input_domain="log")
    a3_ckpt = tmp_path / "a3.pt"
    torch.save(
        {
            "epoch": 1,
            "model": a3_model.state_dict(),
            "config": {
                "run_name": "real_a3_no_whitening",
                "loss": "gamma_nll",
                "whitening": False,
                "base_channels": 8,
                "depth": 2,
                "input_domain": "log",
            },
        },
        a3_ckpt,
    )
    res_a3 = evaluate_real(a3_ckpt, test_dir, L=5, batch_size=1, num_workers=0)
    assert res_a3["status"] == "not applicable"
