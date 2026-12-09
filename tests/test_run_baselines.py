"""Tests for Step 9 baseline evaluation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.run_baselines import _compute_grd_metrics, _symetrise_slc


def test_symetrise_slc_preserves_shape_and_energy() -> None:
    rng = np.random.default_rng(0)
    re = rng.standard_normal((64, 64)).astype(np.float32)
    im = rng.standard_normal((64, 64)).astype(np.float32)
    re_s, im_s = _symetrise_slc(re, im)
    assert re_s.shape == (64, 64) and im_s.shape == (64, 64)
    np.testing.assert_allclose(np.sum(re**2 + im**2), np.sum(re_s**2 + im_s**2), rtol=1e-4)


def test_compute_grd_metrics_returns_expected_keys() -> None:
    rng = np.random.default_rng(1)
    noisys = [rng.uniform(0.05, 0.5, size=(64, 64)).astype(np.float32) for _ in range(2)]
    preds = [n.copy() for n in noisys]
    res_no_roi = _compute_grd_metrics(preds, noisys, ["a.npy", "b.npy"], None, None)
    assert res_no_roi["n_patches"] == 2
    assert res_no_roi["RadBias_mean"] is None

    res = _compute_grd_metrics(preds, noisys, ["a.npy", "b.npy"], None, None, hom_indices=[0, 1])
    assert res["n_patches"] == 2
    assert res["RadBias_mean"] == pytest.approx(1.0, rel=1e-5)
    assert res["ratio_mean"] == pytest.approx(1.0, rel=1e-5)
