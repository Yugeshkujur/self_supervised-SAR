"""Tests for Sentinel-1 GRD radiometric calibration and patch split generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from scripts.preprocess_s1_grd import build_real_splits, calibrate_dn_block, parse_calibration_lut


def test_parse_calibration_lut_and_calibrate_dn() -> None:
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <calibration>
      <calibrationVectorList count="2">
        <calibrationVector>
          <line>0</line>
          <pixel count="3">0 2 4</pixel>
          <sigmaNought count="3">10.0 20.0 30.0</sigmaNought>
        </calibrationVector>
        <calibrationVector>
          <line>4</line>
          <pixel count="3">0 2 4</pixel>
          <sigmaNought count="3">20.0 40.0 60.0</sigmaNought>
        </calibrationVector>
      </calibrationVectorList>
    </calibration>
    """
    lines, pixels, lut = parse_calibration_lut(xml)
    assert np.array_equal(lines, np.array([0, 4]))
    assert np.array_equal(pixels, np.array([0.0, 2.0, 4.0]))
    assert lut.shape == (2, 3)

    # At row=2, col=2: A_sigma = 0.5*(20 + 40) = 30.0; DN=60 -> sigma0 = (60/30)^2 = 4.0
    dn = np.full((5, 5), 60, dtype=np.uint16)
    dn[0, 0] = 0  # invalid pixel must stay 0.0
    sig = calibrate_dn_block(dn, row_start=0, lines=lines, pixels=pixels, lut=lut)
    assert sig.dtype == np.float32
    assert sig[0, 0] == 0.0
    assert sig[2, 2] == pytest.approx(4.0, rel=1e-5)


def test_build_real_splits_creates_matching_pairs(tmp_path: Path) -> None:
    tif_dir = tmp_path / "tifs"
    tif_dir.mkdir()
    tifs: list[Path] = []
    transform = from_origin(620000.0, 5056000.0, 10.0, 10.0)
    rng = np.random.default_rng(0)

    for k in range(4):
        p = tif_dir / f"scene_{k}.tif"
        arr = rng.uniform(0.05, 0.5, size=(384, 384)).astype(np.float32)
        with rasterio.open(
            p, "w", driver="GTiff", height=384, width=384, count=1,
            dtype="float32", crs="EPSG:32632", transform=transform, nodata=0.0,
        ) as dst:
            dst.write(arr, 1)
        tifs.append(p)

    patches_root = tmp_path / "patches"
    counts = build_real_splits(tifs, patches_root, patch_size=256, stride=128, min_valid=0.95)
    assert counts["train_pairs"] == 4
    assert counts["val_patches"] == 4
    assert counts["test_patches"] == 4

    train_files = sorted((patches_root / "train").glob("*.npy"))
    pair_files = sorted((patches_root / "pair").glob("*.npy"))
    assert [f.name for f in train_files] == [f.name for f in pair_files]
    assert (patches_root / "test_patch_index.json").exists()
