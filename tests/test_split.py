"""Task 1: Verify zero scene-ID overlap across train/val/test splits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from scripts.preprocess_s1_grd import build_real_splits


def test_build_real_splits_zero_scene_id_overlap(tmp_path: Path) -> None:
    """Each split must come from disjoint source Sentinel-1 scene IDs."""
    tif_dir = tmp_path / "tifs"
    tif_dir.mkdir()
    tf = from_origin(620000.0, 5056000.0, 10.0, 10.0)
    rng = np.random.default_rng(42)

    scene_names = [f"SCENE_{k:02d}" for k in range(6)]
    tifs: list[Path] = []
    # Encode unique scene tag in pixel [0, 0] (with >95% valid >= 0.1 elsewhere)
    for k, name in enumerate(scene_names):
        p = tif_dir / f"{name}.tif"
        arr = np.full((256, 256), float(k + 1), dtype=np.float32)
        arr += rng.uniform(0.01, 0.05, size=(256, 256)).astype(np.float32)
        with rasterio.open(
            p, "w", driver="GTiff", height=256, width=256, count=1,
            dtype="float32", crs="EPSG:32632", transform=tf, nodata=0.0,
        ) as dst:
            dst.write(arr, 1)
        tifs.append(p)

    patches_root = tmp_path / "patches"
    build_real_splits(tifs, patches_root, patch_size=256, stride=128, min_valid=0.95)

    train_means = {round(float(np.load(f).mean())) for f in (patches_root / "train").glob("*.npy")}
    pair_means = {round(float(np.load(f).mean())) for f in (patches_root / "pair").glob("*.npy")}
    val_means = {round(float(np.load(f).mean())) for f in (patches_root / "val").glob("*.npy")}
    test_means = {round(float(np.load(f).mean())) for f in (patches_root / "test").glob("*.npy")}

    assert train_means == {1, 3}
    assert pair_means == {2, 4}
    assert val_means == {5}
    assert test_means == {6}
    assert (train_means | pair_means).isdisjoint(val_means)
    assert (train_means | pair_means).isdisjoint(test_means)
    assert val_means.isdisjoint(test_means)


def test_real_grd_split_has_disjoint_test_scene() -> None:
    """Verify on-disk real GRD test_patch_index.json uses only the held-out test scene."""
    idx_path = Path(__file__).resolve().parent.parent / "data/processed/patches_real_grd/test_patch_index.json"
    if not idx_path.exists():
        return
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    geotiff_dir = Path(__file__).resolve().parent.parent / "data/processed/geotiff_grd"
    all_tifs = sorted(geotiff_dir.glob("*.tif"))
    test_tif_name = Path(idx_data["test_geotiff"]).name
    assert test_tif_name == all_tifs[-1].name
    assert all_tifs[-2].name != test_tif_name
    assert test_tif_name not in [p.name for p in all_tifs[:-2]]
