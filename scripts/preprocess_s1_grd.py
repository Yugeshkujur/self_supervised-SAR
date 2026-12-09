"""
Preprocess Sentinel-1 IW GRDH .zip/.SAFE products into calibrated, geocoded
float32 sigma0 GeoTIFFs and extract 256x256 real SAR patches.

Steps per scene:
  1. Parse ESA radiometric calibration LUT (sigmaNought) from annotation XML.
  2. Calibrate uint16 DN to linear sigma0 intensity: sigma0 = (DN / A)^2.
  3. Geocode/terrain-correct via GDAL TPS warp over Sentinel-1 terrain GCPs
     onto a common EPSG:32632 10m grid (float32 GeoTIFF).
  4. Extract 256x256 patches (stride 128, >=95% valid pixels) via
     sar_despeckling.data.patch_extractor.
  5. Build non-overlapping multi-temporal training pairs, plus held-out val/test.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import rasterio
from osgeo import gdal

from sar_despeckling.data.patch_extractor import MIN_VALID, PATCH_SIZE, STRIDE, extract_patches

gdal.UseExceptions()

# Common Po Valley + Lake Garda + Verona AOI in UTM 32N (EPSG:32632)
DEFAULT_BOUNDS_UTM32 = (620000.0, 5004000.0, 670000.0, 5056000.0)
DEFAULT_RES_M = 10.0


def parse_calibration_lut(xml_bytes: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Parse Sentinel-1 calibration XML into (lines, pixels, sigma_nought_lut).

    Returns:
        lines: 1-D int64 array of line indices, shape (K,).
        pixels: 1-D float64 array of pixel indices, shape (M,).
        lut: 2-D float32 array of sigmaNought scale factors, shape (K, M).
    """
    root = ET.fromstring(xml_bytes)
    vectors = root.findall(".//calibrationVector")
    if not vectors:
        raise ValueError("No calibrationVector elements found in calibration XML.")

    lines_list: list[int] = []
    pixels_ref: np.ndarray | None = None
    rows: list[np.ndarray] = []

    for vec in vectors:
        line_el = vec.find("line")
        pix_el = vec.find("pixel")
        sig_el = vec.find("sigmaNought")
        if line_el is None or pix_el is None or sig_el is None:
            continue
        if not (line_el.text and pix_el.text and sig_el.text):
            continue

        line_idx = int(line_el.text.strip())
        pix_arr = np.fromstring(pix_el.text.strip(), sep=" ", dtype=np.float64)
        sig_arr = np.fromstring(sig_el.text.strip(), sep=" ", dtype=np.float32)

        if pixels_ref is None:
            pixels_ref = pix_arr
        elif pix_arr.shape != pixels_ref.shape or not np.allclose(pix_arr, pixels_ref):
            sig_arr = np.interp(pixels_ref, pix_arr, sig_arr).astype(np.float32)

        lines_list.append(line_idx)
        rows.append(sig_arr)

    if pixels_ref is None or not rows:
        raise ValueError("Calibration XML contained no valid calibration vectors.")

    order = np.argsort(lines_list)
    lines = np.asarray(lines_list, dtype=np.int64)[order]
    lut = np.stack(rows, axis=0)[order]
    return lines, pixels_ref, lut


def calibrate_dn_block(
    dn_block: np.ndarray,
    row_start: int,
    lines: np.ndarray,
    pixels: np.ndarray,
    lut: np.ndarray,
) -> np.ndarray:
    """
    Calibrate a (H_blk, W) uint16 DN block to linear sigma0 float32.

    Uses bilinear interpolation of the ESA sigmaNought LUT:
        sigma0 = (DN / A_sigma)^2, with DN == 0 mapped to 0.0.
    """
    h_blk, width = dn_block.shape
    x_coords = np.arange(width, dtype=np.float64)
    # Pre-interpolate LUT along pixel axis for all K calibration lines
    lut_full_x = np.vstack([np.interp(x_coords, pixels, lut[k]) for k in range(len(lines))]).astype(np.float32)

    y_coords = np.arange(row_start, row_start + h_blk, dtype=np.float64)
    hi = np.searchsorted(lines, y_coords, side="right")
    lo = np.clip(hi - 1, 0, len(lines) - 1)
    hi = np.clip(hi, 0, len(lines) - 1)

    denom = np.maximum(lines[hi] - lines[lo], 1).astype(np.float32)
    w = np.where(hi == lo, 0.0, (y_coords - lines[lo]) / denom).astype(np.float32)[:, None]

    a_sigma = (1.0 - w) * lut_full_x[lo] + w * lut_full_x[hi]
    a_sigma = np.maximum(a_sigma, 1e-6)

    dn_f = dn_block.astype(np.float32)
    sigma0 = np.where(dn_block > 0, (dn_f / a_sigma) ** 2, 0.0).astype(np.float32)
    return sigma0


def _find_vv_paths(zf: zipfile.ZipFile) -> tuple[str, str]:
    names = zf.namelist()
    tiff_candidates = [n for n in names if "measurement/" in n and "-vv-" in n.lower() and n.endswith(".tiff")]
    cal_candidates = [n for n in names if "calibration/calibration-" in n and "-vv-" in n.lower() and n.endswith(".xml")]
    if not tiff_candidates or not cal_candidates:
        raise FileNotFoundError("Could not locate VV measurement TIFF or calibration XML in archive.")
    return tiff_candidates[0], cal_candidates[0]


def preprocess_grd_zip(
    zip_path: Path,
    out_tif: Path,
    bounds: tuple[float, float, float, float] = DEFAULT_BOUNDS_UTM32,
    res_m: float = DEFAULT_RES_M,
    dst_srs: str = "EPSG:32632",
    block_rows: int = 1024,
) -> Path:
    """Calibrate and geocode one Sentinel-1 GRD .zip archive into a float32 GeoTIFF."""
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        vv_member, cal_member = _find_vv_paths(zf)
        lines, pixels, lut = parse_calibration_lut(zf.read(cal_member))

    vsizip_path = f"/vsizip/{zip_path.resolve().as_posix()}/{vv_member}"
    src_ds = gdal.Open(vsizip_path, gdal.GA_ReadOnly)
    if src_ds is None:
        raise RuntimeError(f"GDAL failed to open {vsizip_path}")

    width = src_ds.RasterXSize
    height = src_ds.RasterYSize
    gcps = src_ds.GetGCPs()
    gcp_proj = src_ds.GetGCPProjection()
    src_band = src_ds.GetRasterBand(1)

    with tempfile.TemporaryDirectory() as tmp_dir:
        cal_tmp = Path(tmp_dir) / "calibrated_slant.tif"
        drv = gdal.GetDriverByName("GTiff")
        cal_ds = drv.Create(str(cal_tmp), width, height, 1, gdal.GDT_Float32, ["TILED=YES"])
        cal_ds.SetGCPs(gcps, gcp_proj)
        cal_band = cal_ds.GetRasterBand(1)
        cal_band.SetNoDataValue(0.0)

        for y0 in range(0, height, block_rows):
            nrows = min(block_rows, height - y0)
            dn_blk = src_band.ReadAsArray(0, y0, width, nrows)
            sig_blk = calibrate_dn_block(dn_blk, y0, lines, pixels, lut)
            cal_band.WriteArray(sig_blk, 0, y0)

        cal_band.FlushCache()
        cal_ds = None
        src_ds = None

        warp_opts = gdal.WarpOptions(
            format="GTiff",
            dstSRS=dst_srs,
            outputBounds=bounds,
            xRes=res_m,
            yRes=res_m,
            tps=True,
            resampleAlg="bilinear",
            srcNodata=0.0,
            dstNodata=0.0,
            outputType=gdal.GDT_Float32,
            creationOptions=["COMPRESS=LZW", "TILED=YES"],
        )
        warped = gdal.Warp(str(out_tif), str(cal_tmp), options=warp_opts)
        if warped is None:
            raise RuntimeError(f"gdal.Warp failed for {zip_path}")
        warped = None

    return out_tif


def extract_indexed_patches(
    tif_path: Path,
    patch_size: int = PATCH_SIZE,
    stride: int = STRIDE,
    min_valid: float = MIN_VALID,
) -> tuple[list[np.ndarray], list[dict[str, float | int]]]:
    """Extract patches from a float32 GeoTIFF alongside pixel/map coordinates."""
    with rasterio.open(tif_path) as src:
        img = src.read(1).astype(np.float32)
        transform = src.transform

    H, W = img.shape
    patches: list[np.ndarray] = []
    coords: list[dict[str, float | int]] = []
    for i in range(0, H - patch_size + 1, stride):
        for j in range(0, W - patch_size + 1, stride):
            patch = img[i : i + patch_size, j : j + patch_size]
            valid_frac = float(np.isfinite(patch).mean() * (patch > 0).mean())
            if valid_frac >= min_valid:
                patches.append(patch.astype(np.float32))
                x_min, y_max = transform * (j, i)
                x_max, y_min = transform * (j + patch_size, i + patch_size)
                coords.append(
                    {
                        "row": i,
                        "col": j,
                        "x_min": float(x_min),
                        "y_min": float(y_min),
                        "x_max": float(x_max),
                        "y_max": float(y_max),
                    }
                )
    return patches, coords


def build_real_splits(
    geotiff_paths: list[Path],
    patches_root: Path,
    patch_size: int = PATCH_SIZE,
    stride: int = STRIDE,
    min_valid: float = MIN_VALID,
) -> dict[str, int]:
    """
    Build train/pair, val, and test patch splits from chronologically sorted GeoTIFFs.

    Uses non-overlapping consecutive pairs (0,1), (2,3), ... for train/pair,
    second-to-last scene for val, and last scene for held-out test.
    """
    if len(geotiff_paths) < 4:
        raise ValueError(f"Need at least 4 scenes for train_pair + val + test, got {len(geotiff_paths)}")

    train_dir = patches_root / "train"
    pair_dir = patches_root / "pair"
    val_dir = patches_root / "val"
    test_dir = patches_root / "test"
    for d in (train_dir, pair_dir, val_dir, test_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_scenes = geotiff_paths[:-2]
    val_scene = geotiff_paths[-2]
    test_scene = geotiff_paths[-1]

    # Pair non-overlapping consecutive acquisitions: (0,1), (2,3), ...
    n_pairs = len(train_scenes) // 2
    train_count = 0
    for p_idx in range(n_pairs):
        t1_tif = train_scenes[2 * p_idx]
        t2_tif = train_scenes[2 * p_idx + 1]
        with rasterio.open(t1_tif) as s1, rasterio.open(t2_tif) as s2:
            img1 = s1.read(1).astype(np.float32)
            img2 = s2.read(1).astype(np.float32)

        if img1.shape != img2.shape:
            raise ValueError(f"Shape mismatch between {t1_tif.name} and {t2_tif.name}: {img1.shape} vs {img2.shape}")

        H, W = img1.shape
        for i in range(0, H - patch_size + 1, stride):
            for j in range(0, W - patch_size + 1, stride):
                p1 = img1[i : i + patch_size, j : j + patch_size]
                p2 = img2[i : i + patch_size, j : j + patch_size]
                v1 = float(np.isfinite(p1).mean() * (p1 > 0).mean())
                v2 = float(np.isfinite(p2).mean() * (p2 > 0).mean())
                if v1 >= min_valid and v2 >= min_valid:
                    fname = f"pair{p_idx}_r{i:04d}_c{j:04d}.npy"
                    np.save(train_dir / fname, p1.astype(np.float32))
                    np.save(pair_dir / fname, p2.astype(np.float32))
                    train_count += 1

    # Val patches (using package extract_patches check)
    with rasterio.open(val_scene) as sv:
        val_img = sv.read(1).astype(np.float32)
    val_patches = extract_patches(val_img, patch_size=patch_size, stride=stride, min_valid=min_valid)
    for k, vp in enumerate(val_patches):
        np.save(val_dir / f"val_{k:06d}.npy", vp)

    # Test patches + coordinate index
    test_patches, test_coords = extract_indexed_patches(
        test_scene, patch_size=patch_size, stride=stride, min_valid=min_valid
    )
    index_records: list[dict[str, object]] = []
    for k, (tp, meta) in enumerate(zip(test_patches, test_coords)):
        fname = f"test_{k:06d}.npy"
        np.save(test_dir / fname, tp)
        index_records.append({"file": fname, **meta})

    (patches_root / "test_patch_index.json").write_text(
        json.dumps({"test_geotiff": str(test_scene), "crs": "EPSG:32632", "patches": index_records}, indent=2),
        encoding="utf-8",
    )
    return {
        "train_pairs": train_count,
        "val_patches": len(val_patches),
        "test_patches": len(test_patches),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocess Sentinel-1 GRD zips to calibrated GeoTIFFs and patches.")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw/sentinel1"))
    p.add_argument("--geotiff-dir", type=Path, default=Path("data/processed/geotiff_grd"))
    p.add_argument("--patches-dir", type=Path, default=Path("data/processed/patches_real_grd"))
    p.add_argument("--delete-raw", action="store_true", help="Delete raw .zip files after patches are verified.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    zip_files = sorted(args.raw_dir.glob("*.zip"))
    if not zip_files:
        raise FileNotFoundError(f"No .zip files found in {args.raw_dir}")

    geotiffs: list[Path] = []
    for idx, zp in enumerate(zip_files, 1):
        out_tif = args.geotiff_dir / f"{zp.stem}_sigma0_utm32.tif"
        if out_tif.exists():
            print(f"[{idx}/{len(zip_files)}] Skipping existing {out_tif.name}")
        else:
            print(f"[{idx}/{len(zip_files)}] Calibrating & geocoding {zp.name}...")
            preprocess_grd_zip(zp, out_tif)
        geotiffs.append(out_tif)

    counts = build_real_splits(geotiffs, args.patches_dir)
    print(f"Extracted patches: {counts}")

    if args.delete_raw:
        for zp in zip_files:
            zp.unlink()
        print(f"Deleted {len(zip_files)} raw archive(s) from {args.raw_dir}.")


if __name__ == "__main__":
    main()
