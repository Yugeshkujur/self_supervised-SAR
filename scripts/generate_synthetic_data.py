"""
Generate synthetic clean reflectivity patches for benchmarking and quickstart.

Creates realistic synthetic reflectivity maps R:
  - Homogeneous regions (water, flat agriculture)
  - Geometric shapes and step edges (urban / field boundaries)
  - Smooth gradients and multi-scale Gaussian textures

Splits into:
  data/processed/patches/clean_train/
  data/processed/patches/clean_val/
  data/processed/patches/clean_test/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.ndimage import gaussian_filter


def generate_patch(patch_size: int = 256, rng: np.random.Generator | None = None) -> np.ndarray:
    """Generate a single diverse, realistic reflectivity pattern R in [0.05, 1.0]."""
    if rng is None:
        rng = np.random.default_rng()

    pattern_type = rng.choice(["texture", "edges", "shapes", "homogeneous", "mixed"])
    H, W = patch_size, patch_size

    if pattern_type == "homogeneous":
        base_val = rng.uniform(0.1, 0.8)
        R = np.full((H, W), base_val, dtype=np.float32)
        R += rng.normal(0, 0.005, (H, W)).astype(np.float32)

    elif pattern_type == "edges":
        # Step edges and stripes (like field boundaries)
        R = np.full((H, W), rng.uniform(0.1, 0.3), dtype=np.float32)
        num_stripes = rng.integers(2, 6)
        coords = np.sort(rng.integers(0, H, size=num_stripes))
        val = rng.uniform(0.4, 0.9)
        for i in range(0, len(coords) - 1, 2):
            R[coords[i] : coords[i + 1], :] = val
        if rng.random() > 0.5:
            R = R.T

    elif pattern_type == "shapes":
        # Rectangles and circles (simulating buildings/settlements)
        R = np.full((H, W), rng.uniform(0.1, 0.25), dtype=np.float32)
        num_shapes = rng.integers(3, 10)
        for _ in range(num_shapes):
            y0, x0 = rng.integers(20, H - 60), rng.integers(20, W - 60)
            sh_h, sh_w = rng.integers(15, 60), rng.integers(15, 60)
            val = rng.uniform(0.5, 1.0)
            if rng.random() > 0.4:
                # Rectangle
                R[y0 : y0 + sh_h, x0 : x0 + sh_w] = val
            else:
                # Ellipse
                yy, xx = np.ogrid[:H, :W]
                mask = ((yy - y0) ** 2 / (sh_h / 2) ** 2 + (xx - x0) ** 2 / (sh_w / 2) ** 2) <= 1
                R[mask] = val

    elif pattern_type == "texture":
        # Multi-scale smoothed noise
        noise1 = rng.standard_normal((H, W)).astype(np.float32)
        noise2 = rng.standard_normal((H, W)).astype(np.float32)
        t1 = gaussian_filter(noise1, sigma=rng.uniform(8.0, 16.0))
        t2 = gaussian_filter(noise2, sigma=rng.uniform(2.0, 5.0))
        combo = t1 * 0.7 + t2 * 0.3
        R = (combo - combo.min()) / (combo.max() - combo.min() + 1e-8)
        R = R * rng.uniform(0.4, 0.8) + 0.1

    else:  # mixed
        base = gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), sigma=12.0)
        base = (base - base.min()) / (base.max() - base.min() + 1e-8) * 0.5 + 0.1
        # Add sharp structure
        y0, x0 = rng.integers(30, H - 70), rng.integers(30, W - 70)
        base[y0 : y0 + 40, x0 : x0 + 40] = rng.uniform(0.7, 0.95)
        R = base

    # Clamp strictly positive reflectivity
    R = np.clip(R, 0.01, 1.0).astype(np.float32)
    return R


def generate_dataset(
    output_dir: str | Path = "data/processed/patches",
    n_train: int = 100,
    n_val: int = 20,
    n_test: int = 20,
    patch_size: int = 256,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    base_dir = Path(output_dir)

    splits = {
        "clean_train": n_train,
        "clean_val": n_val,
        "clean_test": n_test,
    }

    for split_name, count in splits.items():
        split_dir = base_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        print(f"Generating {count} patches for {split_name} in {split_dir}...")
        for i in range(count):
            patch = generate_patch(patch_size=patch_size, rng=rng)
            out_file = split_dir / f"clean_{i:04d}.npy"
            np.save(out_file, patch)

    print("Synthetic dataset generation complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic SAR clean patches.")
    parser.add_argument("--output-dir", type=str, default="data/processed/patches")
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--n-val", type=int, default=20)
    parser.add_argument("--n-test", type=int, default=20)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_dataset(
        output_dir=args.output_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        patch_size=args.patch_size,
        seed=args.seed,
    )
