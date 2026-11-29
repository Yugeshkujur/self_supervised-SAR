"""
PyTorch Dataset classes for SAR despeckling.

SARPatchDataset:    Loads pre-extracted 256×256 SAR patches from disk
                    (Sentinel-1 GRD/SLC GeoTIFF patches).

SyntheticSARDataset: On-the-fly synthetic speckle from clean optical images
                     (SEN12MS Sentinel-2 patches or any float32 rasters).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .synthetic import add_speckle, generate_paired_looks, log_speckle_bias

__all__ = ["SARPatchDataset", "SyntheticSARDataset"]


# ---------------------------------------------------------------------------
# Real SAR patch dataset
# ---------------------------------------------------------------------------

class SARPatchDataset(Dataset):
    """
    Dataset of pre-extracted SAR intensity patches stored as .npy files.

    Directory layout:
        patch_dir/
            patch_0000.npy    # float32, shape (H, W) or (C, H, W)
            patch_0001.npy
            ...

    Returns pairs (I1_patch, I2_patch) from adjacent temporal acquisitions,
    or the same patch twice if only one acquisition is available.

    Args:
        patch_dir:    Path to directory of .npy patch files.
        L:            Number of looks (used for log-domain bias correction).
        input_domain: 'log' or 'intensity'. Controls network input normalisation.
        augment:      Whether to apply random flips and 90° rotations.
        pair_dir:     Optional second patch directory for N2N paired training.
                      If None, single-image (Noise2Void-style) training is used.
    """

    def __init__(
        self,
        patch_dir: str | Path,
        L: int = 1,
        input_domain: str = "log",
        augment: bool = True,
        pair_dir: str | Path | None = None,
    ) -> None:
        self.patch_dir    = Path(patch_dir)
        self.pair_dir     = Path(pair_dir) if pair_dir else None
        self.L            = L
        self.input_domain = input_domain
        self.augment      = augment
        self._bias        = log_speckle_bias(L)

        self.files = sorted(self.patch_dir.glob("*.npy"))
        if not self.files:
            raise FileNotFoundError(f"No .npy patches found in {self.patch_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def _load(self, path: Path) -> np.ndarray:
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 2:
            arr = arr[np.newaxis]   # (1, H, W)
        return arr

    def _preprocess(self, I: np.ndarray) -> np.ndarray:
        """Convert intensity to network input domain."""
        I = np.maximum(I, 1e-7)
        if self.input_domain == "log":
            y = np.log(I) - self._bias   # bias-corrected log-intensity
            return y
        return I   # intensity domain

    def _augment(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Random flip H/V and random 90° rotation (applied identically to both)."""
        if np.random.rand() < 0.5:
            x, y = x[:, ::-1, :].copy(), y[:, ::-1, :].copy()   # flip H
        if np.random.rand() < 0.5:
            x, y = x[:, :, ::-1].copy(), y[:, :, ::-1].copy()   # flip V
        k = np.random.randint(4)
        x = np.rot90(x, k, axes=(1, 2)).copy()
        y = np.rot90(y, k, axes=(1, 2)).copy()
        return x, y

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        I1_arr = self._load(self.files[idx])

        if self.pair_dir is not None:
            pair_path = self.pair_dir / self.files[idx].name
            I2_arr = self._load(pair_path) if pair_path.exists() else I1_arr
        else:
            I2_arr = I1_arr   # single-image mode (Noise2Void)

        x1 = self._preprocess(I1_arr)
        x2 = self._preprocess(I2_arr)

        if self.augment:
            x1, x2 = self._augment(x1, x2)

        return torch.from_numpy(x1), torch.from_numpy(x2)


# ---------------------------------------------------------------------------
# Synthetic dataset (on-the-fly speckle)
# ---------------------------------------------------------------------------

class SyntheticSARDataset(Dataset):
    """
    On-the-fly synthetic dataset: load clean optical patches, add Gamma speckle.

    Args:
        clean_dir:    Directory of .npy clean reflectivity patches (float32, (H, W)).
        L:            Number of looks.
        input_domain: 'log' or 'intensity'.
        augment:      Random flip/rotation.
        correlated:   If True, adds correlated speckle (PSF convolution).
    """

    def __init__(
        self,
        clean_dir: str | Path,
        L: int = 1,
        input_domain: str = "log",
        augment: bool = True,
        correlated: bool = False,
    ) -> None:
        self.clean_dir    = Path(clean_dir)
        self.L            = L
        self.input_domain = input_domain
        self.augment      = augment
        self.correlated   = correlated
        self._bias        = log_speckle_bias(L)

        self.files = sorted(self.clean_dir.glob("*.npy"))
        if not self.files:
            raise FileNotFoundError(f"No .npy clean patches found in {self.clean_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def _preprocess(self, I: np.ndarray) -> np.ndarray:
        I = np.maximum(I, 1e-7)
        if self.input_domain == "log":
            return np.log(I) - self._bias
        return I

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor]:
        R = np.load(self.files[idx]).astype(np.float32)
        if R.ndim == 2:
            R = R[np.newaxis]   # (1, H, W)

        R_squeezed = R[0]   # (H, W) for speckle generator

        if self.correlated:
            from .synthetic import add_correlated_speckle
            I1 = add_correlated_speckle(R_squeezed, self.L)[np.newaxis]
            I2 = add_correlated_speckle(R_squeezed, self.L)[np.newaxis]
        else:
            I1_sq, I2_sq = generate_paired_looks(R_squeezed, self.L)
            I1, I2 = I1_sq[np.newaxis], I2_sq[np.newaxis]

        x1 = self._preprocess(I1)
        x2 = self._preprocess(I2)

        if self.augment:
            # Apply same augmentation to x1, x2, and R
            if np.random.rand() < 0.5:
                x1, x2, R = x1[:, ::-1, :].copy(), x2[:, ::-1, :].copy(), R[:, ::-1, :].copy()
            if np.random.rand() < 0.5:
                x1, x2, R = x1[:, :, ::-1].copy(), x2[:, :, ::-1].copy(), R[:, :, ::-1].copy()
            k = np.random.randint(4)
            x1 = np.rot90(x1, k, axes=(1, 2)).copy()
            x2 = np.rot90(x2, k, axes=(1, 2)).copy()
            R  = np.rot90(R,  k, axes=(1, 2)).copy()

        return (
            torch.from_numpy(x1),   # input to network
            torch.from_numpy(x2),   # target (second look)
            torch.from_numpy(R),    # clean R for PSNR evaluation
        )
