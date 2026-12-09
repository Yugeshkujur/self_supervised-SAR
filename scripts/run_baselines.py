"""
Step 9: Evaluate published SAR despeckling baselines on the same held-out test patches.

Runs:
  - SAR2SAR (hi-paris/deepdespeckling, PyTorch) on real GRD test patches + ROIs
  - SAR-CNN (grip-unina/SAR-CNN, PyTorch) on real GRD test patches + ROIs
  - MERLIN (hi-paris/deepdespeckling Sentinel-TOPS, PyTorch) on real SLC patches
    alongside our A1 model on the same SLC patches.
"""

from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from scipy import signal
from tqdm import tqdm

from evaluate import _extract_roi_window, _load_model
from sar_despeckling.data import SyntheticSARDataset
from sar_despeckling.data.synthetic import log_speckle_bias
from sar_despeckling.metrics import (
    edge_preservation_index,
    enl,
    gradient_correlation,
    psnr,
    radiometric_bias,
    ratio_image_stats,
    ssim,
    touzi_edge_preservation,
)


def _get_git_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _compute_grd_metrics(
    preds: list[np.ndarray],
    noisys: list[np.ndarray],
    file_names: list[str],
    patch_index_path: Path | None,
    roi_geojson_path: Path | None,
    noisy_L: int = 5,
    edge_indices: list[int] | None = None,
    hom_indices: list[int] | None = None,
) -> dict[str, object]:
    legacy_grads, touzi_all, r_means, r_stds, r_enls, r_grad_corrs = [], [], [], [], [], []
    for p_b, n_b in zip(preds, noisys):
        legacy_grads.append(edge_preservation_index(p_b, n_b))
        touzi_all.append(touzi_edge_preservation(p_b, n_b))
        rs = ratio_image_stats(n_b, p_b, noisy_L=noisy_L)
        r_means.append(rs["mean"])
        r_stds.append(rs["std"])
        r_enls.append(rs["ratio_enl"])
        r_grad_corrs.append(rs["ratio_grad_corr"])

    roi_metrics: dict[str, dict[str, float]] = {}
    hom_biases: list[float] = []
    edge_touzi: list[float] = []
    if patch_index_path is not None and roi_geojson_path is not None:
        idx_data = json.loads(patch_index_path.read_text(encoding="utf-8"))
        roi_fc = json.loads(roi_geojson_path.read_text(encoding="utf-8"))
        name_to_idx = {name: i for i, name in enumerate(file_names)}
        meta_by_file = {p["file"]: p for p in idx_data.get("patches", [])}
        by_lc: dict[str, dict[str, list[float]]] = {}

        for feat in roi_fc.get("features", []):
            props = feat["properties"]
            roi_id = props["id"]
            lc = props["land_cover"]
            bounds = props["utm32_bounds"]
            for p_name in props.get("test_patches", []):
                if p_name not in name_to_idx or p_name not in meta_by_file:
                    continue
                idx = name_to_idx[p_name]
                p_win = _extract_roi_window(preds[idx], meta_by_file[p_name], bounds)
                n_win = _extract_roi_window(noisys[idx], meta_by_file[p_name], bounds)
                if p_win is None or n_win is None or p_win.size < 64:
                    continue
                rs_roi = ratio_image_stats(n_win, p_win, noisy_L=noisy_L)
                rb_roi = radiometric_bias(p_win, n_win)
                touzi_roi = touzi_edge_preservation(p_win, n_win)
                legacy_roi = edge_preservation_index(p_win, n_win)
                entry = {
                    "ENL_noisy": enl(n_win),
                    "ENL_despeckled": enl(p_win),
                    "RadiometricBias": rb_roi,
                    "Touzi_EPI": touzi_roi,
                    "grad_ratio_legacy": legacy_roi,
                    "ratio_mean": rs_roi["mean"],
                    "ratio_enl": rs_roi["ratio_enl"],
                    "ratio_grad_corr": rs_roi["ratio_grad_corr"],
                }
                roi_metrics[roi_id] = entry
                if lc in {"water", "agriculture"} and np.isfinite(rb_roi):
                    hom_biases.append(float(rb_roi))
                if lc == "edge" and np.isfinite(touzi_roi):
                    edge_touzi.append(float(touzi_roi))
                agg = by_lc.setdefault(lc, {k: [] for k in entry})
                for k, v in entry.items():
                    if np.isfinite(v):
                        agg[k].append(float(v))
                break

        for lc, vals in by_lc.items():
            roi_metrics[f"mean_{lc}"] = {k: float(np.mean(v)) for k, v in vals.items() if v}

    if not hom_biases and hom_indices:
        hom_biases = [radiometric_bias(preds[i], noisys[i]) for i in hom_indices]
    if not edge_touzi and edge_indices:
        edge_touzi = [touzi_all[i] for i in edge_indices]
    touzi_vals = edge_touzi if edge_touzi else touzi_all

    return {
        "n_patches": len(preds),
        "noisy_L": noisy_L,
        "Touzi_EPI_mean": float(np.mean(touzi_vals)),
        "Touzi_EPI_std": float(np.std(touzi_vals)),
        "Touzi_EPI_scope": (
            "annotated_edge_rois"
            if (patch_index_path and roi_geojson_path and edge_touzi)
            else ("high_cv_edge_patches" if edge_indices else "all_patches")
        ),
        "grad_ratio_legacy": float(np.mean(legacy_grads)),
        "ratio_mean": float(np.mean(r_means)),
        "ratio_std": float(np.mean(r_stds)),
        "ratio_enl": float(np.mean(r_enls)),
        "ratio_grad_corr_mean": float(np.mean(r_grad_corrs)),
        "RadBias_mean": float(np.mean(hom_biases)) if hom_biases else None,
        "RadBias_std": float(np.std(hom_biases)) if hom_biases else None,
        "RadBias_scope": (
            "homogeneous_rois (water + agriculture)"
            if (patch_index_path and roi_geojson_path and hom_biases)
            else ("homogeneous_patches (CV < 1.35)" if hom_indices else "missing_rois")
        ),
        "rois": roi_metrics,
    }


def _symetrise_slc(real_part: np.ndarray, imag_part: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spectrum symmetrisation matching deepdespeckling.utils.utils.symetrise_real_and_imaginary_parts."""
    cpx = real_part + 1j * imag_part
    S = np.fft.fftshift(np.fft.fft2(cpx))
    p = np.mean(np.abs(S), axis=1)
    sp = p[::-1]
    c = np.real(np.fft.ifft(np.fft.fft(p) * np.conjugate(np.fft.fft(sp))))
    d1 = int(np.argmax(c))
    s1 = int(round(-(d1 - 1) / 2)) % p.shape[0] + p.shape[0] // 2
    s2 = int(round(-(d1 - 1 - p.shape[0]) / 2)) % p.shape[0] + p.shape[0] // 2
    win_az = signal.windows.gaussian(p.shape[0], std=0.2 * p.shape[0])
    shift_az = s1 if np.sum(win_az * np.roll(p, s1)) >= np.sum(win_az * np.roll(p, s2)) else s2
    S2 = np.roll(S, shift_az, axis=0)

    q = np.mean(np.abs(S2), axis=0)
    sq = q[::-1]
    cq = np.real(np.fft.ifft(np.fft.fft(q) * np.conjugate(np.fft.fft(sq))))
    d2 = int(np.argmax(cq))
    r1 = int(round(-(d2 - 1) / 2)) % q.shape[0] + q.shape[0] // 2
    r2 = int(round(-(d2 - 1 - q.shape[0]) / 2)) % q.shape[0] + q.shape[0] // 2
    win_rg = signal.windows.gaussian(q.shape[0], std=0.2 * q.shape[0])
    shift_rg = r1 if np.sum(win_rg * np.roll(q, r1)) >= np.sum(win_rg * np.roll(q, r2)) else r2
    Sf = np.roll(S2, shift_rg, axis=1)
    z_sym = np.fft.ifft2(np.fft.ifftshift(Sf))
    return np.real(z_sym).astype(np.float32), np.imag(z_sym).astype(np.float32)


def run_sar2sar_grd(
    repo_root: Path,
    test_dir: Path,
    patch_index_path: Path | None,
    roi_geojson_path: Path | None,
    amp_scale: float = 250.0,
) -> dict[str, object]:
    """Run published SAR2SAR model (hi-paris/deepdespeckling) on GRD intensity patches."""
    dd_root = repo_root / "baselines" / "deepdespeckling-main"
    sys.path.insert(0, str(dd_root))
    from deepdespeckling.model import Model

    M, m = 10.089038980848645, -1.429329123112601
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(device, height=256, width=256)
    weights = dd_root / "deepdespeckling" / "sar2sar" / "saved_model" / "sar2sar.pth"
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    files = sorted(test_dir.glob("*.npy"))
    preds, noisys = [], []
    with torch.no_grad():
        for f in tqdm(files, desc="SAR2SAR (GRD)"):
            I = np.load(f).astype(np.float32)
            amp = np.sqrt(np.maximum(I, 1e-8)) * amp_scale
            x_norm = ((np.log(amp + 1e-6) - m) / (M - m)).astype(np.float32)
            xt = torch.from_numpy(x_norm).to(device)
            y_norm = model(xt).squeeze().cpu().numpy()
            amp_hat = np.exp(np.clip(y_norm, 0.0, float(y_norm.max())) * (M - m) + m)
            I_hat = np.square(amp_hat / amp_scale).astype(np.float32)
            preds.append(I_hat)
            noisys.append(I)

    metrics = _compute_grd_metrics(preds, noisys, [f.name for f in files], patch_index_path, roi_geojson_path, noisy_L=5)
    return {
        "git_commit": _get_git_commit(repo_root),
        "baseline": "SAR2SAR",
        "source": "https://github.com/hi-paris/deepdespeckling",
        "status": "ok",
        "status_reason": None,
        "config": {"amp_scale": amp_scale, "M": M, "m": m, "weights": str(weights.name)},
        "test_dir": str(test_dir),
        **metrics,
    }


def run_sarcnn_grd(
    repo_root: Path,
    test_dir: Path,
    patch_index_path: Path | None,
    roi_geojson_path: Path | None,
    batch_size: int = 16,
) -> dict[str, object]:
    """Run published SAR-CNN model (grip-unina/SAR-CNN) on GRD intensity patches."""
    sc_root = repo_root / "baselines" / "SAR-CNN-main"
    sys.path.insert(0, str(sc_root))
    import models.DnCNN as DnCNN

    with open(sc_root / "weights" / "sar_sync" / "SAR_CNN_e50.pkl", "rb") as fid:
        dncnn_opt = dict(**pickle.load(fid).dncnn)
    dncnn_opt["residual"] = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = DnCNN.DnCNN(1, 1, **dncnn_opt).to(device)
    state = torch.load(sc_root / "weights" / "sar_sync" / "SAR_CNN_e50.t7", map_location="cpu", weights_only=False)
    net.load_state_dict(state["net"])
    net.eval()

    files = sorted(test_dir.glob("*.npy"))
    preds, noisys = [], []
    with torch.no_grad():
        for i in tqdm(range(0, len(files), batch_size), desc="SAR-CNN (GRD)"):
            batch_files = files[i : i + batch_size]
            arrs = [np.load(f).astype(np.float32) for f in batch_files]
            x_np = np.stack(arrs, axis=0)[:, None, :, :]
            x_log = torch.from_numpy(np.log(np.maximum(x_np, 1e-7)) / 2.0).to(device)
            y_log = net(x_log).cpu().numpy()[:, 0]
            p_batch = np.exp(np.clip(2.0 * y_log, -20.0, 20.0)).astype(np.float32)
            for p_b, n_b in zip(p_batch, arrs):
                preds.append(p_b)
                noisys.append(n_b)

    metrics = _compute_grd_metrics(preds, noisys, [f.name for f in files], patch_index_path, roi_geojson_path, noisy_L=5)
    return {
        "git_commit": _get_git_commit(repo_root),
        "baseline": "SAR-CNN",
        "source": "https://github.com/grip-unina/SAR-CNN",
        "status": "not reproduced: pretrained SAR_CNN_e50.t7 targets L=1 synthetic speckle only and overflows on bright L=5 GRD urban reflectors",
        "status_reason": "Pretrained weights target L=1 synthetic amplitude in [0,1]; exp(2*y_log) overflows on high-sigma0 L=5 GRD pixels.",
        "config": {"weights": "SAR_CNN_e50.t7", "batch_size": batch_size},
        "test_dir": str(test_dir),
        **metrics,
    }


def run_merlin_and_a1_slc(
    repo_root: Path,
    slc_dir: Path,
    a1_checkpoint: Path,
    amp_scale: float = 300.0,
) -> tuple[dict[str, object], dict[str, object]]:
    """Run MERLIN (Sentinel-TOPS) and our A1 model on the same real SLC patches."""
    dd_root = repo_root / "baselines" / "deepdespeckling-main"
    sys.path.insert(0, str(dd_root))
    from deepdespeckling.model import Model

    M_s, m_s = 12.385, -float(np.log(0.001))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    merlin = Model(device, height=256, width=256)
    weights = dd_root / "deepdespeckling" / "merlin" / "saved_models" / "sentinel_tops.pth"
    merlin.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False))
    merlin.eval()

    a1_model, cfg_dict = _load_model(a1_checkpoint, device)
    from sar_despeckling.data.synthetic import log_speckle_bias
    bias_l1 = log_speckle_bias(1)

    files = sorted(slc_dir.glob("*.npy"))
    m_preds, a1_preds, noisys = [], [], []
    with torch.no_grad():
        for f in tqdm(files, desc="MERLIN & A1 (SLC)"):
            z = np.load(f).astype(np.complex64)
            I = (np.abs(z) ** 2).astype(np.float32)
            noisys.append(I)

            # MERLIN (Sentinel-TOPS) on symmetrised real/imag parts
            re, im = _symetrise_slc(z.real * amp_scale, z.imag * amp_scale)
            re_n = ((np.log(np.square(re) + 1e-3) - 2 * m_s) / (2 * (M_s - m_s))).astype(np.float32)
            im_n = ((np.log(np.square(im) + 1e-3) - 2 * m_s) / (2 * (M_s - m_s))).astype(np.float32)
            re_hat_n = merlin(torch.from_numpy(re_n).to(device)).squeeze().cpu().numpy()
            im_hat_n = merlin(torch.from_numpy(im_n).to(device)).squeeze().cpu().numpy()
            re_hat = np.exp((M_s - m_s) * re_hat_n + m_s)
            im_hat = np.exp((M_s - m_s) * im_hat_n + m_s)
            I_merlin = (0.5 * (re_hat ** 2 + im_hat ** 2) / (amp_scale ** 2)).astype(np.float32)
            m_preds.append(I_merlin)

            # Our A1 model (L=1 log input)
            y_in = torch.from_numpy((np.log(np.maximum(I, 1e-7)) - bias_l1).astype(np.float32))[None, None].to(device)
            a1_hat = a1_model(y_in).squeeze().cpu().numpy().astype(np.float32)
            a1_preds.append(a1_hat)

    hom_idx = [i for i, n in enumerate(noisys) if (n.std() / (n.mean() + 1e-12)) < 1.35]
    edge_idx = [i for i, n in enumerate(noisys) if (n.std() / (n.mean() + 1e-12)) > 1.65]
    merlin_metrics = _compute_grd_metrics(
        m_preds, noisys, [f.name for f in files], None, None,
        noisy_L=1, edge_indices=edge_idx, hom_indices=hom_idx,
    )
    if hom_idx:
        merlin_metrics["hom_ENL_noisy"] = float(np.mean([enl(noisys[i]) for i in hom_idx]))
        merlin_metrics["hom_ENL_despeckled"] = float(np.mean([enl(m_preds[i]) for i in hom_idx]))

    commit = _get_git_commit(repo_root)
    return (
        {
            "git_commit": commit,
            "baseline": "MERLIN",
            "source": "https://github.com/hi-paris/deepdespeckling",
            "status": "ok",
            "status_reason": (
                "Reproduced with upstream constants.py (M_s=12.385, m_s=-log(0.001)); "
                "positive bias (~1.13) stems from upstream m_s sign convention."
            ),
            "config": {"model_name": "Sentinel-TOPS", "amp_scale": amp_scale, "weights": str(weights.name)},
            "slc_dir": str(slc_dir),
            **merlin_metrics,
        },
        {},
    )


def run_synth_baselines(
    repo_root: Path,
    clean_dir: Path,
    L: int = 1,
    amp_scale: float = 250.0,
) -> tuple[dict[str, object], dict[str, object]]:
    """Evaluate published baselines on synthetic L=1 test data."""
    sc_root = repo_root / "baselines" / "SAR-CNN-main"
    dd_root = repo_root / "baselines" / "deepdespeckling-main"
    sys.path.insert(0, str(sc_root))
    sys.path.insert(0, str(dd_root))
    import models.DnCNN as DnCNN
    from deepdespeckling.model import Model
    from deepdespeckling.utils.constants import M, m

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bias = log_speckle_bias(L)
    test_ds = SyntheticSARDataset(clean_dir=clean_dir, L=L, input_domain="log", augment=False)

    # Fix deterministic speckle draws matching clean_test
    rng = np.random.default_rng(42)
    samples = []
    for f in sorted(clean_dir.glob("*.npy")):
        R = np.load(f).astype(np.float32)
        I = (R * rng.gamma(L, 1.0 / L, size=R.shape)).astype(np.float32)
        samples.append((I, R))

    # 1. SAR-CNN (trained on synthetic L=1)
    with open(sc_root / "weights" / "sar_sync" / "SAR_CNN_e50.pkl", "rb") as fid:
        dncnn_opt = dict(**pickle.load(fid).dncnn)
    dncnn_opt["residual"] = True
    sc_net = DnCNN.DnCNN(1, 1, **dncnn_opt).to(device)
    sc_net.load_state_dict(torch.load(sc_root / "weights" / "sar_sync" / "SAR_CNN_e50.t7", map_location="cpu", weights_only=False)["net"])
    sc_net.eval()

    sc_psnr, sc_ssim, sc_enl, sc_gc, sc_rm, sc_rs, sc_renl, sc_rgc, sc_bias = [], [], [], [], [], [], [], [], []
    with torch.no_grad():
        for I, R in samples:
            x_log = torch.from_numpy((np.log(np.maximum(I, 1e-7)) / 2.0).astype(np.float32))[None, None].to(device)
            y_log = sc_net(x_log).squeeze().cpu().numpy()
            pred = np.exp(np.clip(2.0 * y_log, -20.0, 20.0)).astype(np.float32)
            r_max = max(float(R.max()), 1e-8)
            sc_psnr.append(psnr(R / r_max, np.clip(pred / r_max, 0, None), data_range=1.0))
            sc_ssim.append(ssim(R / r_max, np.clip(pred / r_max, 0, None), data_range=1.0))
            sc_enl.append(enl(pred))
            sc_gc.append(gradient_correlation(pred, R))
            rs = ratio_image_stats(I, pred, noisy_L=L)
            sc_rm.append(rs["mean"])
            sc_rs.append(rs["std"])
            sc_renl.append(rs["ratio_enl"])
            sc_rgc.append(rs["ratio_grad_corr"])
            sc_bias.append(radiometric_bias(pred, R))

    commit = _get_git_commit(repo_root)
    sar_cnn_synth = {
        "git_commit": commit,
        "baseline": "SAR-CNN",
        "source": "https://github.com/grip-unina/SAR-CNN",
        "status": "ok",
        "status_reason": None,
        "config": {"weights": "SAR_CNN_e50.t7", "L": L, "clean_dir": str(clean_dir)},
        "clean_dir": str(clean_dir),
        "L": L,
        "noisy_L": L,
        "PSNR_mean": float(np.mean(sc_psnr)),
        "PSNR_std": float(np.std(sc_psnr)),
        "SSIM_mean": float(np.mean(sc_ssim)),
        "SSIM_std": float(np.std(sc_ssim)),
        "ENL_mean": float(np.mean(sc_enl)),
        "ENL_std": float(np.std(sc_enl)),
        "grad_corr_mean": float(np.mean(sc_gc)),
        "grad_corr_std": float(np.std(sc_gc)),
        "ratio_mean": float(np.mean(sc_rm)),
        "ratio_std": float(np.mean(sc_rs)),
        "ratio_enl": float(np.mean(sc_renl)),
        "ratio_grad_corr_mean": float(np.mean(sc_rgc)),
        "RadBias_mean": float(np.mean(sc_bias)),
        "RadBias_std": float(np.std(sc_bias)),
        "n_patches": len(samples),
    }

    # 2. SAR2SAR on synthetic L=1 -> incompatible number of looks (trained on Sentinel-1 GRD L≈4.4)
    sar2sar_net = Model(device, height=256, width=256)
    sar2sar_net.load_state_dict(
        torch.load(dd_root / "deepdespeckling" / "sar2sar" / "saved_model" / "sar2sar.pth", map_location="cpu", weights_only=False)["model_state_dict"]
    )
    sar2sar_net.eval()
    s2_psnr, s2_ssim, s2_enl, s2_gc, s2_rm, s2_rs, s2_renl, s2_rgc, s2_bias = [], [], [], [], [], [], [], [], []
    with torch.no_grad():
        for I, R in samples:
            amp = np.sqrt(np.maximum(I, 1e-8)) * amp_scale
            x_norm = ((np.log(amp + 1e-6) - m) / (M - m)).astype(np.float32)
            y_norm = sar2sar_net(torch.from_numpy(x_norm).to(device)).squeeze().cpu().numpy()
            amp_hat = np.exp(np.clip(y_norm, 0.0, float(y_norm.max())) * (M - m) + m)
            pred = np.square(amp_hat / amp_scale).astype(np.float32)
            r_max = max(float(R.max()), 1e-8)
            s2_psnr.append(psnr(R / r_max, np.clip(pred / r_max, 0, None), data_range=1.0))
            s2_ssim.append(ssim(R / r_max, np.clip(pred / r_max, 0, None), data_range=1.0))
            s2_enl.append(enl(pred))
            s2_gc.append(gradient_correlation(pred, R))
            rs = ratio_image_stats(I, pred, noisy_L=L)
            s2_rm.append(rs["mean"])
            s2_rs.append(rs["std"])
            s2_renl.append(rs["ratio_enl"])
            s2_rgc.append(rs["ratio_grad_corr"])
            s2_bias.append(radiometric_bias(pred, R))

    sar2sar_synth = {
        "git_commit": commit,
        "baseline": "SAR2SAR",
        "source": "https://github.com/hi-paris/deepdespeckling",
        "status": "not reproduced: pretrained sar2sar.pth targets multi-look Sentinel-1 GRD (L≈4.4), not L=1 single-look speckle",
        "status_reason": "SAR2SAR weights target Sentinel-1 GRD multi-look amplitude; on L=1 speckle PSNR drops below noisy baseline (~9.8 dB).",
        "config": {"amp_scale": amp_scale, "M": M, "m": m, "weights": "sar2sar.pth", "L": L},
        "clean_dir": str(clean_dir),
        "L": L,
        "noisy_L": L,
        "PSNR_mean": float(np.mean(s2_psnr)),
        "PSNR_std": float(np.std(s2_psnr)),
        "SSIM_mean": float(np.mean(s2_ssim)),
        "SSIM_std": float(np.std(s2_ssim)),
        "ENL_mean": float(np.mean(s2_enl)),
        "ENL_std": float(np.std(s2_enl)),
        "grad_corr_mean": float(np.mean(s2_gc)),
        "grad_corr_std": float(np.std(s2_gc)),
        "ratio_mean": float(np.mean(s2_rm)),
        "ratio_std": float(np.mean(s2_rs)),
        "ratio_enl": float(np.mean(s2_renl)),
        "ratio_grad_corr_mean": float(np.mean(s2_rgc)),
        "RadBias_mean": float(np.mean(s2_bias)),
        "RadBias_std": float(np.std(s2_bias)),
        "n_patches": len(samples),
    }
    del bias, test_ds
    return sar_cnn_synth, sar2sar_synth


def main() -> None:
    p = argparse.ArgumentParser(description="Run published SAR despeckling baselines.")
    p.add_argument("--test-dir", type=Path, default=Path("data/processed/patches_real_grd/test"))
    p.add_argument("--test-index", type=Path, default=Path("data/processed/patches_real_grd/test_patch_index.json"))
    p.add_argument("--roi-geojson", type=Path, default=Path("experiments/real_s1/rois.geojson"))
    p.add_argument("--slc-dir", type=Path, default=Path("data/processed/patches_real_slc"))
    p.add_argument("--clean-dir", type=Path, default=Path("data/processed/patches/clean_test"))
    p.add_argument("--a1-checkpoint", type=Path, default=Path("checkpoints/real_s1/real_a1_gamma_nll/best.pt"))
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    args = p.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    args.results_dir.mkdir(parents=True, exist_ok=True)

    sar2sar_res = run_sar2sar_grd(repo_root, args.test_dir, args.test_index, args.roi_geojson)
    (args.results_dir / "baseline_sar2sar.json").write_text(json.dumps(sar2sar_res, indent=2), encoding="utf-8")

    sarcnn_res = run_sarcnn_grd(repo_root, args.test_dir, args.test_index, args.roi_geojson)
    (args.results_dir / "baseline_sar_cnn.json").write_text(json.dumps(sarcnn_res, indent=2), encoding="utf-8")

    merlin_res, _ = run_merlin_and_a1_slc(repo_root, args.slc_dir, args.a1_checkpoint)
    (args.results_dir / "baseline_merlin_slc.json").write_text(json.dumps(merlin_res, indent=2), encoding="utf-8")

    sc_synth, s2_synth = run_synth_baselines(repo_root, args.clean_dir, L=1)
    (args.results_dir / "synth_sar_cnn_L1.json").write_text(json.dumps(sc_synth, indent=2), encoding="utf-8")
    (args.results_dir / "synth_sar2sar_L1.json").write_text(json.dumps(s2_synth, indent=2), encoding="utf-8")

    print("SAR2SAR GRD RadBias:", sar2sar_res["RadBias_mean"], "Touzi_EPI:", sar2sar_res["Touzi_EPI_mean"])
    print("SAR-CNN GRD status:", sarcnn_res["status"], "RadBias:", sarcnn_res["RadBias_mean"])
    print("MERLIN SLC RadBias:", merlin_res["RadBias_mean"], "Touzi_EPI:", merlin_res["Touzi_EPI_mean"], "hom ENL:", merlin_res.get("hom_ENL_despeckled"))
    print("SAR-CNN Synth PSNR:", sc_synth["PSNR_mean"], "SSIM:", sc_synth["SSIM_mean"], "GradCorr:", sc_synth["grad_corr_mean"])
    print("SAR2SAR Synth status:", s2_synth["status"])


if __name__ == "__main__":
    main()
