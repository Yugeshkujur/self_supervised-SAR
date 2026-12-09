"""Export shared-dB, independent-stretch, and ratio PNG previews for the dashboard viewer."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image
import torch

from evaluate import _load_model, _predict_reflect_padded
from sar_despeckling.data.synthetic import log_speckle_bias

SCENES = [
    ("shoreline_garda", "Lake Garda East (Shoreline Edge)", "test_000314.npy"),
    ("field_boundary_po", "Po Valley (Field Boundary Edge)", "test_001207.npy"),
    ("urban_verona", "Verona City & Adige River (Urban Edges)", "test_000673.npy"),
    ("agri_po", "Po Valley Fields (Agriculture)", "test_001272.npy"),
    ("river_adige", "Adige River & Orchards", "test_001017.npy"),
    ("suburban_villa", "Villafranca Airfield & Town", "test_000855.npy"),
    ("hills_north", "Valpolicella Foothills (Terrain)", "test_000208.npy"),
    ("mixed_east", "Soave & Highway Corridor", "test_000640.npy"),
    ("shore_sirmione", "Sirmione Water Patch (Lake Garda)", "test_000384.npy"),
    ("water_garda", "Lake Garda (Homogeneous Water)", "test_000120.npy"),
]


def _to_u8_db(arr: np.ndarray, v_lo: float, v_hi: float) -> np.ndarray:
    db = 10.0 * np.log10(np.maximum(arr, 1e-7))
    scaled = (np.clip(db, v_lo, v_hi) - v_lo) / max(v_hi - v_lo, 1e-6)
    return np.clip(np.round(scaled * 255.0), 0, 255).astype(np.uint8)


def _ratio_to_rgb(noisy: np.ndarray, desp: np.ndarray) -> np.ndarray:
    ratio = np.clip(noisy / np.maximum(desp, 1e-7), 0.25, 2.5)
    # Diverging cream/burgundy-gold-teal centred at 1.0 (0.5 -> blue-teal, 1.0 -> cream, 2.0 -> burgundy)
    t = np.clip((ratio - 0.5) / 1.0, 0.0, 1.0)
    rgb = np.zeros((*ratio.shape, 3), dtype=np.uint8)
    lo = t < 0.5
    w_lo = (t[lo] * 2.0)
    rgb[lo, 0] = np.round(35 + w_lo * (248 - 35)).astype(np.uint8)
    rgb[lo, 1] = np.round(115 + w_lo * (244 - 115)).astype(np.uint8)
    rgb[lo, 2] = np.round(145 + w_lo * (235 - 145)).astype(np.uint8)
    w_hi = ((t[~lo] - 0.5) * 2.0)
    rgb[~lo, 0] = np.round(248 - w_hi * (248 - 140)).astype(np.uint8)
    rgb[~lo, 1] = np.round(244 - w_hi * (244 - 36)).astype(np.uint8)
    rgb[~lo, 2] = np.round(235 - w_hi * (235 - 52)).astype(np.uint8)
    return rgb


def main() -> None:
    test_dir = Path("data/processed/patches_real_grd/test")
    idx_data = json.loads(Path("data/processed/patches_real_grd/test_patch_index.json").read_text())
    scene_tif = str(idx_data.get("test_geotiff", "S1A_IW_GRDH_20240825T052731"))
    scene_id = "_".join(Path(scene_tif).stem.split("_")[:5])
    out_dir = Path("dashboard/public/data/previews")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bias = log_speckle_bias(5)

    models_ours = {
        "real_a1_gamma_nll": (
            "Ours A1 (Gamma NLL)",
            _load_model("checkpoints/real_s1/real_a1_gamma_nll/best.pt", device)[0],
        ),
        "real_a2_bias_mse": (
            "Ablation A2 (Bias-MSE)",
            _load_model("checkpoints/real_s1/real_a2_bias_mse/best.pt", device)[0],
        ),
        "real_a4_standard_mse": (
            "Ablation A4 (Std MSE)",
            _load_model("checkpoints/real_s1/real_a4_standard_mse/best.pt", device)[0],
        ),
    }
    refined_ckpt = Path("checkpoints/real_s1/real_a1_refined/best.pt")
    if refined_ckpt.exists():
        models_ours = {
            "real_a1_refined": (
                "Ours A1 Refined (Non-blind Residual)",
                _load_model(refined_ckpt, device)[0],
            ),
            **models_ours,
        }

    sys.path.insert(0, "baselines/deepdespeckling-main")
    from deepdespeckling.model import Model as DDModel
    from deepdespeckling.utils.constants import M, m

    sar2sar = DDModel(device, 256, 256)
    sar2sar.load_state_dict(
        torch.load(
            "baselines/deepdespeckling-main/deepdespeckling/sar2sar/saved_model/sar2sar.pth",
            map_location="cpu",
            weights_only=False,
        )["model_state_dict"]
    )
    sar2sar.eval()

    sys.path.insert(0, "baselines/SAR-CNN-main")
    import models.DnCNN as DnCNN

    with open("baselines/SAR-CNN-main/weights/sar_sync/SAR_CNN_e50.pkl", "rb") as fid:
        dncnn_opt = dict(**pickle.load(fid).dncnn)
    dncnn_opt["residual"] = True
    sarcnn = DnCNN.DnCNN(1, 1, **dncnn_opt).to(device)
    sarcnn.load_state_dict(
        torch.load(
            "baselines/SAR-CNN-main/weights/sar_sync/SAR_CNN_e50.t7",
            map_location="cpu",
            weights_only=False,
        )["net"]
    )
    sarcnn.eval()

    manifest_scenes = []
    with torch.no_grad():
        for sid, label, fname in SCENES:
            noisy = np.load(test_dir / fname).astype(np.float32)
            db_n = 10.0 * np.log10(np.maximum(noisy, 1e-7))
            n_lo, n_hi = [float(x) for x in np.percentile(db_n, [2.0, 98.0])]

            noisy_path = out_dir / f"{sid}_noisy.png"
            if not noisy_path.exists():
                Image.fromarray(_to_u8_db(noisy, n_lo, n_hi)).save(noisy_path)

            preds: dict[str, tuple[str, np.ndarray]] = {}
            y_in = torch.from_numpy((np.log(np.maximum(noisy, 1e-7)) - bias).astype(np.float32))[None, None].to(device)
            for mid, (mlabel, mod) in models_ours.items():
                preds[mid] = (mlabel, _predict_reflect_padded(mod, y_in, pad=32).squeeze().cpu().numpy().astype(np.float32))

            amp = np.sqrt(np.maximum(noisy, 1e-8)) * 250.0
            x_s2 = ((np.log(amp + 1e-6) - m) / (M - m)).astype(np.float32)
            y_s2 = sar2sar(torch.from_numpy(x_s2).to(device)).squeeze().cpu().numpy()
            amp_hat = np.exp(np.clip(y_s2, 0.0, float(y_s2.max())) * (M - m) + m)
            preds["baseline_sar2sar"] = ("Baseline — SAR2SAR", np.square(amp_hat / 250.0).astype(np.float32))

            x_sc = torch.from_numpy((np.log(np.maximum(noisy, 1e-7)) / 2.0).astype(np.float32))[None, None].to(device)
            y_sc = sarcnn(x_sc).squeeze().cpu().numpy()
            preds["baseline_sar_cnn"] = ("Baseline — SAR-CNN", np.exp(np.clip(2.0 * y_sc, -20.0, 20.0)).astype(np.float32))

            methods_meta = []
            for mid, (mlabel, pred) in preds.items():
                shared_path = out_dir / f"{sid}_{mid}.png"
                stretched_path = out_dir / f"{sid}_{mid}_stretched.png"
                ratio_path = out_dir / f"{sid}_{mid}_ratio.png"
                Image.fromarray(_to_u8_db(pred, n_lo, n_hi)).save(shared_path)
                db_p = 10.0 * np.log10(np.maximum(pred, 1e-7))
                p_lo, p_hi = [float(x) for x in np.percentile(db_p, [2.0, 98.0])]
                Image.fromarray(_to_u8_db(pred, p_lo, p_hi)).save(stretched_path)
                Image.fromarray(_ratio_to_rgb(noisy, pred)).save(ratio_path)
                methods_meta.append(
                    {
                        "id": mid,
                        "label": mlabel,
                        "despeckledUrl": f"/data/previews/{sid}_{mid}.png",
                        "despeckledStretchedUrl": f"/data/previews/{sid}_{mid}_stretched.png",
                        "ratioUrl": f"/data/previews/{sid}_{mid}_ratio.png",
                    }
                )

            manifest_scenes.append(
                {
                    "id": sid,
                    "label": label,
                    "sourcePatch": fname,
                    "sceneId": scene_id,
                    "split": "test",
                    "noisyUrl": f"/data/previews/{sid}_noisy.png",
                    "methods": methods_meta,
                }
            )

    (out_dir / "manifest.json").write_text(json.dumps({"scenes": manifest_scenes}, indent=2), encoding="utf-8")
    print(f"Exported previews and manifest for {len(manifest_scenes)} scenes (sceneId={scene_id}).")


if __name__ == "__main__":
    main()
