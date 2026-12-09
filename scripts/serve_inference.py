"""
FastAPI inference server for drag-and-drop SAR despeckling from the dashboard.

Usage:
    python scripts/serve_inference.py --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
import base64
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import infer as infer_mod  # noqa: E402
from sar_despeckling.data.synthetic import add_speckle  # noqa: E402
from sar_despeckling.metrics.metrics import enl  # noqa: E402

CHECKPOINTS_ROOT = REPO_ROOT / "checkpoints"
SAMPLES_ROOT = REPO_ROOT / "data" / "processed" / "patches" / "clean_test"
ALLOWED_EXTENSIONS = {".npy", ".tif", ".tiff", ".png", ".jpg", ".jpeg"}

_MODEL_CACHE: dict[str, tuple[torch.nn.Module, dict[str, Any], torch.device]] = {}


def _format_model_label(rel_path: str, cfg: dict[str, Any]) -> str:
    loss = str(cfg.get("loss", "unknown"))
    looks = cfg.get("L", "?")
    ws = cfg.get("whitening", False)
    residual = cfg.get("residual", False)
    if "refined_log_residual_L5" in rel_path:
        prefix = "Refined Log-Residual (Multi-Look L=5 / General & PNG) [Recommended]"
    elif "refined_log_residual_L1" in rel_path:
        prefix = "Refined Log-Residual (Single-Look L=1 / Sharp Edges)"
    elif "gamma_nll__L1" in rel_path:
        prefix = "Gamma NLL Blind-Spot (L=1, Seed 42)"
    elif "quickstart_test" in rel_path:
        prefix = "Quickstart Gamma NLL"
    elif "ablation_a2" in rel_path:
        prefix = "Ablation A2 (Bias-Corrected MSE)"
    elif "ablation_a3" in rel_path:
        prefix = "Ablation A3 (No Whitening)"
    elif "ablation_a4" in rel_path:
        prefix = "Ablation A4 (Standard MSE)"
    else:
        prefix = Path(rel_path).parent.name
    kind = "best" if rel_path.endswith("best.pt") else "final"
    arch = "Non-Blind Res." if residual else "Blind-Spot"
    return f"{prefix} [{kind}] — {arch}, loss={loss}, L={looks}, ws={ws}"


def list_trained_models() -> list[dict[str, Any]]:
    """Discover valid trained .pt checkpoints under checkpoints/."""
    if not CHECKPOINTS_ROOT.is_dir():
        return []
    items: list[dict[str, Any]] = []
    candidates = sorted(CHECKPOINTS_ROOT.rglob("*.pt"))

    def _rank(p: Path) -> tuple[int, int, str]:
        s = str(p)
        if "refined_log_residual_L5" in s:
            grp = 0
        elif "refined_log_residual_L1" in s:
            grp = 1
        elif "gamma_nll__L1" in s:
            grp = 2
        elif "quickstart_test" in s:
            grp = 3
        else:
            grp = 4
        return (grp, 0 if p.name == "best.pt" else 1, s)

    candidates.sort(key=_rank)
    for pt in candidates:
        rel = pt.relative_to(CHECKPOINTS_ROOT).as_posix()
        try:
            ckpt = torch.load(pt, map_location="cpu", weights_only=False)
            cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
            if not isinstance(cfg, dict) or "input_domain" not in cfg:
                continue
            items.append(
                {
                    "id": rel,
                    "label": _format_model_label(rel, cfg),
                    "loss": str(cfg.get("loss", "unknown")),
                    "L": int(cfg.get("L", 1)),
                    "whitening": bool(cfg.get("whitening", False)),
                    "base_channels": int(cfg.get("base_channels", 64)),
                    "depth": int(cfg.get("depth", 4)),
                    "input_domain": str(cfg.get("input_domain", "log")),
                    "size_mb": round(pt.stat().st_size / (1024 * 1024), 2),
                }
            )
        except Exception:
            continue
    return items


def list_sample_patches() -> list[dict[str, str]]:
    """List clean SEN12MS sample patches available for one-click synthetic speckle demo."""
    if not SAMPLES_ROOT.is_dir():
        return []
    files = sorted(SAMPLES_ROOT.glob("*.npy"))[:8]
    return [
        {"name": f.name, "label": f"SEN12MS Test Patch ({f.stem})"}
        for f in files
    ]


def _resolve_checkpoint(checkpoint_id: str) -> Path:
    candidate = (CHECKPOINTS_ROOT / checkpoint_id).resolve()
    root_resolved = CHECKPOINTS_ROOT.resolve()
    if root_resolved not in candidate.parents or not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Unknown checkpoint: {checkpoint_id}")
    return candidate


def _resolve_sample(sample_name: str) -> Path:
    candidate = (SAMPLES_ROOT / sample_name).resolve()
    root_resolved = SAMPLES_ROOT.resolve()
    if root_resolved not in candidate.parents or not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Unknown sample patch: {sample_name}")
    return candidate


def _get_cached_model(
    checkpoint_path: Path,
) -> tuple[torch.nn.Module, dict[str, Any], torch.device]:
    key = str(checkpoint_path)
    if key not in _MODEL_CACHE:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, cfg = infer_mod.load_checkpoint_and_model(checkpoint_path, device)
        _MODEL_CACHE[key] = (model, cfg, device)
    return _MODEL_CACHE[key]


def _to_data_url(path: Path, mime: str = "image/png") -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _save_linear_preview_pair(
    noisy: np.ndarray,
    despeckled: np.ndarray,
    noisy_out: Path,
    desp_out: Path,
) -> tuple[float, float]:
    """Save 8-bit grayscale previews using shared 1st-99th linear percentile stretch (for PNG/JPG inputs)."""
    from PIL import Image

    lo = float(np.percentile(noisy, 1))
    hi = float(np.percentile(noisy, 99))
    span = max(hi - lo, 1e-6)
    for arr, out_path in ((noisy, noisy_out), (despeckled, desp_out)):
        norm = np.clip((arr - lo) / span, 0.0, 1.0)
        Image.fromarray((norm * 255.0).astype(np.uint8), mode="L").save(out_path)
    return lo, hi


def _synthesize_speckle_seeded(clean_arr: np.ndarray, L: int, seed: int) -> np.ndarray:
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        return add_speckle(np.maximum(clean_arr, 1e-6), L=L)
    finally:
        np.random.set_state(state)


def _run_model_on_path(
    checkpoint_path: Path,
    input_path: Path,
    tile_size: int = 256,
    overlap: int = 32,
    clean_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model, cfg, device = _get_cached_model(checkpoint_path)
    ckpt_L = int(cfg["L"])
    input_domain = str(cfg["input_domain"])
    whitening_cfg = bool(cfg["whitening"])

    noisy_raw, input_meta = infer_mod.load_sar_input(input_path, band=1)
    is_8bit_visual = not bool(input_meta["is_radiometrically_valid"])

    # Convert display-gamma 8-bit PNG/JPG gently to pseudo-linear space so dark/mid tones stay balanced
    if is_8bit_visual:
        noisy_work = np.power(np.clip(noisy_raw, 0.02, 1.0), 1.6).astype(np.float32)
    else:
        noisy_work = noisy_raw

    # Exact multiplicative scale normalization to keep any sensor/file range in trained [~0.35] median
    pos = noisy_work[noisy_work > 1e-6]
    med = float(np.median(pos)) if pos.size > 0 else 0.35
    scale = max(med / 0.35, 1e-6)
    noisy_norm = (noisy_work / scale).astype(np.float32)

    preproc = infer_mod.preprocess_input(noisy_norm, input_domain=input_domain, L=ckpt_L)
    despeckled_norm = infer_mod.tiled_infer(
        model, preproc, device=device, tile_size=tile_size, overlap=overlap
    )
    despeckled_work = (despeckled_norm * scale).astype(np.float32)

    if is_8bit_visual:
        despeckled = np.power(np.clip(despeckled_work, 1e-6, None), 1.0 / 1.6).astype(np.float32)
        noisy = noisy_raw
    else:
        despeckled = despeckled_work
        noisy = noisy_raw

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        noisy_png = out_dir / "noisy_preview.png"
        desp_png = out_dir / "despeckled_preview.png"
        ratio_png = out_dir / "ratio_preview.png"
        ratio_slider_png = out_dir / "ratio_slider_preview.png"
        desp_npy = out_dir / "despeckled.npy"

        np.save(desp_npy, despeckled.astype(np.float32))
        if is_8bit_visual:
            db_lo, db_hi = _save_linear_preview_pair(noisy, despeckled, noisy_png, desp_png)
        else:
            db_lo, db_hi = infer_mod._save_db_preview_pair(noisy, despeckled, noisy_png, desp_png)
        infer_mod._save_ratio_preview(noisy, despeckled, ratio_png)
        # Save exact-dimension ratio image (no legend bar) for 1:1 alignment in split slider
        import matplotlib
        from PIL import Image

        ratio_arr = noisy / np.maximum(despeckled, 1e-7)
        rgba_r = matplotlib.colormaps["RdBu_r"](np.clip(ratio_arr / 2.0, 0.0, 1.0))
        Image.fromarray((rgba_r[:, :, :3] * 255.0).astype(np.uint8), mode="RGB").save(ratio_slider_png)

        r_stats = infer_mod.ratio_image_stats(noisy, despeckled)
        metrics: dict[str, Any] = {
            "ratio_mean": float(r_stats["mean"]),
            "ratio_std": float(r_stats["std"]),
            "ratio_ENL": float(r_stats["ENL_ratio"]),
            "EPI": float(infer_mod.edge_preservation_index(despeckled, noisy)),
            "ENL_noisy": float(enl(noisy)),
            "ENL_despeckled": float(enl(despeckled)),
        }

        if clean_path is not None and clean_path.is_file():
            clean_arr, _ = infer_mod.load_sar_input(clean_path, band=1)
            if clean_arr.shape == despeckled.shape:
                c_max = max(float(clean_arr.max()), 1e-8)
                metrics["PSNR"] = float(
                    infer_mod.psnr(
                        clean_arr / c_max,
                        np.clip(despeckled / c_max, 0.0, None),
                        data_range=1.0,
                    )
                )
                metrics["SSIM"] = float(
                    infer_mod.ssim(
                        clean_arr / c_max,
                        np.clip(despeckled / c_max, 0.0, None),
                        data_range=1.0,
                    )
                )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "checkpoint": checkpoint_path.relative_to(CHECKPOINTS_ROOT).as_posix(),
            "input_name": input_path.name,
            "input_format": input_meta["input_format"],
            "input_dtype": input_meta["input_dtype"],
            "image_shape": input_meta["image_shape"],
            "is_radiometrically_valid": bool(input_meta["is_radiometrically_valid"]),
            "L": ckpt_L,
            "input_domain": input_domain,
            "whitening_note": (
                "Checkpoint uses whitening=True (complex SLC only); skipped for intensity input."
                if whitening_cfg
                else "Checkpoint uses whitening=False."
            ),
            "device": str(device),
            "elapsed_ms": elapsed_ms,
            "preview_db_range": [db_lo, db_hi],
            "metrics": metrics,
            "noisy_preview_url": _to_data_url(noisy_png),
            "despeckled_preview_url": _to_data_url(desp_png),
            "ratio_preview_url": _to_data_url(ratio_png),
            "ratio_slider_url": _to_data_url(ratio_slider_png),
            "despeckled_npy_b64": base64.b64encode(desp_npy.read_bytes()).decode("ascii"),
        }


class SampleInferRequest(BaseModel):
    sample_name: str
    checkpoint: str
    tile_size: int = 256
    overlap: int = 32
    seed: int = 42


def create_app() -> FastAPI:
    app = FastAPI(title="SAR Despeckling Live Inference API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/models")
    def models() -> dict[str, Any]:
        return {
            "models": list_trained_models(),
            "samples": list_sample_patches(),
        }

    @app.post("/api/infer")
    async def infer_upload(
        file: UploadFile = File(...),
        checkpoint: str = Form(...),
        tile_size: int = Form(256),
        overlap: int = Form(32),
        add_synthetic_speckle: bool = Form(False),
    ) -> dict[str, Any]:
        filename = Path(file.filename or "upload.npy").name
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{suffix}'. Allowed: .npy, .tif, .tiff, .png, .jpg.",
            )

        ckpt_path = _resolve_checkpoint(checkpoint)
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / filename
            in_path.write_bytes(raw_bytes)
            clean_ref: Path | None = None

            if add_synthetic_speckle and suffix == ".npy":
                _, cfg, _ = _get_cached_model(ckpt_path)
                clean_arr = np.load(in_path).astype(np.float32)
                if clean_arr.ndim == 3 and clean_arr.shape[0] == 1:
                    clean_arr = clean_arr[0]
                clean_ref = tmp / "clean_ref.npy"
                np.save(clean_ref, clean_arr)
                noisy_arr = _synthesize_speckle_seeded(clean_arr, L=int(cfg["L"]), seed=42)
                np.save(in_path, noisy_arr)

            try:
                return _run_model_on_path(
                    ckpt_path,
                    in_path,
                    tile_size=tile_size,
                    overlap=overlap,
                    clean_path=clean_ref,
                )
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/infer-sample")
    def infer_sample(req: SampleInferRequest) -> dict[str, Any]:
        ckpt_path = _resolve_checkpoint(req.checkpoint)
        sample_path = _resolve_sample(req.sample_name)
        _, cfg, _ = _get_cached_model(ckpt_path)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            clean_arr = np.load(sample_path).astype(np.float32)
            noisy_arr = _synthesize_speckle_seeded(clean_arr, L=int(cfg["L"]), seed=req.seed)
            noisy_path = tmp / f"noisy_L{cfg['L']}_{sample_path.name}"
            np.save(noisy_path, noisy_arr)
            return _run_model_on_path(
                ckpt_path,
                noisy_path,
                tile_size=req.tile_size,
                overlap=req.overlap,
                clean_path=sample_path,
            )

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SAR Despeckling Live Inference API server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
