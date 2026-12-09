"""Tests for FastAPI drag-and-drop inference server."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from scripts.serve_inference import create_app


def test_models_endpoint_discovers_checkpoints() -> None:
    client = TestClient(create_app())
    resp = client.get("/api/models")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["models"]) >= 1
    assert any("quickstart_test/best.pt" in m["id"] for m in data["models"])


def test_infer_upload_npy_and_sample_patch() -> None:
    client = TestClient(create_app())
    models = client.get("/api/models").json()["models"]
    ckpt_id = next(
        (m["id"] for m in models if m["id"] == "quickstart_test/best.pt"),
        models[0]["id"],
    )

    # 1. Multipart upload of a synthetic noisy .npy array
    rng = np.random.default_rng(0)
    arr = rng.gamma(shape=1.0, scale=0.25, size=(64, 64)).astype(np.float32)
    buf = io.BytesIO()
    np.save(buf, arr)
    buf.seek(0)

    resp = client.post(
        "/api/infer",
        files={"file": ("dropped_patch.npy", buf, "application/octet-stream")},
        data={"checkpoint": ckpt_id, "tile_size": "256", "overlap": "32"},
    )
    assert resp.status_code == 200, resp.text
    out = resp.json()
    assert out["input_name"] == "dropped_patch.npy"
    assert out["image_shape"] == [64, 64]
    assert out["is_radiometrically_valid"] is True
    assert out["noisy_preview_url"].startswith("data:image/png;base64,")
    assert out["despeckled_preview_url"].startswith("data:image/png;base64,")
    assert out["ratio_preview_url"].startswith("data:image/png;base64,")
    assert out["metrics"]["ENL_despeckled"] > out["metrics"]["ENL_noisy"]

    # 2. Path traversal must be rejected
    bad = client.post(
        "/api/infer",
        files={"file": ("bad.npy", io.BytesIO(buf.getvalue()), "application/octet-stream")},
        data={"checkpoint": "../../etc/passwd"},
    )
    assert bad.status_code == 404


def test_infer_rejects_unsupported_extension() -> None:
    client = TestClient(create_app())
    models = client.get("/api/models").json()["models"]
    resp = client.post(
        "/api/infer",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
        data={"checkpoint": models[0]["id"]},
    )
    assert resp.status_code == 400
