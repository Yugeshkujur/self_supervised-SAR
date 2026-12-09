"""Tests for CDSE OData search, safety limits, and scene ID logging."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from scripts.download_s1_cdse import (
    CDSEAuth,
    bbox_to_wkt,
    build_odata_filter,
    check_download_limits,
    load_dotenv,
    record_scene_id,
    search_cdse_products,
    total_size_gb,
)


def test_bbox_to_wkt_valid_and_invalid() -> None:
    wkt = bbox_to_wkt(11.5, 44.8, 12.0, 45.2)
    assert wkt.startswith("POLYGON((")
    assert wkt.endswith("11.5 44.8))")
    with pytest.raises(ValueError):
        bbox_to_wkt(12.0, 44.8, 11.5, 45.2)


def test_build_odata_filter_includes_type_orbit_and_aoi() -> None:
    flt = build_odata_filter(
        product_type="GRD",
        wkt="POLYGON((11.5 44.8, 12.0 44.8, 12.0 45.2, 11.5 45.2, 11.5 44.8))",
        start_date="2024-06-01",
        end_date="2024-09-01",
        relative_orbit=168,
    )
    assert "att/Value eq 'GRD'" in flt
    assert "relativeOrbitNumber" in flt
    assert "att/Value eq 168" in flt
    assert "not contains(Name,'_COG')" in flt
    assert "OData.CSC.Intersects" in flt

    with pytest.raises(ValueError):
        build_odata_filter(product_type="RAW")


def test_check_download_limits_enforces_cap(tmp_path: Path) -> None:
    products = [{"size_bytes": 30 * 1024 ** 3}, {"size_bytes": 25 * 1024 ** 3}]
    assert total_size_gb(products) == pytest.approx(55.0)
    with pytest.raises(RuntimeError, match="exceeds cap"):
        check_download_limits(products, tmp_path, max_gb=50.0)


def test_record_scene_id_deduplicates(tmp_path: Path) -> None:
    scene_file = tmp_path / "scene_ids.txt"
    prod = {
        "id": "uuid-1234",
        "name": "S1A_IW_GRDH_1SDV_TEST.SAFE",
        "product_type": "GRD",
        "relative_orbit": 168,
        "orbit_direction": "DESCENDING",
        "start": "2024-06-02T05:27:33Z",
        "size_gb": 1.65,
    }
    assert record_scene_id(prod, scene_file) is True
    assert record_scene_id(prod, scene_file) is False
    lines = scene_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "uuid-1234" in lines[1]


def test_search_cdse_products_parses_attributes() -> None:
    fake_resp = MagicMock()
    fake_resp.json.return_value = {
        "value": [
            {
                "Id": "abc-123",
                "Name": "S1A_IW_GRDH_TEST.SAFE",
                "ContentLength": 1024 ** 3,
                "ContentDate": {"Start": "2024-06-02T05:27:33Z"},
                "Attributes": [
                    {"Name": "relativeOrbitNumber", "Value": 168},
                    {"Name": "orbitDirection", "Value": "DESCENDING"},
                ],
            }
        ]
    }
    with patch("scripts.download_s1_cdse.requests.get", return_value=fake_resp):
        items = search_cdse_products(product_type="GRD", max_scenes=1)
    assert len(items) == 1
    assert items[0]["id"] == "abc-123"
    assert items[0]["relative_orbit"] == 168
    assert items[0]["size_gb"] == pytest.approx(1.0)


def test_cdse_auth_caches_token() -> None:
    fake_resp = MagicMock()
    fake_resp.json.return_value = {"access_token": "tok1", "refresh_token": "ref1", "expires_in": 600}
    with patch("scripts.download_s1_cdse.requests.post", return_value=fake_resp) as post_mock:
        auth = CDSEAuth("user@example.com", "secret")
        assert auth.get_token() == "tok1"
        assert auth.get_token() == "tok1"
        assert post_mock.call_count == 1


def test_load_dotenv_sets_missing_vars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nCDSE_USERNAME=user@example.com\nCDSE_PASSWORD='secret'\n", encoding="utf-8")
    monkeypatch.delenv("CDSE_USERNAME", raising=False)
    monkeypatch.delenv("CDSE_PASSWORD", raising=False)
    load_dotenv(env_file)
    assert "user@example.com" == __import__("os").environ["CDSE_USERNAME"]
    assert "secret" == __import__("os").environ["CDSE_PASSWORD"]
