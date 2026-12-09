"""
Download Sentinel-1 GRD / SLC scenes from Copernicus Data Space Ecosystem (CDSE).

Uses the current CDSE OData v1 catalogue API and Keycloak token authentication
(replacing the retired sentinelsat/apihub endpoint).

Usage examples:
    # Dry run (no credentials needed): list GRD stack and total size
    python scripts/download_s1_cdse.py --product-type GRD --bbox 11.5 44.8 12.0 45.2 \
        --start 2024-06-01 --end 2024-09-01 --relative-orbit 168 --max-scenes 10 --dry-run

    # Download (reads CDSE_USERNAME and CDSE_PASSWORD from environment)
    python scripts/download_s1_cdse.py --product-type GRD --bbox 11.5 44.8 12.0 45.2 \
        --start 2024-06-01 --end 2024-09-01 --relative-orbit 168 --max-scenes 10
"""

from __future__ import annotations

import argparse
import getpass
import os
import shutil
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

CATALOGUE_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD_URL_TEMPLATE = "https://zipper.dataspace.copernicus.eu/odata/v1/Products({product_id})/$value"
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"

DEFAULT_SCENE_IDS_PATH = Path("experiments/real_s1/scene_ids.txt")
DEFAULT_OUT_DIR = Path("data/raw/sentinel1")
DEFAULT_MAX_GB = 50.0
DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_dotenv(env_path: Path = DEFAULT_ENV_PATH) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ without overwriting existing vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def bbox_to_wkt(min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> str:
    """Convert (min_lon, min_lat, max_lon, max_lat) to a closed WKT POLYGON."""
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError(f"Invalid bbox: ({min_lon}, {min_lat}, {max_lon}, {max_lat})")
    return (
        f"POLYGON(({min_lon} {min_lat}, {max_lon} {min_lat}, "
        f"{max_lon} {max_lat}, {min_lon} {max_lat}, {min_lon} {min_lat}))"
    )


def build_odata_filter(
    product_type: str = "GRD",
    wkt: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    relative_orbit: int | None = None,
    operational_mode: str = "IW",
    exclude_cog: bool = True,
) -> str:
    """Build an OData v1 $filter query string for CDSE Sentinel-1 products."""
    pt = product_type.upper()
    if pt not in {"GRD", "SLC"}:
        raise ValueError(f"product_type must be 'GRD' or 'SLC', got {product_type!r}")

    clauses = [
        "Collection/Name eq 'SENTINEL-1'",
        f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and att/Value eq '{pt}')",
        f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'operationalMode' and att/Value eq '{operational_mode}')",
    ]
    if exclude_cog:
        clauses.append("not contains(Name,'_COG')")
    if wkt:
        clauses.append(f"OData.CSC.Intersects(area=geography'SRID=4326;{wkt}')")
    if start_date:
        s_iso = start_date if "T" in start_date else f"{start_date}T00:00:00.000Z"
        clauses.append(f"ContentDate/Start ge {s_iso}")
    if end_date:
        e_iso = end_date if "T" in end_date else f"{end_date}T23:59:59.999Z"
        clauses.append(f"ContentDate/Start le {e_iso}")
    if relative_orbit is not None:
        clauses.append(
            "Attributes/OData.CSC.IntegerAttribute/any("
            f"att:att/Name eq 'relativeOrbitNumber' and att/Value eq {int(relative_orbit)})"
        )
    return " and ".join(clauses)


def _extract_attr(product: dict[str, Any], attr_name: str, default: Any = None) -> Any:
    for att in product.get("Attributes", []):
        if att.get("Name") == attr_name:
            return att.get("Value", default)
    return default


def search_cdse_products(
    product_type: str = "GRD",
    wkt: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    relative_orbit: int | None = None,
    max_scenes: int = 12,
    exclude_cog: bool = True,
    timeout: int = 30,
) -> list[dict[str, Any]]:
    """Query CDSE OData v1 catalogue for matching Sentinel-1 scenes."""
    odata_filter = build_odata_filter(
        product_type=product_type,
        wkt=wkt,
        start_date=start_date,
        end_date=end_date,
        relative_orbit=relative_orbit,
        exclude_cog=exclude_cog,
    )
    params = {
        "$filter": odata_filter,
        "$expand": "Attributes",
        "$top": str(max_scenes),
        "$orderby": "ContentDate/Start asc",
    }
    resp = requests.get(CATALOGUE_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    items = resp.json().get("value", [])
    results: list[dict[str, Any]] = []
    for item in items:
        size_bytes = int(item.get("ContentLength", 0))
        results.append(
            {
                "id": item["Id"],
                "name": item["Name"],
                "product_type": product_type.upper(),
                "start": item.get("ContentDate", {}).get("Start", ""),
                "size_bytes": size_bytes,
                "size_gb": size_bytes / (1024 ** 3),
                "relative_orbit": _extract_attr(item, "relativeOrbitNumber"),
                "orbit_direction": _extract_attr(item, "orbitDirection", ""),
            }
        )
    return results


def total_size_gb(products: list[dict[str, Any]]) -> float:
    """Return total download size in GiB."""
    return sum(p.get("size_bytes", 0) for p in products) / (1024 ** 3)


def check_download_limits(
    products: list[dict[str, Any]],
    out_dir: Path,
    max_gb: float = DEFAULT_MAX_GB,
    min_free_buffer_gb: float = 20.0,
) -> float:
    """Validate total size against max_gb cap and available disk space."""
    total_gb = total_size_gb(products)
    if total_gb > max_gb:
        raise RuntimeError(
            f"Requested download ({total_gb:.2f} GB) exceeds cap ({max_gb:.2f} GB). "
            "Reduce --max-scenes or ask for approval before raising --max-gb."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out_dir).free / (1024 ** 3)
    if free_gb < total_gb + min_free_buffer_gb:
        raise RuntimeError(
            f"Insufficient free disk space in {out_dir}: {free_gb:.2f} GB free, "
            f"need {total_gb + min_free_buffer_gb:.2f} GB (including buffer)."
        )
    return total_gb


class CDSEAuth:
    """Manage CDSE Keycloak access tokens with automatic refresh."""

    def __init__(self, username: str, password: str, timeout: int = 30) -> None:
        self.username = username
        self.password = password
        self.timeout = timeout
        self._access_token: str | None = None
        self._refresh_token: str | None = None
        self._expires_at: float = 0.0

    def get_token(self) -> str:
        now = time.monotonic()
        if self._access_token and now < self._expires_at - 60:
            return self._access_token
        if self._refresh_token:
            data = {
                "client_id": "cdse-public",
                "grant_type": "refresh_token",
                "refresh_token": self._refresh_token,
            }
            resp = requests.post(TOKEN_URL, data=data, timeout=self.timeout)
            if resp.ok:
                return self._update(resp.json(), now)
        data = {
            "client_id": "cdse-public",
            "username": self.username,
            "password": self.password,
            "grant_type": "password",
        }
        resp = requests.post(TOKEN_URL, data=data, timeout=self.timeout)
        resp.raise_for_status()
        return self._update(resp.json(), now)

    def _update(self, payload: dict[str, Any], now: float) -> str:
        self._access_token = payload["access_token"]
        self._refresh_token = payload.get("refresh_token")
        expires_in = float(payload.get("expires_in", 600))
        self._expires_at = now + expires_in
        return self._access_token


def download_product(
    product: dict[str, Any],
    out_dir: Path,
    auth: CDSEAuth,
    chunk_size: int = 1024 * 1024,
    timeout: int = 120,
) -> Path:
    """Download a single Sentinel-1 product zip via CDSE zipper endpoint."""
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = product["name"]
    stem = safe_name[:-5] if safe_name.endswith(".SAFE") else safe_name
    dest = out_dir / f"{stem}.zip"
    if dest.exists() and dest.stat().st_size == product.get("size_bytes"):
        return dest

    tmp_dest = out_dir / f"{stem}.zip.part"
    url = DOWNLOAD_URL_TEMPLATE.format(product_id=product["id"])
    headers = {"Authorization": f"Bearer {auth.get_token()}"}

    session = requests.Session()
    resp = session.get(url, headers=headers, stream=True, allow_redirects=False, timeout=timeout)
    while resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
        next_url = resp.headers["Location"]
        resp.close()
        host = urlparse(next_url).hostname or ""
        redir_headers = headers if host.endswith("dataspace.copernicus.eu") else {}
        resp = session.get(next_url, headers=redir_headers, stream=True, allow_redirects=False, timeout=timeout)

    resp.raise_for_status()
    with resp, open(tmp_dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
    tmp_dest.replace(dest)
    return dest


def record_scene_id(product: dict[str, Any], scene_ids_path: Path = DEFAULT_SCENE_IDS_PATH) -> bool:
    """Append a downloaded scene entry to scene_ids.txt if not already present."""
    scene_ids_path.parent.mkdir(parents=True, exist_ok=True)
    existing = scene_ids_path.read_text(encoding="utf-8") if scene_ids_path.exists() else ""
    if product["id"] in existing or product["name"] in existing:
        return False

    line = (
        f"{product['name']} | id={product['id']} | type={product['product_type']} "
        f"| orbit={product.get('relative_orbit')} | dir={product.get('orbit_direction')} "
        f"| start={product.get('start')} | size_gb={product['size_gb']:.3f}\n"
    )
    with open(scene_ids_path, "a", encoding="utf-8") as f:
        if not existing:
            f.write("# Sentinel-1 scene IDs downloaded from CDSE (experiments/real_s1)\n")
        f.write(line)
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Search & download Sentinel-1 scenes from CDSE OData v1")
    p.add_argument("--product-type", choices=["GRD", "SLC"], default="GRD")
    p.add_argument("--bbox", type=float, nargs=4, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    p.add_argument("--wkt", type=str, default=None, help="AOI as WKT POLYGON string")
    p.add_argument("--start", type=str, default=None, help="Start date YYYY-MM-DD")
    p.add_argument("--end", type=str, default=None, help="End date YYYY-MM-DD")
    p.add_argument("--relative-orbit", type=int, default=None, help="Relative orbit number for stack alignment")
    p.add_argument("--max-scenes", type=int, default=10)
    p.add_argument("--max-gb", type=float, default=DEFAULT_MAX_GB)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--scene-ids", type=Path, default=DEFAULT_SCENE_IDS_PATH)
    p.add_argument("--username", type=str, default=None, help="CDSE email (or set CDSE_USERNAME)")
    p.add_argument("--dry-run", action="store_true", help="List matching scenes and size without downloading")
    return p.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    wkt = args.wkt
    if args.bbox is not None:
        wkt = bbox_to_wkt(*args.bbox)

    products = search_cdse_products(
        product_type=args.product_type,
        wkt=wkt,
        start_date=args.start,
        end_date=args.end,
        relative_orbit=args.relative_orbit,
        max_scenes=args.max_scenes,
    )
    if not products:
        print("No matching Sentinel-1 scenes found.")
        return

    total_gb = total_size_gb(products)
    print(f"Found {len(products)} {args.product_type} scenes (total {total_gb:.2f} GB):")
    for idx, p in enumerate(products, 1):
        print(
            f"  [{idx:02d}] {p['name']} | orbit={p['relative_orbit']} {p['orbit_direction']} "
            f"| {p['size_gb']:.2f} GB | id={p['id']}"
        )

    if args.dry_run:
        return

    check_download_limits(products, args.out_dir, max_gb=args.max_gb)

    username = args.username or os.environ.get("CDSE_USERNAME")
    password = os.environ.get("CDSE_PASSWORD")
    if not username:
        raise RuntimeError("Missing CDSE_USERNAME environment variable (or --username).")
    if not password:
        password = getpass.getpass("CDSE password: ")

    auth = CDSEAuth(username=username, password=password)
    for idx, p in enumerate(products, 1):
        print(f"Downloading [{idx}/{len(products)}] {p['name']} ({p['size_gb']:.2f} GB)...")
        dest = download_product(p, args.out_dir, auth=auth)
        record_scene_id(p, args.scene_ids)
        print(f"  Saved: {dest}")


if __name__ == "__main__":
    main()
