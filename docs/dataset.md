# Dataset Guide
## Project 06 — Self-Supervised SAR Despeckling

---

## 1. Dataset Overview

| Dataset | Type | Role | Access |
|---|---|---|---|
| Sentinel-1 SLC | Real SAR (complex) | Primary training + evaluation | Free, Copernicus |
| Sentinel-1 GRD | Real SAR (detected) | Secondary evaluation | Free, Copernicus |
| SEN12MS | SAR + optical pairs | Supplementary evaluation | Free, TUM mediaTUM |
| TerraSAR-X / MERLIN stacks | Real SAR (high-res) | Test-only evaluation | Search: MERLIN dataset |
| Synthetic speckle on optical | Synthetic | Controlled PSNR/SSIM benchmark | Generated locally |

---

## 2. Sentinel-1 (Primary)

### 2.1 Access
```
Portal:   https://dataspace.copernicus.eu
API:      pip install sentinelsat
```

```python
from sentinelsat import SentinelAPI

api = SentinelAPI('username', 'password', 'https://apihub.copernicus.eu/apihub')

products = api.query(
    area='POLYGON((...))',           # WKT footprint
    date=('20230101', '20231231'),
    platformname='Sentinel-1',
    producttype='SLC',               # or 'GRD'
    sensoroperationalmode='IW'       # Interferometric Wide Swath
)
api.download_all(products)
```

### 2.2 File Format
- **Container:** `.SAFE` directory
- **SLC data:** complex float32, stored as `measurement/*.tiff` (IW mode: 3 sub-swaths × 2 polarisations)
- **GRD data:** uint16 detected amplitude, `measurement/*.tiff`
- **Metadata:** `annotation/*.xml` (azimuth/range spacing, looks, Doppler)

### 2.3 Key Parameters to Extract from Metadata
```python
import xml.etree.ElementTree as ET

tree = ET.parse('annotation/s1a-iw1-slc-vv-*.xml')
root = tree.getroot()

az_pixel_spacing = float(root.find('.//azimuthPixelSpacing').text)   # metres
rg_pixel_spacing = float(root.find('.//rangePixelSpacing').text)     # metres
n_looks_az       = int(root.find('.//azimuthNumberOfLooks').text)
n_looks_rg       = int(root.find('.//rangeNumberOfLooks').text)
L                = n_looks_az * n_looks_rg                           # effective looks
```

### 2.4 Recommended Scenes for Training
| Region | Rationale |
|---|---|
| Agricultural flatlands (Po Valley, Punjab) | Homogeneous → ENL evaluation |
| Calm water (lakes, reservoirs) | Theoretically Rayleigh distributed; ENL ground truth |
| Urban (Frankfurt, Singapore) | Edge preservation test; high-contrast targets |
| Forest (Amazon, Borneo) | Texture preservation; heterogeneous |

**Recommended stack size:** ≥ 10 temporal acquisitions per scene for multi-temporal training.

### 2.5 Preprocessing Pipeline

```bash
# Step 1: Apply orbit file + calibrate to sigma0
# Step 2: Terrain correction (Range-Doppler)
# Step 3: Subset to region of interest
# Step 4: Export as GeoTIFF float32

# Using pyroSAR (wraps SNAP/ESA toolbox):
pip install pyroSAR
```

```python
from pyroSAR import snap

snap.geocode(
    infile='S1A_IW_SLC__1SDV_*.SAFE',
    outdir='./processed/',
    t_srs=32632,              # UTM zone
    tr=10,                    # 10 m output spacing
    polarizations=['VV'],
    cleanup=True
)
```

---

## 3. SEN12MS

### 3.1 Access
```
URL:     https://mediatum.ub.tum.de/1474000
Size:    ~421 GB (full dataset)
Format:  HDF5 / GeoTIFF patches, 256×256 pixels
```

### 3.2 Structure
```
SEN12MS/
├── ROIs1158_spring/
│   ├── s1_1/              # Sentinel-1 SAR patches
│   │   ├── s1_1_p0001_s1.tif   # VV, VH bands
│   │   └── ...
│   └── s2_1/              # Sentinel-2 optical patches (13 bands)
│       ├── s1_1_p0001_s2.tif
│       └── ...
├── ROIs1868_summer/
├── ROIs1970_fall/
└── ROIs2017_winter/
```

### 3.3 Loading Patches
```python
import rasterio
import numpy as np

def load_s1_patch(path):
    with rasterio.open(path) as src:
        vv = src.read(1).astype(np.float32)   # VV polarisation
        vh = src.read(2).astype(np.float32)   # VH polarisation
    # Convert from dB to linear intensity
    vv_linear = 10 ** (vv / 10)
    return vv_linear

# Use S2 as pseudo-ground-truth for synthetic experiments
def load_s2_rgb(path):
    with rasterio.open(path) as src:
        r, g, b = src.read(4), src.read(3), src.read(2)
    return np.stack([r, g, b], axis=0).astype(np.float32)
```

### 3.4 Usage in This Project
- Use Sentinel-2 optical bands as clean ground truth R.
- Add synthetic Gamma multiplicative noise: `I = R · S`, `S ~ Gamma(L, 1/L)`.
- Evaluate despeckled output against R using PSNR and SSIM.

---

## 4. TerraSAR-X / MERLIN Test Stacks

### 4.1 Access
```
Search: "MERLIN SAR despeckling dataset" on:
  - IEEE DataPort
  - Zenodo (zenodo.org)
  - DLR ground station data portal

Contact: Authors of Dalsasso et al. IEEE TGRS 2022 directly if dataset is not public.
```

### 4.2 Usage
- **Test only** — do not train on TerraSAR-X, train on Sentinel-1.
- Provides high-resolution (1–3 m) SAR for edge preservation evaluation.
- Compare against MERLIN's published numbers on the same test set.

---

## 5. Synthetic Dataset Generation

### 5.1 Generation Script
```python
import numpy as np
from scipy.stats import gamma

def add_speckle(R: np.ndarray, L: int = 1) -> np.ndarray:
    """
    Add multiplicative Gamma speckle to clean reflectivity map R.
    Returns noisy intensity I = R * S, S ~ Gamma(L, 1/L).
    
    Args:
        R: Clean reflectivity, shape (H, W), positive float32
        L: Number of looks (1 for SLC, >1 for GRD)
    Returns:
        I: Noisy intensity, same shape as R
    """
    S = gamma.rvs(a=L, scale=1/L, size=R.shape).astype(np.float32)
    return R * S

def generate_paired_looks(R: np.ndarray, L: int = 1):
    """Generate two independent looks for Noise2Noise training."""
    I1 = add_speckle(R, L)
    I2 = add_speckle(R, L)   # independent draw
    return I1, I2

# Correlated speckle version (for realism):
def add_correlated_speckle(R: np.ndarray, L: int, psf: np.ndarray) -> np.ndarray:
    """
    Add speckle correlated according to system PSF.
    Uses Gaussian PSF as a proxy for Sentinel-1 azimuth weighting.
    """
    from scipy.signal import fftconvolve
    # Generate white Gamma noise
    S_white = gamma.rvs(a=L, scale=1/L, size=R.shape).astype(np.float32)
    # Convolve with PSF to introduce correlation
    S_corr = fftconvolve(S_white, psf, mode='same')
    # Renormalise to preserve mean
    S_corr = S_corr / S_corr.mean() 
    return R * S_corr
```

### 5.2 Recommended Clean Images for Synthetic Experiments
| Source | Reason |
|---|---|
| SEN12MS Sentinel-2 patches | Co-registered with S1; realistic land cover |
| UC Merced land use dataset | Standard benchmark; known categories |
| DIV2K high-resolution images | Diverse textures; standard denoising benchmark |

---

## 6. Data Splits

### 6.1 Sentinel-1 Multi-Temporal Stack Split
```
Training scenes:    8–10 geographic regions, ≥10 temporal acquisitions each
Validation scenes:  2 regions (held out during training)
Test scenes:        2 regions NOT used in training or validation
```

### 6.2 Synthetic Dataset Split
```
Train: 80% of SEN12MS ROIs (spring + summer seasons)
Val:   10% (fall season)
Test:  10% (winter season)
```

### 6.3 Patch Extraction
```python
PATCH_SIZE = 256       # pixels
STRIDE     = 128       # 50% overlap during training
MIN_VALID  = 0.95      # minimum fraction of valid (non-NaN) pixels per patch

def extract_patches(image, patch_size=256, stride=128):
    H, W = image.shape
    patches = []
    for i in range(0, H - patch_size + 1, stride):
        for j in range(0, W - patch_size + 1, stride):
            patch = image[i:i+patch_size, j:j+patch_size]
            if np.isfinite(patch).mean() >= MIN_VALID:
                patches.append(patch)
    return patches
```

---

## 7. Storage Estimates

| Dataset | Raw Size | After Preprocessing |
|---|---|---|
| Sentinel-1 SLC (10 scenes × 10 acquisitions) | ~300 GB | ~50 GB (256×256 patches, float32) |
| Sentinel-1 GRD | ~100 GB | ~20 GB |
| SEN12MS (partial, 2 seasons) | ~200 GB | ~30 GB |
| TerraSAR-X test stacks | ~5 GB | ~2 GB |
| Synthetic | Generated on-the-fly | 0 extra storage |

**Total disk recommendation: ≥ 1 TB SSD for comfortable working storage.**

---

## 8. Homogeneous Region Annotations (for ENL)

Manually delineate the following for each test scene and save as GeoJSON:
- Calm water body (lake / reservoir)
- Agricultural field (pre-harvest, single crop)
- Paved runway or large parking lot (urban stable)

```python
import geopandas as gpd
import rasterio
from rasterio.mask import mask

def extract_roi(tif_path, geojson_path):
    gdf = gpd.read_file(geojson_path)
    with rasterio.open(tif_path) as src:
        out_image, _ = mask(src, gdf.geometry, crop=True)
    return out_image[0]   # single band

def compute_enl(roi: np.ndarray) -> float:
    """Equivalent Number of Looks from homogeneous region."""
    mu  = roi.mean()
    var = roi.var()
    return (mu / np.sqrt(var)) ** 2   # = mu² / var
```
