# DeadwoodAI

DeadwoodAI is a lightweight toolbox for extracting **deadwood / log features** from UAV orthomosaics using **Meta’s Segment Anything Model (SAM)** and exporting **GIS-ready outputs** for downstream analysis.

It provides:
1) SAM-based polygon segmentation from GeoTIFF orthomosaics  
2) A unified post-processing pipeline to compute shape metrics, filter log candidates, merge duplicates, and optionally straighten logs

---

## Contents
- Features
- Requirements
- Installation
- Getting started (end-to-end)
- Configuration (SAM YAML)
- Post-processing pipeline (deadwood detection + GIS outputs)
- Outputs (what files you get)
- Troubleshooting
- Citation / Acknowledgements
- Repository structure

---
## 🔄 Processing Workflow

```mermaid
flowchart TD
    A[Input GeoTIFF / Orthomosaic] --> B[SAM Segmentation]
    B --> C[Mask Polygons]
    C --> D[Post-processing]
    D --> E[Cleaned Deadwood Objects]
    E --> F[Metric Extraction]
    F --> G[Plots & Indicators]
    G --> H[Reports & Analysis]

## Features
### Segmentation (SAM)
- Run SAM Automatic Mask Generator (AMG) on UAV orthomosaic GeoTIFFs
- Preserve georeferencing
- Export polygons to GeoPackage (`.gpkg`) for GIS workflows

### Post-processing (Deadwood detection + GIS)
- Compute shape metrics (area, perimeter, elongation, compactness, min-rot-rect length/width, L/W ratio)
- Plot metric distributions + quantiles to help tune thresholds
- Filter log candidates using geometry rules
- Merge duplicate/overlapping polygons into single logs
- Optional log “straightening” using centerline-based geometry cleanup
- Export GIS layers as Shapefiles (`.shp`) for ArcGIS/QGIS

---

## Requirements
- Windows 10/11 (tested) or Linux
- Python 3.10 recommended
- NVIDIA GPU strongly recommended (CUDA-enabled PyTorch)
- `git` installed (required to install Segment Anything)

---

## Installation

> **Important (Windows):** always run installation commands **from the repo root**:
> `C:\git\DeadwoodAI`
>
> If you run `pip install -e .` from another folder, pip may try to parse the wrong `pyproject.toml`.

### Option A — Conda + pip (recommended)

```powershell
# 1) create env
conda create -n DeadwoodAI python=3.10 -y
conda activate DeadwoodAI

# 2) upgrade pip
python -m pip install --upgrade pip

# 3) install CUDA PyTorch (example: CUDA 12.1)
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio

# 4) install Segment Anything
pip install "git+https://github.com/facebookresearch/segment-anything.git"

# 5) install DeadwoodAI (editable dev mode)
cd C:\git\DeadwoodAI
pip install -e .

# 6) verify GPU
python -c "import torch; print(torch.__version__); print('cuda:', torch.cuda.is_available()); print('devices:', torch.cuda.device_count())"
Option B — Environment YAML
cd C:\git\DeadwoodAI
conda env create -f .\environment\deadwoodai.yml
conda activate DeadwoodAI

pip install "git+https://github.com/facebookresearch/segment-anything.git"
pip install -e .
If you see CUDA / solver conflicts, prefer Option A.

Getting started (end-to-end)
0) Download a SAM checkpoint
Download the SAM checkpoint (example):

sam_vit_h_4b8939.pth

Place it somewhere like:

C:\models\sam_vit_h_4b8939.pth

1) Configure SAM (YAML)
Edit:

configs/sam_amg.yaml

Quick edit from PowerShell:

notepad .\configs\sam_amg.yaml
2) Run segmentation (GeoTIFF → GeoPackage polygons)
cd C:\git\DeadwoodAI
conda activate DeadwoodAI

python -m deadwoodai.sam.run_amg_geotiff --config .\configs\sam_amg.yaml
Output: a .gpkg containing polygon segments
Default layer name: sam_segments

3) Run post-processing (deadwood detection + GIS outputs)
This step performs:

metric computation

filtering (deadwood/log candidates)

merging duplicates

optional straightening

GIS exports

cd C:\git\DeadwoodAI
conda activate DeadwoodAI

python -m deadwoodai.post.postprocess_pipeline `
  --in "D:\uav\orthos\site01_sam_segments.gpkg" `
  --out_dir "D:\uav\outputs\site01_post" `
  --min_area 0.5 `
  --min_elong 8 `
  --max_compact 0.25 `
  --min_lw 6 `
  --primary_dup 0.90 `
  --secondary_dup 0.70 `
  --secondary_dn 1.5 `
  --straighten
Tip: The best way to tune thresholds is to inspect:
out_dir\plots\metric_quantiles.txt + the PNG distribution plots.

Configuration (SAM YAML)
A typical configs/sam_amg.yaml looks like:

# Device: cpu | cuda | auto
device: auto

# SAM model type: vit_h | vit_l | vit_b
model_type: vit_h

# Path to SAM checkpoint
checkpoint: "C:/models/sam_vit_h_4b8939.pth"

# Input orthomosaic
input_geotiff: "D:/uav/orthos/site01.tif"

# Output GeoPackage (AUTO writes next to the input tif)
out_gpkg: "AUTO"
out_layer: "sam_segments"

# Optional tiling for huge orthos
use_tiling: true
tile_size: 2048
tile_overlap: 128

# AutomaticMaskGenerator parameters
points_per_side: 32
pred_iou_thresh: 0.88
stability_score_thresh: 0.92
crop_n_layers: 1
min_mask_region_area: 1000
Post-processing pipeline (what it does)
Input:

*.gpkg from SAM (polygons)

Processing:

Ensures projected CRS in meters (UTM if input is geographic)

Computes metrics:

area_m2, perim_m, elong, compact

min bounding geometry length/width: mbg_len_m, mbg_wid_m, lw_ratio

Saves plots/quantiles for tuning

Filters log candidates using thresholds:

--min_area

--min_elong

--max_compact

--min_lw

Merges duplicate/overlapping polygons into final logs

Optional: straightens logs using centerline cleanup

Outputs are exported for ArcGIS/QGIS use.

Outputs (files you get)
When you run postprocess_pipeline, your --out_dir will contain:

raw_metrics.shp
All SAM polygons with computed metrics

plots\
Distribution PNGs + metric_quantiles.txt

log_candidates.shp
Filtered candidates (deadwood/log-like shapes)

logs_merged.shp
Final merged logs layer

logs_merged_straightened.shp
Optional straightened logs (if --straighten)

Troubleshooting
1) ModuleNotFoundError: No module named 'deadwoodai'
You installed from the wrong folder.

Fix:

cd C:\git\DeadwoodAI
pip install -e .
2) segment_anything missing
pip install "git+https://github.com/facebookresearch/segment-anything.git"
3) CUDA not detected
python -c "import torch; print(torch.cuda.is_available())"
If False:

install/update NVIDIA drivers

reinstall CUDA PyTorch wheels (cu121 example)

4) PowerShell “CommandNotFound” errors
Do not paste README headings or sentences into PowerShell.
Only run the commands inside code blocks.

Citation / Acknowledgements
Please cite as:
Nadeem Fareed, Carlos Alberto Cilva, Susan Prichard.

BibTeX (template)
@software{DeadwoodAI,
  author  = {Fareed, Nadeem and Cilva, Carlos Alberto and Prichard, Susan},
  title   = {DeadwoodAI: UAV deadwood segmentation and GIS pipeline using Segment Anything Model (SAM)},
  year    = {2026},
  url     = {https://github.com/nadeemfareed/DeadwoodAI}
}
Upstream acknowledgements
Segment Anything Model (SAM) by Meta AI / facebookresearch

PyTorch

Geo stack: rasterio, geopandas, shapely, pyproj

Repository structure
DeadwoodAI/
  configs/
    sam_amg.yaml
  environment/
    deadwoodai.yml
  deadwoodai/
    sam/
      run_amg_geotiff.py
      utils_geo.py
    post/
      postprocess_pipeline.py
      merge_logs_and_add_metrics.py
      add_shape_metrics_and_merge.py
      straighten_logs_centerline.py
    cli.py
  pyproject.toml
  README.md
  LICENSE
