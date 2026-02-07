# DeadwoodAI

**DeadwoodAI** is a lightweight, GIS-ready toolbox for detecting and segmenting deadwood and log features from UAV orthomosaic imagery using Meta AI’s **Segment Anything Model (SAM)**.

The toolbox preserves geospatial metadata and produces outputs suitable for:

- ecological analysis
- biomass estimation
- wildfire fuel mapping
- GIS-based workflows

DeadwoodAI is designed for:

- UAV orthomosaic processing
- large-area segmentation via tiling
- automated mask generation
- post-processing into GIS vector products

---

## Table of Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
  - [Option A – Conda + pip (recommended)](#option-a--conda--pip-recommended)
  - [Option B – Conda environment YAML](#option-b--conda-environment-yaml)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
  - [Example configuration](#example-configuration)
  - [Key configuration parameters](#key-configuration-parameters)
- [Post-processing Utilities](#post-processing-utilities)
- [Repository Structure](#repository-structure)
- [Troubleshooting](#troubleshooting)
- [Citation & Acknowledgements](#citation--acknowledgements)
- [Planned Improvements](#planned-improvements)

---

## Features

DeadwoodAI provides:

- Automatic mask generation using SAM (AMG)
- Direct processing of UAV GeoTIFF orthomosaics
- Preservation of geospatial metadata
- Tile-based processing for large mosaics
- YAML-config driven execution
- GIS-ready outputs
- Post-processing utilities for merging and metric extraction

Typical outputs include:

- segmentation masks
- merged vector layers
- per-object shape metrics
- GIS-ready datasets

---

## Requirements

### Operating Systems
Tested on:

- Windows 10/11
- Linux (expected to work)

### Software

- Python 3.10 recommended
- Conda or Miniconda
- Git
- CUDA-enabled GPU strongly recommended

### Hardware

- NVIDIA GPU recommended for performance
- CPU execution supported but slower

---

## Installation

### Option A – Conda + pip (recommended)

Create environment:

```bash
conda create -n DeadwoodAI python=3.10 -y
conda activate DeadwoodAI
python -m pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio
pip install -e .
python -c "import torch; print(torch.__version__); print('cuda:', torch.cuda.is_available()); print('devices:', torch.cuda.device_count())"

Option B – Conda environment YAML
conda env create -f environment/deadwoodai.yml
conda activate DeadwoodAI
pip install -e .
pip install "git+https://github.com/facebookresearch/segment-anything.git"


If CUDA conflicts occur, prefer Option A.
Quick Start

Edit configuration file:

configs/sam_amg.yaml


Run segmentation:

python -m deadwoodai.sam.run_amg_geotiff --config configs/sam_amg.yaml


Outputs are written to the configured output directory.

Configuration

DeadwoodAI workflows are controlled through YAML configuration files.

Example configuration
device: auto
model_type: vit_h
checkpoint: "C:/models/sam_vit_h_4b8939.pth"

input_geotiff: "D:/uav/orthos/site01.tif"
output_dir: "D:/uav/outputs/site01_sam"

tile_size: 2048
tile_overlap: 128

points_per_side: 32
pred_iou_thresh: 0.88
stability_score_thresh: 0.92
crop_n_layers: 1
min_mask_region_area: 1000

Key configuration parameters
Parameter	Description
device	auto / cuda / cpu
model_type	SAM backbone type
checkpoint	Path to SAM checkpoint
input_geotiff	Single GeoTIFF input
input_dir	Folder of GeoTIFF inputs
output_dir	Output directory
tile_size	Tile size for large images
tile_overlap	Tile overlap pixels
points_per_side	AMG sampling density
pred_iou_thresh	Mask IoU threshold
stability_score_thresh	Mask stability threshold
min_mask_region_area	Minimum mask size
Post-processing Utilities

Scripts are located in:

src/deadwoodai/post/


Typical post-processing tasks include:

merging tiled outputs

computing object metrics

generating merged GIS layers

computing object statistics

Example:

python -m deadwoodai.post.merge_logs_and_add_metrics --help

Repository Structure
DeadwoodAI/
│
├── configs/
│   └── sam_amg.yaml
│
├── environment/
│   └── deadwoodai.yml
│
├── src/deadwoodai/
│   ├── sam/
│   │   ├── run_amg_geotiff.py
│   │   └── utils_geo.py
│   │
│   ├── post/
│   │   ├── merge_logs_and_add_metrics.py
│   │   ├── add_shape_metrics_and_merge.py
│   │   └── straighten_logs_centerline.py
│   │
│   └── utils/
│
└── README.md

Troubleshooting
Segment Anything not found

Install:

pip install "git+https://github.com/facebookresearch/segment-anything.git"

CUDA not detected

Check:

python -c "import torch; print(torch.cuda.is_available())"


If False:

install NVIDIA drivers

reinstall CUDA PyTorch wheels

or run with device: cpu

PowerShell errors

Do not copy prompts such as:

(base) PS C:\>


Only execute commands.

Citation & Acknowledgements

DeadwoodAI builds upon:

Segment Anything Model (Meta AI)

PyTorch ecosystem

rasterio, geopandas, shapely, pyproj

Please cite SAM when publishing results.

Planned Improvements

Upcoming enhancements include:

Unified CLI interfaces

Automated batch processing

Improved tiling & stitching

Interactive visualization utilities

Performance optimization

Documentation and tutorial
