DeadwoodAI

DeadwoodAI is a lightweight, GIS-ready toolbox for detecting and segmenting deadwood and log features from UAV orthomosaic imagery using Meta AI's Segment Anything Model (SAM).

The toolbox preserves geospatial metadata and produces outputs suitable for ecological analysis, biomass estimation, and wildfire fuel mapping workflows.

DeadwoodAI is designed for:

UAV orthomosaic processing

large-area segmentation using tiling

automated mask generation

post-processing into vector GIS products

Table of Contents

Features

Requirements

Installation

Option A – Conda + pip (recommended)

Option B – Conda environment YAML

Quick Start

Configuration

Example configuration

Key configuration parameters

Post-processing utilities

Repository structure

Troubleshooting

Citation and acknowledgements

Planned improvements

Features

DeadwoodAI provides:

• Automatic mask generation using SAM (AMG)
• Direct processing of UAV GeoTIFF orthomosaics
• Preservation of georeferencing information
• Tile-based processing for large mosaics
• Config-driven execution using YAML
• GIS-friendly outputs for downstream analysis
• Post-processing utilities for merging and metric computation

Typical outputs include:

raster masks

merged vector layers

object shape metrics

GIS-ready datasets

Requirements
Operating systems

Tested on:

Windows 10/11

Linux (expected to work)

Software

Python 3.10 (recommended)

Conda or Miniconda

Git

CUDA-enabled GPU strongly recommended

Hardware

NVIDIA GPU recommended for performance

CPU execution supported but slower

Installation
Option A – Conda + pip (Recommended)

Create environment:

conda create -n DeadwoodAI python=3.10 -y
conda activate DeadwoodAI
python -m pip install --upgrade pip


Install PyTorch (example for CUDA 12.1):

pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio


Install Segment Anything:

pip install "git+https://github.com/facebookresearch/segment-anything.git"


Install DeadwoodAI:

pip install -e .


Verify GPU:

python -c "import torch; print(torch.__version__); print('cuda:', torch.cuda.is_available()); print('devices:', torch.cuda.device_count())"

Option B – Conda environment YAML
conda env create -f environment/deadwoodai.yml
conda activate DeadwoodAI
pip install -e .
pip install "git+https://github.com/facebookresearch/segment-anything.git"


If CUDA conflicts occur, prefer Option A.

Quick Start

Edit configuration:

configs/sam_amg.yaml


Run segmentation:

python -m deadwoodai.sam.run_amg_geotiff --config configs/sam_amg.yaml


Outputs will be written to the configured output directory.

Configuration

DeadwoodAI runs entirely from YAML configuration files.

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
model_type	SAM backbone (vit_h, vit_l, vit_b)
checkpoint	Path to SAM checkpoint
input_geotiff	Single GeoTIFF input
input_dir	Folder of GeoTIFFs
output_dir	Output directory
tile_size	Tile size for large rasters
tile_overlap	Tile overlap pixels
points_per_side	AMG sampling density
pred_iou_thresh	Mask IoU threshold
stability_score_thresh	Mask stability threshold
min_mask_region_area	Minimum mask size
Post-processing Utilities

Post-processing scripts are located in:

src/deadwoodai/post/


Typical steps include:

• merging tile outputs
• computing shape metrics
• generating merged GIS layers
• computing object statistics

Example usage:

python -m deadwoodai.post.merge_logs_and_add_metrics --help


Scripts should expose CLI help for consistent usage.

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

or use CPU mode via config

PowerShell errors

Do not copy prompts like:

(base) PS C:\>


Only execute commands themselves.

Citation & Acknowledgements

DeadwoodAI builds upon:

Segment Anything Model (Meta AI)

PyTorch ecosystem

rasterio, geopandas, shapely, pyproj

Please cite SAM when publishing results.
