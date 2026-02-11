# DeadwoodAI

**License • Python Package • GPU Support • Research Tool**

## DeadwoodAI: Automated Detection and Analysis of Coarse Woody Debris Using Segment Anything Model and Geospatial Post-processing

**Authors:**  
Nadeem Fareed, Carlos A. Silva, Susan Prichard, and collaborators

---

DeadwoodAI provides tools for:

1. Automatic segmentation of coarse woody debris (CWD) and deadwood from high-resolution imagery using the Segment Anything Model (SAM),
2. Geospatial post-processing and refinement of detected objects,
3. Computation of ecological and structural indicators,
4. Generation of plots and statistics for ecological and fire-fuel analysis.

The framework is designed for **large geospatial datasets** and research workflows in forest ecology, fuels analysis, and remote sensing.
---

# Getting Started

## Requirements

Install:

- Python ≥ 3.10
- Conda / Miniconda (recommended)
- Git
- CUDA GPU recommended for large datasets
Dependencies include:

- PyTorch
- segment-anything
- numpy
- geopandas
- rasterio
- shapely
- matplotlib
---

# Installation
## Clone repository

```bash
git clone https://github.com/nadeemfareed/DeadwoodAI.git
cd DeadwoodAI

---

## 📦 Block 7 — Create Environment

```markdown
## Create environment

```bash
conda env create -f environment/deadwoodai.yml
conda activate deadwoodai
pip install -e .

---

## 📦 Block 8 — Install SAM

```markdown
---

## Install SAM

Install Meta's Segment Anything:

```bash
pip install segment-anything

---

## 📦 Block 8 — Install SAM

```markdown
---

## Install SAM

Install Meta's Segment Anything:

```bash
pip install segment-anything
sam_vit_h_4b8939.pth

---

## 📦 Block 9 — Verify Installation

```markdown
## Verify installation

```bash
python -m deadwoodai --help

---
## Step 1 — Prepare imagery

Input data should be:

- Orthorectified imagery
- GeoTIFF format
- High resolution recommended (2–10 cm)
## Step 2 — Configure SAM

Edit:


Example configuration:

```yaml
sam_checkpoint: "/path/to/sam_model.pth"
model_type: vit_h
device: cuda
points_per_side: 32
pred_iou_thresh: 0.86
stability_score_thresh: 0.92

---

## 📦 Block 13 — Run Segmentation

```markdown
## Step 3 — Run segmentation

```bash
python -m deadwoodai.sam.run_amg_geotiff \
  --input input.tif \
  --output masks.gpkg \
  --config configs/sam_amg.yaml

---

## 📦 Block 14 — Post-processing

```markdown
## Step 4 — Post-processing

Detected masks are refined to remove noise and compute metrics.

Processing includes:

- Polygon cleaning
- Small object removal
- Log straightening
- Indicator computation
Run:

```bash
python -m deadwoodai.post.postprocess_pipeline \
  --input masks.gpkg \
  --output cleaned_logs.gpkg

---

## 📦 Block 16 — Generate Plots

```markdown
## Step 5 — Generate plots and analysis

```bash
python -m deadwoodai.post.stats_and_viz \
  --input cleaned_logs.gpkg \
  --outdir results/
Outputs include:

Length distributions

Orientation plots

Density summaries

Spatial distribution maps

CSV statistics tables

---

## 📦 Block 17 — Example Workflow Diagram

```markdown
---

# Example Workflow

---

# Performance Tips

- Tile very large imagery
- Use GPU when available
- Adjust SAM density parameters
- Filter very small objects early
---

# References

Meta AI. Segment Anything Model (SAM).  
https://segment-anything.com

R Core Team. R: A Language and Environment for Statistical Computing.  
https://www.r-project.org/
---

# Acknowledgements

Development supported by research efforts in forest fuels, LiDAR analytics, and ecological modeling communities.
---

# Reporting Issues

Please report issues or feature requests via:

https://github.com/nadeemfareed/DeadwoodAI/issues
---

# Citing DeadwoodAI

If using DeadwoodAI in publications, please cite:

Fareed, N., Silva, C. A., Prichard, S., et al.  
*DeadwoodAI: Automated Detection and Analysis of Coarse Woody Debris Using Segment Anything and Geospatial Processing.*  
(Manuscript in preparation)
---

# Disclaimer

DeadwoodAI is provided without warranty. Users assume full responsibility for interpretation and application of results.


