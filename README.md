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
Create environment
