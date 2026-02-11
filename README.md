DeadwoodAI

License • Python Package • GPU Support • Research Tool

DeadwoodAI: Automated Detection and Analysis of Coarse Woody Debris Using Segment Anything Model and Geospatial Post-processing

Authors:
Nadeem Fareed, Carlos A. Silva, Susan Prichard, and collaborators

DeadwoodAI provides tools for:

i) automatic segmentation of coarse woody debris (CWD) and deadwood from high-resolution imagery using the Segment Anything Model (SAM),

ii) geospatial post-processing and refinement of detected objects,

iii) computation of ecological and structural indicators,

iv) generation of plots and statistics for ecological and fire-fuel analysis.

The framework is designed for large geospatial datasets and research workflows in forest ecology, fuels analysis, and remote sensing.

Getting Started
Requirements

Install:

• Python ≥ 3.10
• Conda / Miniconda (recommended)
• Git
• CUDA GPU recommended for large datasets

Dependencies include:

• PyTorch
• segment-anything
• numpy
• geopandas
• rasterio
• shapely
• matplotlib

Installation
Clone repository
git clone https://github.com/nadeemfareed/DeadwoodAI.git
cd DeadwoodAI

Create environment
conda env create -f environment/deadwoodai.yml
conda activate deadwoodai


or install directly:

pip install -e .

Install SAM

Install Meta's Segment Anything:

pip install segment-anything


Download SAM checkpoint (e.g.):

sam_vit_h_4b8939.pth


Store in accessible path.

Verify installation
python -m deadwoodai --help

Running DeadwoodAI Workflow
Step 1 — Prepare imagery

Input data should be:

• Orthorectified imagery
• GeoTIFF format
• High resolution recommended (2–10 cm)

Step 2 — Configure SAM

Edit:

configs/sam_amg.yaml


Example:

sam_checkpoint: "/path/to/sam_model.pth"
model_type: vit_h
device: cuda
points_per_side: 32
pred_iou_thresh: 0.86
stability_score_thresh: 0.92

Step 3 — Run segmentation
python -m deadwoodai.sam.run_amg_geotiff \
  --input input.tif \
  --output masks.gpkg \
  --config configs/sam_amg.yaml


Output:

• Segmented polygons
• Spatially aligned masks

Step 4 — Post-processing

Detected masks are refined to remove noise and compute metrics.

Processing includes:

• polygon cleaning
• small object removal
• log straightening
• indicator computation

Run:

python -m deadwoodai.post.postprocess_pipeline \
  --input masks.gpkg \
  --output cleaned_logs.gpkg

Step 5 — Generate plots and analysis
python -m deadwoodai.post.stats_and_viz \
  --input cleaned_logs.gpkg \
  --outdir results/


Outputs include:

• length distributions
• orientation plots
• density summaries
• spatial distribution maps
• CSV statistics tables

Example Workflow
GeoTIFF imagery
        ↓
SAM segmentation
        ↓
Mask polygons
        ↓
Post-processing
        ↓
Cleaned logs
        ↓
Metrics & indicators
        ↓
Plots and analysis

Performance Tips

• Tile very large imagery
• Use GPU when available
• Adjust SAM density parameters
• Filter very small objects early

References

Meta AI. Segment Anything Model (SAM).
https://segment-anything.com

R Core Team. R: A Language and Environment for Statistical Computing.
https://www.r-project.org/

Acknowledgements

Development supported by research efforts in forest fuels, LiDAR analytics, and ecological modeling communities.

Reporting Issues

Please report issues or feature requests via:

https://github.com/nadeemfareed/DeadwoodAI/issues

Citing DeadwoodAI

If using DeadwoodAI in publications, please cite:

Fareed, N., Silva, C. A., Prichard, S., et al.
DeadwoodAI: Automated Detection and Analysis of Coarse Woody Debris Using Segment Anything and Geospatial Processing.
(Manuscript in preparation)

Disclaimer

DeadwoodAI is provided without warranty. Users assume full responsibility for interpretation and application of results.
