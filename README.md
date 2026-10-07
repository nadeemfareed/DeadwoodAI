# DeadwoodAI

**DeadwoodAI** is an open-source geospatial workflow for detecting and
characterizing downed woody material from georeferenced aerial RGB
imagery. It combines the Segment Anything Model (SAM) with
geometry-based filtering, overlap refinement, log straightening,
centerline extraction, and coarse woody debris (CWD) statistics.

DeadwoodAI supports **single-image processing**, **local multi-temporal
analysis**, and **USDA NAIP acquisition and temporal workflows**.

> **Release status:** DeadwoodAI v0.1.2 is a research software release.
> The validated reference segmentation backend is **SAM 1 ViT-H**.
> Outputs should be scientifically validated for the imagery type,
> spatial resolution, forest structure, and study objective before
> ecological interpretation.

## Quick start

For most users, the normal workflow is:

``` text
install DeadwoodAI
        ↓
download/verify the SAM model
        ↓
check the installation
        ↓
run one command on a georeferenced RGB GeoTIFF
        ↓
inspect deadwood vectors, centerlines, statistics, figures, and CWD indicators
```

### 1. Create an environment

``` bash
conda create -n deadwoodai python=3.10 pip -y
conda activate deadwoodai
python -m pip install --upgrade pip
```

### 2. Install PyTorch, Segment Anything, and DeadwoodAI

The validated CUDA 12.1 environment uses:

``` bash
python -m pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install "git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf"
git clone https://github.com/nadeemfareed/DeadwoodAI.git
cd DeadwoodAI
python -m pip install -e .
```

If your system requires a different PyTorch build, install the build
appropriate for your operating system/GPU before installing DeadwoodAI.

### 3. Download the validated SAM model

``` bash
deadwoodai sam-model download
deadwoodai sam-model verify
```

The managed SAM ViT-H checkpoint is checksum-verified before automatic
use.

### 4. Check the installation

``` bash
deadwoodai doctor
```

For GPU processing, confirm that the report shows `CUDA: True`, a GPU
name, `SAM import: PASS`, and `SAM model: VERIFIED`.

### 5. Process an image

The primary user command is intentionally short:

``` bash
deadwoodai predict --input orthomosaic.tif --output results
```

Windows PowerShell example:

``` powershell
deadwoodai predict `
    --input "D:\imagery\orthomosaic.tif" `
    --output "D:\results\DeadwoodAI_output"
```

`predict` automatically runs the standard single-image pipeline. Device
selection and SAM prompt batching are automatic unless explicitly
overridden.

### What `predict` does

``` text
georeferenced RGB GeoTIFF
        ↓
SAM candidate segmentation
        ↓
georeferenced candidate polygons
        ↓
geometry-based deadwood filtering
        ↓
overlap merging
        ↓
polygon straightening
        ↓
centerline extraction
        ↓
statistical distributions
        ↓
CWD indicators
        ↓
processing manifest
```

A normal project is organized approximately as:

``` text
results/
  segmentation/
    sam_candidates.gpkg
  deadwood/
    raw_metrics_cleaned.shp
    logs_only.shp
    logs_merged.shp
    logs_merged_straightened.shp
    logs_centerlines.shp
  analysis/
    distributions/
      summary_stats.csv
      freq_tables_all_metrics.csv
      hist_*.png
      compare_*.png
    cwd_indicators/
      ... CSV and figure products ...
  processing_manifest.json
```

For most users, **no separate post-processing or analysis command is
required**. Use the lower-level commands later in this README only when
you intentionally want to run individual stages.

## Which command should I use?

  -----------------------------------------------------------------------
  Goal                                Recommended command
  ----------------------------------- -----------------------------------
  Process one local RGB GeoTIFF       `deadwoodai predict`
  end-to-end                          

  Generate SAM candidate polygons     `deadwoodai sam`
  only                                

  Process an existing candidate       `deadwoodai post`
  vector layer                        

  Process repeated local acquisitions `deadwoodai timeseries`

  Discover/download NAIP imagery      `deadwoodai acquire-naip`

  Run the NAIP                        `deadwoodai workflow`
  acquisition-to-deadwood workflow    

  Check software/GPU/model readiness  `deadwoodai doctor`

  Download or verify the managed SAM  `deadwoodai sam-model`
  checkpoint                          
  -----------------------------------------------------------------------

## Contents

-   [Quick start](#quick-start)
-   [Which command should I use?](#which-command-should-i-use)
-   [Workflow](#workflow)
-   [Key capabilities](#key-capabilities)
-   [Requirements](#requirements)
-   [Installation](#installation)
-   [Model setup](#model-setup)
-   [Check the installation](#check-the-installation)
-   [Complete processing of a single
    image](#complete-processing-of-a-single-image)
-   [SAM segmentation only](#2-sam-segmentation-only)
-   [Post-processing only](#3-post-processing-only)
-   [Analysis](#4-analysis)
-   [Local multi-temporal imagery](#5-local-multi-temporal-imagery)
-   [NAIP imagery acquisition](#6-naip-imagery-acquisition)
-   [NAIP multi-temporal analysis](#7-naip-multi-temporal-analysis)
-   [Outputs](#outputs)
-   [Reference scientific profiles](#reference-scientific-profiles)
-   [GPU and performance behavior](#gpu-and-performance-behavior)
-   [Reproducibility](#reproducibility)
-   [Scientific interpretation and
    limitations](#scientific-interpretation-and-limitations)
-   [Troubleshooting](#troubleshooting)
-   [Development and testing](#development-and-testing)
-   [Migration to another
    workstation](#migration-to-another-workstation)
-   [Citation](#citation)
-   [License](#license)

------------------------------------------------------------------------

## Workflow

The reference DeadwoodAI processing chain is:

``` text
Georeferenced imagery
        |
        v
image preprocessing
        |
        v
SAM automatic mask generation
        |
        v
georeferenced candidate polygons
        |
        v
shape metrics
        |
        v
tile-artifact + large-blob removal
        |
        v
geometric log selection
        |
        v
overlap merging
        |
        v
log straightening
        |
        v
centerline extraction
        |
        v
statistical distributions + CWD indicators
```

For temporal imagery, the same processing chain is applied independently
to each acquisition and the resulting metrics are assembled into
temporal tables and figures.

## Key capabilities

DeadwoodAI currently provides:

-   SAM-based candidate segmentation from georeferenced RGB GeoTIFF
    imagery.
-   Versioned reference SAM and post-processing profiles.
-   Automatic CPU/CUDA selection and hardware-aware SAM prompt batching.
-   Geometry-based extraction of elongated downed-log candidates.
-   Removal of tile-like segmentation artifacts and implausibly large
    blobs.
-   Overlap merging, polygon straightening, and log centerline
    generation.
-   Summary statistics, frequency distributions, geometry plots, and CWD
    indicators.
-   Batch SAM processing for folders of GeoTIFFs.
-   Local multi-temporal processing from folders or explicit JSON
    manifests.
-   NAIP discovery and AOI-bounded remote Cloud-Optimized GeoTIFF reads.
-   Preservation of distinct acquisition dates rather than collapsing
    all imagery from a year into one observation.
-   Resume support for temporal projects through per-acquisition
    completion markers.
-   Managed SAM checkpoint download, verification, export, and import.
-   Processing manifests for reproducibility.

## Requirements

DeadwoodAI supports Python **3.10, 3.11, and 3.12**. The v0.1.2
reference environment uses Python 3.10.

Core requirements include NumPy, pandas, SciPy, OpenCV, Rasterio,
GeoPandas, Shapely, Fiona, PyProj, Matplotlib, and related
geospatial/scientific packages. PyTorch and SAM are installed separately
because the correct PyTorch build depends on the operating system and
GPU/CUDA configuration.

A CUDA-capable NVIDIA GPU is strongly recommended for SAM ViT-H. CPU
execution is supported but substantially slower.

## Installation

### Recommended Conda installation

Create a dedicated environment:

``` bash
conda create -n deadwoodai python=3.10 pip -y
conda activate deadwoodai
python -m pip install --upgrade pip
```

Install the appropriate PyTorch and TorchVision build for the computer.
For the CUDA 12.1 environment used during development and validation:

``` bash
python -m pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
```

Install Meta's Segment Anything package:

``` bash
python -m pip install "git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf"
```

Clone DeadwoodAI and install it:

``` bash
git clone https://github.com/nadeemfareed/DeadwoodAI.git
cd DeadwoodAI
python -m pip install -e .
```

For NAIP/STAC acquisition support:

``` bash
python -m pip install -e ".[naip]"
```

For the optional PDF CWD report:

``` bash
python -m pip install -e ".[report]"
```

For development/testing dependencies:

``` bash
python -m pip install -e ".[dev]"
```

The repository also contains `environment/deadwoodai.yml`, which records
the reference reproducibility environment. It is intentionally more
complete than the minimum user installation.

### Windows PowerShell

The same commands can be run from Anaconda PowerShell Prompt or
PowerShell after Conda initialization:

``` powershell
conda activate deadwoodai
cd "C:\path\to\DeadwoodAI"
python -m pip install -e .
```

## Model setup

The validated v0.1.2 backend is **SAM 1 ViT-H**. The checkpoint is not
committed to the Git repository.

Download the managed reference checkpoint:

``` bash
deadwoodai sam-model download
```

Verify its checksum:

``` bash
deadwoodai sam-model verify
```

Inspect its status and location:

``` bash
deadwoodai sam-model status
deadwoodai sam-model path
```

On Windows, managed checkpoints are normally stored under
`%LOCALAPPDATA%\DeadwoodAI\models`. On other platforms the default is
`~/.cache/deadwoodai/models`. Set `DEADWOODAI_MODEL_DIR` to use another
model directory.

The reference ViT-H checkpoint is verified by SHA-256 before it is
treated as the validated model.

## Check the installation

Run:

``` bash
deadwoodai doctor
```

This reports the DeadwoodAI and Python versions, core geospatial
packages, PyTorch, CUDA availability, GPU name, SAM import status, and
model verification status.

A GPU installation should report `CUDA: True` before production GPU
processing.

------------------------------------------------------------------------

## Complete processing of a single image

For an existing georeferenced RGB orthomosaic or aerial GeoTIFF,
`predict` is the recommended end-to-end command:

``` bash
deadwoodai predict --input /path/to/orthomosaic.tif --output /path/to/results
```

Windows PowerShell:

``` powershell
deadwoodai predict `
    --input "D:\imagery\orthomosaic.tif" `
    --output "D:\results\DeadwoodAI_output"
```

DeadwoodAI automatically selects CUDA when available and otherwise falls
back to CPU. The SAM prompt batch is also selected automatically
according to the runtime hardware policy.

Use an explicit device only when needed:

``` bash
deadwoodai predict --input orthomosaic.tif --output results --device cuda
deadwoodai predict --input orthomosaic.tif --output results --device cpu
```

Analysis is enabled by default. To intentionally skip statistics,
distributions, and CWD indicators:

``` bash
deadwoodai predict --input orthomosaic.tif --output results --no_analysis
```

For a first run on a new dataset, use the defaults before changing
scientific parameters. This makes the result directly traceable to the
released reference workflow.

## 2. SAM segmentation only

Run only the SAM candidate-generation stage:

``` bash
deadwoodai sam --in_tif /path/to/input.tif --out_gpkg /path/to/sam_candidates.gpkg --device auto
```

The standard output layer is `sam_segments`.

The reference scientific profile supplies the default model, tiling,
prompt grid, quality thresholds, and preprocessing settings. Most users
should leave these defaults unchanged.

### Batch SAM processing

For a directory of GeoTIFFs:

``` bash
deadwoodai sam-batch --in_dir /path/to/imagery --out_dir /path/to/segments
```

Use `--recursive` when GeoTIFFs are stored in nested folders. Use
`--overwrite` only when existing outputs should be replaced.

## 3. Post-processing only

If SAM candidate polygons already exist, run the geometry-based deadwood
extraction stage independently:

``` bash
deadwoodai post --in /path/to/sam_candidates.gpkg --out_dir /path/to/deadwood --straighten
```

The reference post-processing workflow computes geometric descriptors,
removes tile-box artifacts and implausibly large objects, selects
elongated log candidates, merges strongly overlapping candidates,
optionally straightens the accepted polygons, and creates centerlines.

Typical outputs are:

``` text
deadwood/
  raw_metrics_cleaned.shp
  logs_only.shp
  logs_merged.shp
  logs_merged_straightened.shp
  logs_centerlines.shp
```

The numerical defaults are maintained in `deadwoodai/post/profiles.py`
as the versioned profile `deadwoodai-post-v1`.

## 4. Analysis

For the normal workflow, **no additional analysis command is required**.
`deadwoodai predict` automatically runs the distribution and CWD
analysis after successful post-processing, and `deadwoodai timeseries`
runs the same analysis for each acquisition unless `--no-analysis` is
supplied.

### Distribution/statistical analysis from existing post-processing outputs

To regenerate the distribution products independently:

``` bash
python -m deadwoodai.post.stats_and_viz \
    --out_dir /path/to/deadwood \
    --report_dir /path/to/analysis/distributions \
    --bins 40 \
    --compare
```

This produces summary statistics, frequency tables, histograms, and
optional comparison plots.

### CWD indicators from existing post-processing outputs

``` bash
python -m deadwoodai.post.cwd_indicators \
    --logs_merged /path/to/deadwood/logs_merged.shp \
    --logs_merged_straightened /path/to/deadwood/logs_merged_straightened.shp \
    --logs_centerlines /path/to/deadwood/logs_centerlines.shp \
    --out_dir /path/to/analysis/cwd_indicators
```

The CWD analysis produces per-feature and summary metrics, orientation
and spatial-pattern products, grid-based continuity/patchiness
indicators, figures, CSV files, and an optional PDF report when
ReportLab is installed.

Use `--no_ripley` to skip Ripley K computation or `--no_pdf` to disable
the PDF report.

------------------------------------------------------------------------

## 5. Local multi-temporal imagery

DeadwoodAI can apply the same workflow independently to multiple
acquisitions and then aggregate their outputs.

### Folder-based discovery

``` bash
deadwoodai timeseries \
    --input-folder /path/to/temporal_imagery \
    --output /path/to/temporal_results \
    --device auto
```

Windows PowerShell:

``` powershell
deadwoodai timeseries `
    --input-folder "D:\imagery\temporal" `
    --output "D:\results\DeadwoodAI_timeseries" `
    --device auto
```

DeadwoodAI looks for GeoTIFF imagery recursively. Dates encoded in
parent-folder names or filenames are used to construct acquisitions.
Supported date evidence includes full dates and years. Files without a
recoverable temporal label are kept independent rather than being
silently combined.

A practical directory layout is:

``` text
temporal_imagery/
  2021-07-15/
    tile_01.tif
    tile_02.tif
  2022-07-18/
    orthomosaic.tif
  2023-08-02/
    orthomosaic.tif
```

Multiple images assigned to the same acquisition are mosaicked before
processing.

### Explicit temporal manifest

For publication workflows, complex surveys, or ambiguous filenames, an
explicit manifest is preferable:

``` bash
deadwoodai timeseries \
    --manifest /path/to/timeseries_manifest.json \
    --output /path/to/temporal_results \
    --device auto
```

The working temporal manifest is copied/written into the project output
and updated as processing proceeds.

### Resume behavior

Completed acquisitions receive a `.complete.json` marker. Re-running the
temporal command resumes the project and skips completed acquisitions by
default.

To force reprocessing:

``` bash
deadwoodai timeseries --manifest timeseries_manifest.json --output results --no-resume
```

------------------------------------------------------------------------

## 6. NAIP imagery acquisition

Install the NAIP optional dependencies first:

``` bash
python -m pip install -e ".[naip]"
```

DeadwoodAI can query NAIP imagery using an AOI supplied as Shapefile,
GeoPackage, KML/KMZ, CSV, or an EPSG:4326 bounding box.

### Inspect available imagery

``` bash
deadwoodai acquire-naip \
    --aoi_path /path/to/study_area.gpkg \
    --year_min 2010 \
    --year_max 2025 \
    --list_only
```

### Download one preferred acquisition

``` bash
deadwoodai acquire-naip \
    --aoi_path /path/to/study_area.gpkg \
    --acquire_root /path/to/acquired_imagery \
    --aoi_name study_area \
    --filename naip_clip.tif \
    --year_min 2018 \
    --year_max 2025 \
    --prefer best
```

A specific year and ground sampling distance can be requested with
`--target_year` and `--target_gsd`.

DeadwoodAI performs AOI-bounded reads from remote NAIP Cloud-Optimized
GeoTIFFs rather than downloading entire source tiles when only a small
study area is required.

### Acquire -\> SAM -\> post-processing workflow

The `workflow` command provides the acquisition-oriented
NAIP-to-deadwood path:

``` bash
deadwoodai workflow \
    --aoi_path /path/to/study_area.gpkg \
    --acquire_root /path/to/project \
    --year_min 2018 \
    --year_max 2025 \
    --device auto
```

For an image that already exists locally, prefer `deadwoodai predict`.

------------------------------------------------------------------------

## 7. NAIP multi-temporal analysis

The temporal NAIP workflow discovers **distinct acquisitions**, writes a
temporal manifest, resolves the source STAC items at processing time,
creates an AOI-bounded image for each acquisition, and runs the standard
DeadwoodAI pipeline independently for every date.

### Discover acquisitions without processing

``` bash
deadwoodai timeseries \
    --source naip \
    --aoi-path /path/to/study_area.gpkg \
    --year-min 2010 \
    --year-max 2025 \
    --output /path/to/naip_timeseries \
    --list-only
```

This writes:

``` text
naip_timeseries/timeseries_manifest.json
```

Review the catalog/manifest before a large processing run.

### Run the complete NAIP temporal workflow

``` bash
deadwoodai timeseries \
    --source naip \
    --aoi-path /path/to/study_area.gpkg \
    --year-min 2010 \
    --year-max 2025 \
    --output /path/to/naip_timeseries \
    --device auto
```

Different dates within the same year remain separate acquisitions.
Multiple NAIP source tiles from the **same acquisition** may be
mosaicked spatially to cover the AOI.

The workflow preserves native acquisition resolution rather than
resampling every date to a common GSD before SAM processing. GSD is
recorded in the temporal summaries and should be considered when
comparing detection metrics across dates.

## Outputs

### Single-image project

A normal `predict` run produces:

``` text
results/
  segmentation/
    sam_candidates.gpkg
  deadwood/
    raw_metrics_cleaned.shp
    logs_only.shp
    logs_merged.shp
    logs_merged_straightened.shp
    logs_centerlines.shp
  analysis/
    distributions/
      summary_stats.csv
      freq_tables_all_metrics.csv
      hist_*.png
      compare_*.png
    cwd_indicators/
      ... CSV and figure products ...
  processing_manifest.json
```

### Temporal project

A temporal project uses one independent processing directory per
acquisition:

``` text
temporal_results/
  timeseries_manifest.json
  acquisitions/
    <acquisition_id>/
      imagery/
        input.tif
      processing/
        segmentation/
        deadwood/
        analysis/
        processing_manifest.json
      .complete.json
  timeseries/
    acquisition_summary.csv
    cwd_summary_timeseries.csv
    figures/
```

`acquisition_summary.csv` contains one summary row per acquisition.
`cwd_summary_timeseries.csv` preserves the CWD summaries in long form
across acquisitions.

## Reference scientific profiles

### SAM profile: `deadwoodai-sam1-v1`

The validated v0.1.2 reference profile uses:

  Parameter                      Reference value
  ---------------------------- -----------------
  Backend                            SAM 1 ViT-H
  Tile size                              1024 px
  Tile overlap                            256 px
  Points per side                             32
  Reference points per batch                  64
  Predicted IoU threshold                   0.65
  Stability threshold                       0.75
  Box NMS threshold                         0.90
  Minimum mask region area                 40 px
  Percentile clip                          1-99%
  Gamma                                      1.2
  Per-channel preprocessing              enabled
  CLAHE                                  enabled
  CLAHE clip limit                           2.0
  CLAHE tile grid                              8
  Unsharp mask                          disabled

`points_per_batch` is an execution/performance control. When the user
does not explicitly supply it, DeadwoodAI applies a hardware-aware
runtime policy. This does not change the reference prompt grid
(`points_per_side`).

### Post-processing profile: `deadwoodai-post-v1`

  Parameter                       Reference value
  ----------------------------- -----------------
  Rectangle fill minimum                     0.92
  Tile-box maximum elongation                 1.6
  Tile-box minimum area                   10.0 m²
  Maximum candidate area                 500.0 m²
  Maximum candidate width                   8.0 m
  Maximum candidate length                 50.0 m
  Minimum log area                         0.5 m²
  Minimum log length                        1.0 m
  Maximum log width                         2.5 m
  Minimum length/width ratio                  6.0
  Minimum elongation                          6.0
  Maximum compactness                        0.30
  Overlap merge ratio                        0.70

These thresholds are part of the reference workflow and should be
reported when altered for a study.

## GPU and performance behavior

`--device auto` is the recommended setting. DeadwoodAI uses CUDA when
PyTorch reports a usable GPU and otherwise falls back to CPU.

The SAM prompt decoder batch is selected automatically from available
GPU memory unless the user supplies an explicit value. The current
policy uses progressively larger batches as VRAM increases, with 64 as
the workstation/reference value for GPUs with at least 16 GiB VRAM.

An explicit override is available:

``` bash
deadwoodai predict --input image.tif --output results --device cuda --points_per_batch 64
```

or for SAM-only execution:

``` bash
deadwoodai sam --in_tif image.tif --out_gpkg candidates.gpkg --device cuda --points_per_batch 64
```

Increasing `points_per_batch` does **not** intentionally change the SAM
prompt density, but it can increase VRAM use and is not guaranteed to
improve throughput. Benchmark performance on representative imagery
before changing it.

Changing the SAM model, `points_per_side`, tile size, overlap,
segmentation thresholds, preprocessing, or post-processing thresholds
changes the scientific configuration and should be treated as a new
experimental configuration rather than a pure speed optimization.

## Reproducibility

For publication-quality processing, retain the generated
`processing_manifest.json` and report at least:

-   DeadwoodAI version.
-   SAM profile and any overrides.
-   Post-processing profile and any overrides.
-   SAM checkpoint/model and verification information.
-   Input imagery source and acquisition date.
-   Ground sampling distance (GSD).
-   CRS.
-   CPU/GPU device used for processing.
-   Any preprocessing or parameter changes.
-   Any manual editing or validation performed after DeadwoodAI.

Temporal projects should additionally retain `timeseries_manifest.json`,
because it records the acquisition structure used for the analysis.

### Validated workflow examples

The v0.1.2 hardening process has included real georeferenced imagery
tests for both local high-resolution imagery and NAIP imagery. These
runs establish software/workflow execution; they are **not accuracy
benchmarks** and should not be interpreted as ecological validation
statistics.

## Scientific interpretation and limitations

DeadwoodAI is a research workflow, not a guarantee that every retained
geometry is deadwood or that every log present in an image will be
detected.

Important considerations include:

-   SAM is used as a candidate/proposal generator; the final deadwood
    products depend on geometric post-processing.
-   Detectability depends on GSD, canopy occlusion, illumination,
    shadows, background contrast, object size, forest structure, image
    quality, and acquisition geometry.
-   Comparisons among acquisitions with different GSDs can reflect
    changes in detectability as well as real landscape change.
-   Native imagery resolution is retained for detection; temporal users
    should therefore report GSD and consider resolution sensitivity when
    interpreting trends.
-   Apparent appearance or disappearance of an object between dates
    should not automatically be interpreted as recruitment, mortality,
    movement, or decomposition without independent evidence.
-   The CWD `volume_proxy_m3` quantity is a **cylindrical geometric
    proxy** derived from estimated log dimensions. It is not a
    calibrated biomass, fuel-mass, or true wood-volume estimate unless
    independently calibrated for the study.
-   Reference thresholds may require validation before application to
    substantially different sensors, ecosystems, image resolutions, or
    study objectives.

## Troubleshooting

Start with:

``` bash
deadwoodai doctor
```

If processing does not start, check that the input is a readable
**georeferenced RGB GeoTIFF**, the SAM import passes, and the managed
model is verified.

### Model not found or not verified

``` bash
deadwoodai sam-model status
deadwoodai sam-model download
deadwoodai sam-model verify
```

### CUDA is not available

DeadwoodAI can run on CPU, but SAM ViT-H will be substantially slower.
If a CUDA-capable NVIDIA GPU is expected, use `deadwoodai doctor` to
confirm whether PyTorch can see it. GPU/CUDA driver installation is
machine-specific and is not bundled with DeadwoodAI.

### GPU memory problems

Use the default automatic batching first. If necessary, force CPU
execution:

``` bash
deadwoodai predict --input orthomosaic.tif --output results --device cpu
```

Advanced users can explicitly change `--points_per_batch`, but this is a
performance control rather than a scientific prompt-density parameter.

### Existing SAM candidates

Do not rerun SAM when valid candidate polygons already exist. Run the
post-processing stage directly:

``` bash
deadwoodai post --in sam_candidates.gpkg --out_dir deadwood --straighten
```

### Re-running analysis

A normal `predict` run already performs analysis. The standalone
analysis modules documented above are intended for regenerating or
independently examining analysis products from existing post-processing
results.

### Scientific validation

A successful software run is not an accuracy guarantee. Detection can
vary with GSD, canopy occlusion, illumination, shadows, background
contrast, object dimensions, forest structure, image quality, and
acquisition geometry. Validate outputs against suitable reference data
before ecological inference.

------------------------------------------------------------------------

## Development and testing

Install development dependencies:

``` bash
python -m pip install -e ".[dev]"
```

Run the test suite:

``` bash
python -m pytest -q
```

Additional project files include:

-   `CONTRIBUTING.md` --- contribution and scientific-change guidance.
-   `SECURITY.md` --- vulnerability reporting.
-   `THIRD_PARTY_NOTICES.md` --- important upstream software/model
    notices.
-   `RELEASE_CHECKLIST.md` --- release gates.
-   `.github/workflows/ci.yml` --- automated compilation, testing, CLI,
    and package checks.

## Migration to another workstation

A Git clone alone is not a complete DeadwoodAI migration because the SAM
checkpoint is intentionally stored outside the repository and the
Python/CUDA environment is machine-dependent.

Before retiring or leaving the source workstation, activate the
validated environment and run:

``` powershell
conda activate deadwoodai
cd "C:\path\to\DeadwoodAI"
powershell -ExecutionPolicy Bypass `
    -File ".\scripts\export_migration.ps1" `
    -Destination "D:\DeadwoodAI_MIGRATION"
```

The migration workflow is designed to preserve the repository, Git
history/state, verified SAM model, environment specifications,
diagnostics, checksums, and restoration instructions. Research imagery
and processing results should be backed up separately.

The NVIDIA display/CUDA driver is a machine-level prerequisite and is
not bundled. After restoration, run:

``` bash
deadwoodai doctor
```

and verify the model again:

``` bash
deadwoodai sam-model verify
```

See `migration/RESTORE_ON_NEW_COMPUTER.md` for the restoration
procedure.

Before creating the final publication/migration bundle, run the
repository release checker:

``` powershell
powershell -ExecutionPolicy Bypass -File ".\scripts\release_check.ps1" -Build
```

## Citation

Software citation metadata are provided in `CITATION.cff`.

If DeadwoodAI contributes to a publication, cite the software
release/version used in the analysis and, when available, the associated
methodological publication. The release DOI and manuscript citation
should be added to the citation metadata when they become available.

## License

DeadwoodAI is licensed under the **GNU Affero General Public License
v3.0 only (AGPL-3.0-only)**.

Third-party packages, Segment Anything software, and pretrained model
checkpoints retain their respective upstream licenses and terms. See
`THIRD_PARTY_NOTICES.md`.

------------------------------------------------------------------------

## Quick reference

``` bash
# Check installation
deadwoodai doctor

# Install/verify SAM model
deadwoodai sam-model download
deadwoodai sam-model verify

# Complete single-image workflow
deadwoodai predict --input orthomosaic.tif --output results --device auto

# SAM only
deadwoodai sam --in_tif orthomosaic.tif --out_gpkg sam_candidates.gpkg

# Post-processing only
deadwoodai post --in sam_candidates.gpkg --out_dir deadwood --straighten

# Local temporal workflow
deadwoodai timeseries --input-folder temporal_imagery --output temporal_results --device auto

# Discover NAIP temporal acquisitions
deadwoodai timeseries --source naip --aoi-path study_area.gpkg --year-min 2010 --year-max 2025 --output naip_timeseries --list-only

# Complete NAIP temporal workflow
deadwoodai timeseries --source naip --aoi-path study_area.gpkg --year-min 2010 --year-max 2025 --output naip_timeseries --device auto
```
