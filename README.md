# DeadwoodAI

**DeadwoodAI** is an open-source geospatial workflow for detecting and characterizing downed woody material from georeferenced aerial imagery. Its reference path uses the Segment Anything Model (SAM) to generate candidate masks, then applies GIS geometry filtering and refinement. An optional supervised U-Net path learns pixel-wise wood probabilities from SAM-derived pseudo-labels or reviewed annotations. Products include candidate polygons, centerlines, and coarse woody debris (CWD) summaries.

DeadwoodAI supports both **single-image processing** and **multi-temporal analysis**. Imagery can be supplied locally (for example, UAS orthomosaics) or discovered from the **USDA NAIP** archive through Microsoft Planetary Computer STAC services.

> **Research software:** The validated reference segmentation backend is **SAM 1 ViT-H**. Outputs should be scientifically assessed for the imagery type, spatial resolution, forest structure, and study objective before ecological interpretation.

## Contents

- [Quick start](#quick-start)
- [Workflow](#workflow)
- [Which command should I use?](#which-command-should-i-use)
- [Real-data example](#real-data-example)
- [Key capabilities](#key-capabilities)
- [Requirements](#requirements)
- [Installation](#installation)
- [Model setup](#model-setup)
- [Check the installation](#check-the-installation)
- [1. Complete processing of a single image](#1-complete-processing-of-a-single-image)
- [2. SAM segmentation only](#2-sam-segmentation-only)
- [3. Post-processing only](#3-post-processing-only)
- [4. Analysis](#4-analysis)
- [5. Local multi-temporal imagery](#5-local-multi-temporal-imagery)
- [6. NAIP imagery acquisition](#6-naip-imagery-acquisition)
- [7. NAIP multi-temporal analysis](#7-naip-multi-temporal-analysis)
- [Outputs](#outputs)
- [Reference scientific profiles](#reference-scientific-profiles)
- [GPU and performance behavior](#gpu-and-performance-behavior)
- [Reproducibility](#reproducibility)
- [Scientific interpretation and limitations](#scientific-interpretation-and-limitations)
- [Troubleshooting](#troubleshooting)
- [Development and testing](#development-and-testing)
- [Migration to another workstation](#migration-to-another-workstation)
- [Optional U-Net learning](#optional-u-net-learning)
- [Unsplit supervised wood, area and tapered-volume grids](#unsplit-supervised-wood-area-and-tapered-volume-grids)
- [Independent visual assessment and polygon counts](#independent-visual-assessment-and-polygon-counts)
- [Citation](#citation)
- [License](#license)
- [Quick reference](#quick-reference)

---

## Quick start

After installing DeadwoodAI, PyTorch, and Segment Anything as described below, download and verify the managed SAM model, check the environment, then run the end-to-end workflow on a georeferenced RGB GeoTIFF:

```bash
deadwoodai sam-model download
deadwoodai sam-model verify
deadwoodai doctor
deadwoodai predict --input orthomosaic.tif --output results --device auto
```

The optional supervised U-Net workflow is available separately through `deadwoodai cnn`; see [Optional U-Net learning](#optional-u-net-learning).

## Workflow

![Generalized DeadwoodAI workflow from imagery and SAM candidates through CNN learning and GIS products](docs/images/deadwoodai_workflow.png)

*Figure 1. Generalized DeadwoodAI workflow. The CNN stage is an optional supervised extension to the SAM-based candidate workflow.*

Vector source: [deadwoodai_workflow.svg](docs/images/deadwoodai_workflow.svg).

1. **(a) SAM-assisted log candidates.** Start with a georeferenced high-resolution orthomosaic. Tiled SAM inference generates object masks; GIS polygonization and log-shape screening retain elongated wood candidates. The selected polygons can be mapped directly or used as provisional training labels.
2. **(b) CNN pixel segmentation.** Pair image tiles with SAM-derived masks (or reviewed annotations) to train the compact U-Net. Tiled inference produces a georeferenced wood-probability raster across the image.
3. **(c) GIS refinement and products.** Vectorize the probability raster, then apply the configured geometry workflow: junction splitting where requested, overlap and artifact repair, log-shape screening, merging or straightening, and centerline extraction. Outputs can include log polygons, centerlines, summaries, and optional area or volume-proxy grids.

The SAM workflow is the reference segmentation path. The U-Net and CNN-specific geometry steps are documented as optional or experimental; their output quality depends on the image, labels, and settings. Since CNN training can use SAM-derived pseudo-labels, agreement between SAM and CNN is not independent accuracy validation. See [single-image processing](#1-complete-processing-of-a-single-image), [post-processing](#3-post-processing-only), and [optional U-Net learning](#optional-u-net-learning) for commands and details.

## Which command should I use?

| Goal | Command |
|---|---|
| Process one local RGB GeoTIFF end to end | `deadwoodai predict` |
| Generate SAM candidate polygons only | `deadwoodai sam` |
| Refine an existing candidate vector layer | `deadwoodai post` |
| Train or run the optional U-Net | `deadwoodai cnn` |
| Process repeated local acquisitions | `deadwoodai timeseries` |
| Discover or download NAIP imagery | `deadwoodai acquire-naip` |
| Run the NAIP acquisition-to-mapping workflow | `deadwoodai workflow` |
| Check software, GPU, and model readiness | `deadwoodai doctor` |

## Real-data example

![Three real UAV scenes shown through matched 10 m processing windows: RGB input, SAM-selected polygons, CNN wood probability, and GIS-refined polygons with centerlines](docs/images/real_uav_processing_stages_10m.png)

*Figure 2. Real-data examples from three study sites. Each row shows the same 10 m × 10 m map extent at four processing stages. The window in each scene is selected from the densest final CNN-polygon area; it is an illustrative processing example, not a validation sample. The CNN labels are SAM-derived pseudo-labels, so agreement between SAM and CNN is not independent accuracy validation.*

The source imagery and processed rasters/vectors are stored outside this repository. To regenerate the figure, set `$DATA_ROOT` to the local `Harmonized_Deadwood_Study` directory. The script chooses a full 10 m square window with the greatest density of final CNN polygon representatives for each scene; all four panels in a row use that exact map extent.

```powershell
$DATA_ROOT = "D:\path\to\Harmonized_Deadwood_Study"
python .\scripts\make_readme_example_figure.py `
  --data-root "$DATA_ROOT" `
  --scenes 5cd TH_A Lubrecht_RGB `
  --window-size-m 10 `
  --output .\docs\images\real_uav_processing_stages_10m.png
```

For temporal imagery, the same processing chain is applied independently to each acquisition and the resulting metrics are assembled into temporal tables and figures.

## Key capabilities

DeadwoodAI currently provides:

- SAM-based candidate segmentation from georeferenced RGB GeoTIFF imagery.
- Versioned reference SAM and post-processing profiles.
- Automatic CPU/CUDA selection and hardware-aware SAM prompt batching.
- Geometry-based extraction of elongated downed-log candidates.
- Removal of tile-like segmentation artifacts and implausibly large blobs.
- Overlap merging, polygon straightening, and log centerline generation.
- Summary statistics, frequency distributions, geometry plots, and CWD indicators.
- Batch SAM processing for folders of GeoTIFFs.
- Optional U-Net training and tiled wood-probability inference from SAM-derived or reviewed labels.
- Junction-aware candidate processing, independent visual-assessment tools, and optional area and volume-proxy grids.
- Local multi-temporal processing from folders or explicit JSON manifests.
- NAIP discovery and AOI-bounded remote Cloud-Optimized GeoTIFF reads.
- Preservation of distinct acquisition dates rather than collapsing all imagery from a year into one observation.
- Resume support for temporal projects through per-acquisition completion markers.
- Managed SAM checkpoint download, verification, export, and import.
- Processing manifests for reproducibility.

## Requirements

DeadwoodAI supports Python **3.10, 3.11, and 3.12**. The supplied reference Conda environment uses Python 3.10.

Core requirements include NumPy, pandas, SciPy, OpenCV, Rasterio, GeoPandas, Shapely, Fiona, PyProj, Matplotlib, and related geospatial/scientific packages. PyTorch and SAM are installed separately because the correct PyTorch build depends on the operating system and GPU/CUDA configuration.

A CUDA-capable NVIDIA GPU is strongly recommended for SAM ViT-H. CPU execution is supported but substantially slower.

## Installation

### Recommended Conda installation

Create a dedicated environment:

```bash
conda create -n deadwoodai python=3.10 pip -y
conda activate deadwoodai
python -m pip install --upgrade pip
```

Install the appropriate PyTorch and TorchVision build for the computer. For the CUDA 12.1 environment used during development and validation:

```bash
python -m pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
```

Install Meta's Segment Anything package:

```bash
python -m pip install "git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf"
```

For the optional supervised CNN tools, install a platform-compatible PyTorch
build and then the CNN extra:

```bash
python -m pip install -e ".[cnn]"
```

Clone DeadwoodAI and install it:

```bash
git clone https://github.com/nadeemfareed/DeadwoodAI.git
cd DeadwoodAI
python -m pip install -e .
```

For NAIP/STAC acquisition support:

```bash
python -m pip install -e ".[naip]"
```

For the optional PDF CWD report:

```bash
python -m pip install -e ".[report]"
```

For development/testing dependencies:

```bash
python -m pip install -e ".[dev]"
```

The repository also contains `environment/deadwoodai.yml`, which records the reference reproducibility environment. It is intentionally more complete than the minimum user installation.

### Windows PowerShell

The same commands can be run from Anaconda PowerShell Prompt or PowerShell after Conda initialization:

```powershell
conda activate deadwoodai
cd "C:\path\to\DeadwoodAI"
python -m pip install -e .
```

## Model setup

The validated backend is **SAM 1 ViT-H**. The checkpoint is not committed to the Git repository.

Download the managed reference checkpoint:

```bash
deadwoodai sam-model download
```

Verify its checksum:

```bash
deadwoodai sam-model verify
```

Inspect its status and location:

```bash
deadwoodai sam-model status
deadwoodai sam-model path
```

On Windows, managed checkpoints are normally stored under `%LOCALAPPDATA%\DeadwoodAI\models`. On other platforms the default is `~/.cache/deadwoodai/models`. Set `DEADWOODAI_MODEL_DIR` to use another model directory.

The reference ViT-H checkpoint is verified by SHA-256 before it is treated as the validated model.

## Check the installation

Run:

```bash
deadwoodai doctor
```

This reports the DeadwoodAI and Python versions, core geospatial packages, PyTorch, CUDA availability, GPU name, SAM import status, and model verification status.

A GPU installation should report `CUDA: True` before production GPU processing.

---

## 1. Complete processing of a single image

For an existing georeferenced RGB orthomosaic or aerial GeoTIFF, `predict` is the recommended end-to-end command:

```bash
deadwoodai predict --input /path/to/orthomosaic.tif --output /path/to/results --device auto
```

Windows PowerShell example:

```powershell
deadwoodai predict `
    --input "D:\imagery\orthomosaic.tif" `
    --output "D:\results\DeadwoodAI_output" `
    --device auto
```

The command performs:

```text
input GeoTIFF
  -> SAM segmentation
  -> candidate polygons
  -> geometric deadwood post-processing
  -> overlap merging
  -> straightening
  -> centerlines
  -> statistical distributions
  -> CWD indicators
  -> processing_manifest.json
```

Analysis is enabled by default. To run segmentation and post-processing without the analysis stage:

```bash
deadwoodai predict --input orthomosaic.tif --output results --no_analysis
```

`--device auto` selects CUDA when available and otherwise uses the CPU.

### Optional linear contrast enhancement

For low-contrast RGB imagery with faint, elongated features, use
`deadwoodai predict --input orthomosaic.tif --output results-linear --preprocess-mode linear-contrast`.
This mode replaces the standard tile contrast preprocessing with a bounded
multiscale luminance adjustment for bright and dark ridges. Used by itself it
preserves the source pixel grid. Use a separate output directory to compare
against the default run. Branches, shadows, and mosaic seams can also respond to
the filter, so check any additional detections against the source imagery.

### Optional SwinIR super-resolution

To test learned 2× RGB restoration before segmentation, use the upstream SwinIR
`models/network_swinir.py` and `002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth`.
Obtain both from the [official SwinIR repository](https://github.com/JingyunLiang/SwinIR)
and install the pinned SwinIR helper dependency with `python -m pip install -e ".[super-resolution]"`.
The command loads
the supplied Python architecture, so use a trusted local copy.

```bash
deadwoodai predict --input orthomosaic.tif --output results-swinir --device auto --swinir-weights 002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth --swinir-architecture network_swinir.py
```

The output includes `preprocessing/swinir_x2.tif` with the same footprint and
CRS and half the input pixel spacing. The manifest records model and architecture
checksums. The finer grid represents inferred RGB detail. Compare detections
with native and bicubic inputs and use independent labels to establish whether
restoration improves log detection.

## 2. SAM segmentation only

Run only the SAM candidate-generation stage:

```bash
deadwoodai sam --in_tif /path/to/input.tif --out_gpkg /path/to/sam_candidates.gpkg --device auto
```

The standard output layer is `sam_segments`.

The reference scientific profile supplies the default model, tiling, prompt grid, quality thresholds, and preprocessing settings. Most users should leave these defaults unchanged.

### Batch SAM processing

For a directory of GeoTIFFs:

```bash
deadwoodai sam-batch --in_dir /path/to/imagery --out_dir /path/to/segments
```

Use `--recursive` when GeoTIFFs are stored in nested folders. Use `--overwrite` only when existing outputs should be replaced.

## 3. Post-processing only

If SAM candidate polygons already exist, run the geometry-based deadwood extraction stage independently:

```bash
deadwoodai post --in /path/to/sam_candidates.gpkg --out_dir /path/to/deadwood --straighten
```

The reference post-processing workflow computes geometric descriptors, removes tile-box artifacts and implausibly large objects, selects elongated log candidates, merges strongly overlapping candidates, optionally straightens the accepted polygons, and creates centerlines.

Typical outputs are:

```text
deadwood/
  raw_metrics_cleaned.shp
  logs_only.shp
  logs_merged.shp
  logs_merged_straightened.shp
  logs_centerlines.shp
```

The numerical defaults are maintained in `deadwoodai/post/profiles.py` as the versioned profile `deadwoodai-post-v1`.

## 4. Analysis

For the normal workflow, **no additional analysis command is required**. `deadwoodai predict` automatically runs the distribution and CWD analysis after successful post-processing, and `deadwoodai timeseries` runs the same analysis for each acquisition unless `--no-analysis` is supplied.

### Distribution/statistical analysis from existing post-processing outputs

To regenerate the distribution products independently:

```bash
python -m deadwoodai.post.stats_and_viz \
    --out_dir /path/to/deadwood \
    --report_dir /path/to/analysis/distributions \
    --bins 40 \
    --compare
```

This produces summary statistics, frequency tables, histograms, and optional comparison plots.

### CWD indicators from existing post-processing outputs

```bash
python -m deadwoodai.post.cwd_indicators \
    --logs_merged /path/to/deadwood/logs_merged.shp \
    --logs_merged_straightened /path/to/deadwood/logs_merged_straightened.shp \
    --logs_centerlines /path/to/deadwood/logs_centerlines.shp \
    --out_dir /path/to/analysis/cwd_indicators
```

The CWD analysis produces per-feature and summary metrics, orientation and spatial-pattern products, grid-based continuity/patchiness indicators, figures, CSV files, and an optional PDF report when ReportLab is installed.

Use `--no_ripley` to skip Ripley K computation or `--no_pdf` to disable the PDF report.

---

## 5. Local multi-temporal imagery

DeadwoodAI can apply the same workflow independently to multiple acquisitions and then aggregate their outputs.

### Folder-based discovery

```bash
deadwoodai timeseries \
    --input-folder /path/to/temporal_imagery \
    --output /path/to/temporal_results \
    --device auto
```

Windows PowerShell:

```powershell
deadwoodai timeseries `
    --input-folder "D:\imagery\temporal" `
    --output "D:\results\DeadwoodAI_timeseries" `
    --device auto
```

DeadwoodAI looks for GeoTIFF imagery recursively. Dates encoded in parent-folder names or filenames are used to construct acquisitions. Supported date evidence includes full dates and years. Files without a recoverable temporal label are kept independent rather than being silently combined.

A practical directory layout is:

```text
temporal_imagery/
  2021-07-15/
    tile_01.tif
    tile_02.tif
  2022-07-18/
    orthomosaic.tif
  2023-08-02/
    orthomosaic.tif
```

Multiple images assigned to the same acquisition are mosaicked before processing.

### Explicit temporal manifest

For publication workflows, complex surveys, or ambiguous filenames, an explicit manifest is preferable:

```bash
deadwoodai timeseries \
    --manifest /path/to/timeseries_manifest.json \
    --output /path/to/temporal_results \
    --device auto
```

The working temporal manifest is copied/written into the project output and updated as processing proceeds.

### Resume behavior

Completed acquisitions receive a `.complete.json` marker. Re-running the temporal command resumes the project and skips completed acquisitions by default.

To force reprocessing:

```bash
deadwoodai timeseries --manifest timeseries_manifest.json --output results --no-resume
```

---

## 6. NAIP imagery acquisition

Install the NAIP optional dependencies first:

```bash
python -m pip install -e ".[naip]"
```

DeadwoodAI can query NAIP imagery using an AOI supplied as Shapefile, GeoPackage, KML/KMZ, CSV, or an EPSG:4326 bounding box.

### Inspect available imagery

```bash
deadwoodai acquire-naip \
    --aoi_path /path/to/study_area.gpkg \
    --year_min 2010 \
    --year_max 2025 \
    --list_only
```

### Download one preferred acquisition

```bash
deadwoodai acquire-naip \
    --aoi_path /path/to/study_area.gpkg \
    --acquire_root /path/to/acquired_imagery \
    --aoi_name study_area \
    --filename naip_clip.tif \
    --year_min 2018 \
    --year_max 2025 \
    --prefer best
```

A specific year and ground sampling distance can be requested with `--target_year` and `--target_gsd`.

DeadwoodAI performs AOI-bounded reads from remote NAIP Cloud-Optimized GeoTIFFs rather than downloading entire source tiles when only a small study area is required.

### Acquire -> SAM -> post-processing workflow

The `workflow` command provides the acquisition-oriented NAIP-to-deadwood path:

```bash
deadwoodai workflow \
    --aoi_path /path/to/study_area.gpkg \
    --acquire_root /path/to/project \
    --year_min 2018 \
    --year_max 2025 \
    --device auto
```

For an image that already exists locally, prefer `deadwoodai predict`.

---

## 7. NAIP multi-temporal analysis

The temporal NAIP workflow discovers **distinct acquisitions**, writes a temporal manifest, resolves the source STAC items at processing time, creates an AOI-bounded image for each acquisition, and runs the standard DeadwoodAI pipeline independently for every date.

### Discover acquisitions without processing

```bash
deadwoodai timeseries \
    --source naip \
    --aoi-path /path/to/study_area.gpkg \
    --year-min 2010 \
    --year-max 2025 \
    --output /path/to/naip_timeseries \
    --list-only
```

This writes:

```text
naip_timeseries/timeseries_manifest.json
```

Review the catalog/manifest before a large processing run.

### Run the complete NAIP temporal workflow

```bash
deadwoodai timeseries \
    --source naip \
    --aoi-path /path/to/study_area.gpkg \
    --year-min 2010 \
    --year-max 2025 \
    --output /path/to/naip_timeseries \
    --device auto
```

Different dates within the same year remain separate acquisitions. Multiple NAIP source tiles from the **same acquisition** may be mosaicked spatially to cover the AOI.

The workflow preserves native acquisition resolution rather than resampling every date to a common GSD before SAM processing. GSD is recorded in the temporal summaries and should be considered when comparing detection metrics across dates.

## Outputs

### Single-image project

A normal `predict` run produces:

```text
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

A temporal project uses one independent processing directory per acquisition:

```text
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

`acquisition_summary.csv` contains one summary row per acquisition. `cwd_summary_timeseries.csv` preserves the CWD summaries in long form across acquisitions.

## Reference scientific profiles

### SAM profile: `deadwoodai-sam1-v1`

The validated reference profile uses:

| Parameter | Reference value |
|---|---:|
| Backend | SAM 1 ViT-H |
| Tile size | 1024 px |
| Tile overlap | 256 px |
| Points per side | 32 |
| Reference points per batch | 64 |
| Predicted IoU threshold | 0.65 |
| Stability threshold | 0.75 |
| Box NMS threshold | 0.90 |
| Minimum mask region area | 40 px |
| Percentile clip | 1-99% |
| Gamma | 1.2 |
| Per-channel preprocessing | enabled |
| CLAHE | enabled |
| CLAHE clip limit | 2.0 |
| CLAHE tile grid | 8 |
| Unsharp mask | disabled |

`points_per_batch` is an execution/performance control. When the user does not explicitly supply it, DeadwoodAI applies a hardware-aware runtime policy. This does not change the reference prompt grid (`points_per_side`).

### Post-processing profile: `deadwoodai-post-v1`

| Parameter | Reference value |
|---|---:|
| Rectangle fill minimum | 0.92 |
| Tile-box maximum elongation | 1.6 |
| Tile-box minimum area | 10.0 m² |
| Maximum candidate area | 500.0 m² |
| Maximum candidate width | 8.0 m |
| Maximum candidate length | 50.0 m |
| Minimum log area | 0.5 m² |
| Minimum log length | 1.0 m |
| Maximum log width | 2.5 m |
| Minimum length/width ratio | 6.0 |
| Minimum elongation | 6.0 |
| Maximum compactness | 0.30 |
| Overlap merge ratio | 0.70 |

These thresholds are part of the reference workflow and should be reported when altered for a study.

## GPU and performance behavior

`--device auto` is the recommended setting. DeadwoodAI uses CUDA when PyTorch reports a usable GPU and otherwise falls back to CPU.

The SAM prompt decoder batch is selected automatically from available GPU memory unless the user supplies an explicit value. The current policy uses progressively larger batches as VRAM increases, with 64 as the workstation/reference value for GPUs with at least 16 GiB VRAM.

An explicit override is available:

```bash
deadwoodai predict --input image.tif --output results --device cuda --points_per_batch 64
```

or for SAM-only execution:

```bash
deadwoodai sam --in_tif image.tif --out_gpkg candidates.gpkg --device cuda --points_per_batch 64
```

Increasing `points_per_batch` does **not** intentionally change the SAM prompt density, but it can increase VRAM use and is not guaranteed to improve throughput. Benchmark performance on representative imagery before changing it.

Changing the SAM model, `points_per_side`, tile size, overlap, segmentation thresholds, preprocessing, or post-processing thresholds changes the scientific configuration and should be treated as a new experimental configuration rather than a pure speed optimization.

## Reproducibility

For publication-quality processing, retain the generated `processing_manifest.json` and report at least:

- DeadwoodAI version.
- SAM profile and any overrides.
- Post-processing profile and any overrides.
- SAM checkpoint/model and verification information.
- Input imagery source and acquisition date.
- Ground sampling distance (GSD).
- CRS.
- CPU/GPU device used for processing.
- Any preprocessing or parameter changes.
- Any manual editing or validation performed after DeadwoodAI.

Temporal projects should additionally retain `timeseries_manifest.json`, because it records the acquisition structure used for the analysis.

### Validated workflow examples

The reference workflow has been exercised with real georeferenced imagery and NAIP acquisitions. These runs establish software/workflow execution; they are **not accuracy benchmarks** and should not be interpreted as ecological validation statistics.

## Scientific interpretation and limitations

DeadwoodAI is a research workflow, not a guarantee that every retained geometry is deadwood or that every log present in an image will be detected.

Important considerations include:

- SAM is used as a candidate/proposal generator; the final deadwood products depend on geometric post-processing.
- Detectability depends on GSD, canopy occlusion, illumination, shadows, background contrast, object size, forest structure, image quality, and acquisition geometry.
- Comparisons among acquisitions with different GSDs can reflect changes in detectability as well as real landscape change.
- Native imagery resolution is retained for detection; temporal users should therefore report GSD and consider resolution sensitivity when interpreting trends.
- Apparent appearance or disappearance of an object between dates should not automatically be interpreted as recruitment, mortality, movement, or decomposition without independent evidence.
- The CWD `volume_proxy_m3` quantity is a **cylindrical geometric proxy** derived from estimated log dimensions. It is not a calibrated biomass, fuel-mass, or true wood-volume estimate unless independently calibrated for the study.
- Reference thresholds may require validation before application to substantially different sensors, ecosystems, image resolutions, or study objectives.

## Troubleshooting

Start with the diagnostic command:

```bash
deadwoodai doctor
```

If processing does not start, confirm that the input is a readable, georeferenced RGB GeoTIFF, that the Segment Anything import passes, and that the managed model is verified.

### Model not found or not verified

```bash
deadwoodai sam-model status
deadwoodai sam-model download
deadwoodai sam-model verify
```

### CUDA is unavailable or GPU memory is limited

CPU processing is supported, although SAM ViT-H is substantially slower. To force CPU execution:

```bash
deadwoodai predict --input orthomosaic.tif --output results --device cpu
```

The automatic prompt batching is the recommended starting point. Advanced users can adjust `--points_per_batch` as a performance setting.

### SAM candidates already exist

Skip segmentation and run post-processing on the existing candidate layer:

```bash
deadwoodai post --in sam_candidates.gpkg --out_dir deadwood --straighten
```

### Re-running analysis

A standard `predict` run already performs analysis. Standalone analysis commands are intended to regenerate or inspect products from existing post-processing outputs.

See [Scientific interpretation and limitations](#scientific-interpretation-and-limitations) for validation requirements. A successful software run does not establish mapping accuracy.

## Development and testing

Install development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Run the test suite:

```bash
python -m pytest -q
```

Additional project files include:

- `CONTRIBUTING.md` — contribution and scientific-change guidance.
- `SECURITY.md` — vulnerability reporting.
- `THIRD_PARTY_NOTICES.md` — important upstream software/model notices.
- `RELEASE_CHECKLIST.md` — release gates.
- `.github/workflows/ci.yml` — automated compilation, testing, CLI, and package checks.

## Migration to another workstation

A Git clone alone is not a complete DeadwoodAI migration because the SAM checkpoint is intentionally stored outside the repository and the Python/CUDA environment is machine-dependent.

Before retiring or leaving the source workstation, activate the validated environment and run:

```powershell
conda activate deadwoodai
cd "C:\path\to\DeadwoodAI"
powershell -ExecutionPolicy Bypass `
    -File ".\scripts\export_migration.ps1" `
    -Destination "D:\DeadwoodAI_MIGRATION"
```

The migration workflow is designed to preserve the repository, Git history/state, verified SAM model, environment specifications, diagnostics, checksums, and restoration instructions. Research imagery and processing results should be backed up separately.

The NVIDIA display/CUDA driver is a machine-level prerequisite and is not bundled. After restoration, run:

```bash
deadwoodai doctor
```

and verify the model again:

```bash
deadwoodai sam-model verify
```

See `migration/RESTORE_ON_NEW_COMPUTER.md` for the restoration procedure.

Before creating the final publication/migration bundle, run the repository release checker:

```powershell
powershell -ExecutionPolicy Bypass -File ".\scripts\release_check.ps1" -Build
```

## Optional U-Net learning

Install a CPU or CUDA build of PyTorch for your platform, or use the optional
`pip install -e ".[cnn]"` extra. The `cnn` commands train a compact three-level
U-Net from scratch and write georeferenced wood probabilities. CPU is the default.
This is an experimental supervised baseline whose accuracy requires independent validation.

![Implemented DeadwoodAI U-Net architecture, label supervision, and full-image inference](docs/images/deadwoodai_cnn_architecture.png)

*Figure 3. The implemented `WoodUNet` encoder–decoder uses three downsampling stages, a bottleneck, skip concatenations, and a 1 × 1 two-logit output followed by softmax. The displayed feature dimensions show the 128 × 128 study tile configuration. Training and inference tile sizes are configurable; the general CLI defaults are 256 pixels for training and a 256-pixel tile with a 32-pixel halo for prediction.*

Prepare a JSON source manifest with RGB uint8 GeoTIFFs and polygon annotations.
Paths resolve relative to the manifest. `positives` can use the accepted
`logs_merged.shp` masks before straightening. `background` contains reviewed
examples of vegetation, shadows, paths, pavement, soil, and other confusing objects.

```json
{
  "scenes": [
    {
      "scene_id": "site_a_native",
      "site_id": "site_a",
      "split": "train",
      "label_source": "pseudo",
      "image": "site_a/native.tif",
      "positives": "site_a/logs_merged.shp",
      "background": "site_a/reviewed_background.gpkg"
    },
    {
      "scene_id": "site_b_reviewed",
      "site_id": "site_b",
      "split": "validation",
      "label_source": "reviewed",
      "image": "site_b/native.tif",
      "positives": "site_b/reviewed_wood.gpkg",
      "background": "site_b/reviewed_background.gpkg"
    }
  ]
}
```

```powershell
deadwoodai cnn prepare --manifest annotations.json --output ./cnn_labels --inset-m 0.03
deadwoodai cnn train --dataset ./cnn_labels/dataset.json --output ./cnn_model --epochs 20 --device cpu
deadwoodai cnn predict --input ./data/orthomosaic.tif --checkpoint ./cnn_model/best_model.pt --output ./results/wood_probability.tif --device cpu
# Continue an interrupted run in its original output directory, extending the total epoch count.
deadwoodai cnn train --dataset ./cnn_labels/dataset.json --output ./cnn_model --epochs 40 --resume ./cnn_model/last_model.pt
```

Preparation contracts pseudo-label interiors in metres; the excluded boundary band,
unannotated pixels, contradictory overlaps, and NoData receive label 255 and are
ignored during training. Reviewed validation and test boundaries retain their
annotations. Background polygons can be omitted while preparing positive seeds
for review. Training requires both foreground and
reviewed background in the training and validation splits.

The loss uses class-balanced Generalized Cross Entropy, with `--loss-q 0.7` and
`--pseudo-weight 0.5`. `--loss-q 0` provides a cross-entropy comparison. These
settings reduce sensitivity to noisy provisional labels; systematic confusions
still require representative reviewed examples. Multiple treatments of a site
must share its split. Validation reports wood precision, recall, IoU, and F1 on
reviewed annotated pixels. Checkpoints and training metadata support resuming.
Prediction uses context halos and preserves the source CRS, transform, extent,
and NoData mask. Its float32 raster contains wood probability in [0, 1].

For an explicit within-site pilot, set `"split_strategy": "spatial"` and
`"split_buffer_m": 20` at the source manifest's top level. Keep the true site ID
for both splits and supply separate cropped images. Their extents must be disjoint
and separated by the specified buffer in a shared metre CRS. This tests spatial
transfer within the selected site; cross-site performance requires held-out sites.

Training scenes may specify `"background_weight": 0.5` to reduce the contribution
of provisional background annotations. Record their provenance in the source
manifest. Reviewed validation and test background uses full weight.

Sparse interior labels alone do not constrain object width: unlabelled exterior
pixels contribute no loss. For a boundary-supervision experiment, opt in to a
background band outside pseudo-labelled training polygons:

```bash
deadwoodai cnn prepare --manifest annotations.json --output ./cnn_boundary_labels --inset-m 0.03 --boundary-guard-m 0.07 --boundary-ring-m 0.4
```

The guard band stays unknown. The ring excludes every supplied positive polygon
and NoData; validation and test annotations are unchanged. Ring labels remain
provisional because a missed neighbouring log can occur outside the supplied
polygons. Check the ring against RGB and record its provenance. Use fully traced
held-out masks to measure boundary quality; sparse log-interior validation does
not measure whole-object precision or area accuracy.

To use SAM's own decoder for the final boundaries, prompt it with CNN candidate
boxes and an interior foreground point. This is a separate optional command; the broad CNN mask is not
passed as fixed foreground or used to clip the resulting mask:

```bash
deadwoodai cnn refine-sam --input ./data/orthomosaic.tif --probability ./results/wood_probability.tif --sam-checkpoint ./models/sam_vit_h_4b8939.pth --output ./results/cnn_prompted_sam --device cpu
```

The command assigns candidate boxes to containing RGB tiles and applies the
versioned SAM preprocessing, predicted-quality and stability settings. An interior
point is chosen by distance to the proposal edge, weighted by CNN probability.
Mask selection additionally checks elongation and width before choosing among
SAM's alternatives. These priors can reject genuine weak, short or curved logs;
keep original good SAM detections and review additions separately. The raw
SAM output is `sam_prompted_raw.gpkg`; `cnn_prompt_boxes.gpkg` and
`prompt_audit.csv` identify processed and unresolved proposals. Run the existing
post-processing stages on the raw SAM output for log selection, overlap handling,
straightening and centerlines. Predicted quality is a model score, not measured
precision. Completed tiles can be resumed with identical inputs/settings and
`--resume`. Neither refinement method is enabled in the default pipeline.

Connected CNN detections can be split into stem-like tracks before shape
selection, using the input raster's grid and a medial graph:

```bash
deadwoodai post --in cnn_candidates.gpkg --out_dir junction_post --reference-raster rgb.tif --split-junctions --straighten
```

This experimental CPU step follows the main direction through crossings, splits
other arms and sharp bends, then generalizes each resulting axis separately.
Junction chambers have exclusive ownership: the continuing trunk owns the central
area and other arms end at its boundary. Cross-sections are checked against the
actual polygon walls and local branch width to locate each entrance. A transverse
cap separates the chambers; no area is copied into both pieces. Axes guide the
cuts but are not themselves used as polygon boundaries.
It uses metre distances, so the same method can process UAV or aerial imagery
without treating a pixel as a fixed physical size. The raster and polygons must
share an unrotated square-pixel grid in a projected metre CRS.

The defaults allow a 25-degree departure from straight at junctions, split bends
of at least 35 degrees over a 0.5 m lookahead, and suppress medial endpoint spurs
shorter than 0.2 m. Adjust `--continuation-angle`, `--bend-angle`,
`--junction-lookahead-m`, and `--min-spur-m` for the imagery's resolution and
minimum target stem size. Spur suppression changes the axis graph, not the saved
foreground coverage. These settings are a starting point, not validated universal
thresholds. A crossing in a 2D image does not establish that two logs are one
physical object.

Inspect these outputs together:

| Output | Purpose |
|---|---|
| `cnn_original_candidates.shp` | Original polygon footprints. |
| `junction_parts.gpkg` / `.shp` | All split pieces, preserving their parent's union within numerical tolerance. |
| `junction_axes.gpkg` | Medial paths before generalization. |
| `junction_cuts.gpkg` / `.shp` | Shared boundaries at chamber entrances, separate from centerlines. |
| `generalized_candidates.shp` / `candidate_centerlines.shp` | Exact chamber footprints and their generalized axes, before strict shape selection. |
| `junction_audit.csv` | Parent IDs, junction/bend counts, unresolved cases, overlap checks and area conservation. |
| `part_selection.csv` / `unselected_parts.gpkg` | Shape-selection decisions and retained rejected pieces for review. |
| `logs_merged_straightened.shp` / `logs_centerlines.shp` | The separate strict shape-filtered subset. |

`split_src` links pieces to their input parent and `part_id` identifies each
piece. Within a parent, `track_id` associates fragments of the same continuing
track across an intervening chamber; it is not an independently verified log ID.
Crossing tracks cannot both occupy the same 2D polygon area, so a secondary track
may have multiple chambers and clipped line segments with the same track ID.
Chambers share edges but have no positive-area overlaps. Unresolved
regions stay in the polygon outputs even when no defensible centerline exists.
The splitter prefers short cuts between concave boundary corners at a branch
mouth, then tries a transverse section anchored at a single concave corner.
Each proposed cut must actually separate a departing chamber and must not cross
the continuing stem's medial path. Width estimates use the local neighborhood
of the junction rather than the entire stem. Terminal arms shorter than
`--min-arm-widths` local widths (default 1.5) are ignored in the topology guide;
their foreground remains in the polygon. This limits cuts caused by frayed ends
and raster boundary steps. Sharp bends use a width-aware lookahead, and nearby
peaks belonging to the same bend are suppressed. When no safe neck is found,
the connected footprint is retained and flagged `unresolved:no_safe_neck`.
Polygon fields `split_flag=review_neck` or `review_multi` identify unresolved
necks or substantial competing medial paths within one chamber; `review_window`
marks a raster-window limit. Such chambers are preserved and their centerline
`line_mode` stays `unresolved` rather than being forced into a straight fit.
Straight chords are used only when they remain inside the piece and closely
follow its medial path; genuine curves are retained. Polygon footprints stay
fixed during axis generalization so no gap opens along a shared neck.
Do not interpret candidate
piece counts as confirmed individual-log counts. Strict SAM-style shape gates
can still discard real CNN detections, so review the unfiltered candidate layers.
The default SAM pipeline remains unchanged when `--split-junctions` is omitted.

## Unsplit supervised wood, area and tapered-volume grids

Keep the supervised CNN footprints intact as the primary wood layer. Optional
polygon splitting is a separate export and is disabled by default in
`cnn quantify`. Joined or crossing footprints can contain several internal
stem axes without breaking the polygons.

```bash
deadwoodai cnn quantify --polygons cnn_candidates.gpkg \
  --reference-raster rgb.tif --coverage-reference cnn_mask.tif \
  --output unsplit_measurements

# Optionally use reviewed axes, calibrate diameters, and align to a real satellite grid.
deadwoodai cnn quantify --polygons cnn_candidates.gpkg \
  --reference-raster rgb.tif --stem-axes reviewed_axes.gpkg \
  --grid-reference landsat_30m.tif --diameter-scale 0.9 \
  --output calibrated_measurements
```

The diameter multiplier in the second example is illustrative; estimate it from
independent measurements. Reviewed axes require unique `stem_id` values,
one-based `source_id` values referring to input polygon row order, matching CRS,
and LineString geometries. A coverage raster's NoData mask marks unobserved
locations; do not set valid background cells to NoData.

The automatic guide traces collinear medial tracks and fits straight axes where
supported, retaining curved axes when needed. Perpendicular wall-to-wall slices
estimate diameters along each axis. Crossing-contaminated widths are excluded
and supported gaps are interpolated from clean parts. Adjacent diameter samples
are integrated as circular frusta:

`V = pi * length * (D1^2 + D1*D2 + D2^2) / 12`.

Constant diameter gives the cylinder formula `V = pi * D^2 * length / 4`.
This is geometric taper, not a measurement of biological decay. A connected
polygon is never treated automatically as one large bounding-box cylinder.
Axis identity, diameter accuracy, unresolved crossings, canopy occlusion, hollow
or flattened logs, and hidden stem portions require independent calibration.
These outputs are explicitly **volume proxies**, not validated true volume.

Outputs include unchanged `cnn_wood_unsplit.gpkg` / `.shp`, proposed and measured
stem axes, individual radial profiles, and 10 m / 30 m raster and CSV grids.
Projected wood area uses the polygon union to avoid double counting at overlaps.
Modeled volumes add separate stem hypotheses. Longitudinal tapered volumes are
integrated where their axes cross pixel borders; lateral cross-sectional spread
across pixel edges is approximated. Volume is conserved between the two grid
sizes within numerical tolerance. A supplied 30 m Landsat/HLS reference sets the
exact grid origin; otherwise the UTM-origin grids are provisional.

The main `cwd_volume_proxy_m3_*m.tif` masks cells containing an unmodeled detected
component. `cwd_volume_proxy_modeled_components_m3_*m.tif` retains partial modeled
contributions; `cwd_unmodeled_wood_area_m2_*m.tif` identifies missing volume support.
Wood area remains available independently. Unknown volume must not be converted
to confirmed zero CWD. Add `--split-junctions` only to create a separate optional
split-polygon set; it does not replace the primary unsplit layer.

## Independent visual assessment and polygon counts

`deadwoodai assess` prepares blind original-image reference windows, plots and
counts polygon features, and scores independently annotated points, masks,
objects or centerlines. It does not treat SAM outputs, CNN pseudo-labels or
super-resolution detail as ground truth. The default point-scoring mode requires
an explicit human confirmation and reviewer name; AI labels must be scored with
`--reference-mode ai` and remain provisional.

```bash
# Plot polygons on the original RGB, with zoom, IDs and counts by processing stage.
deadwoodai assess census --image original_rgb.tif --site site_a \
  --layer "SAM=sam_logs.gpkg" --layer "CNN chambers=cnn_chambers.gpkg" \
  --output polygon_census

# Prepare a reproducible, stratified point review pack.
deadwoodai assess prepare --manifest review_manifest.json --output blind_review \
  --per-stratum 20 --tile-m 10 --seed 20261119

# After reviewing original imagery and exporting human_reviews.json:
deadwoodai assess points --samples blind_review/sampling.csv \
  --predictions predictions.csv --reviews human_reviews.json --output point_metrics.json

# Full masks: 0=background, 1=wood, 255=unknown; prediction raster must share its grid.
deadwoodai assess masks --reference annotated_mask.tif --prediction wood_probability.tif \
  --boundary-tolerance-m 0.15 --output pixel_boundary_metrics.json

# Independently traced whole-log instances; one-to-one matching penalizes duplicates.
deadwoodai assess objects --reference reference_logs.gpkg --prediction predicted_logs.gpkg \
  --iou-threshold 0.5 --output object_metrics.json

# Independent reference centerlines inside a fully annotated footprint.
deadwoodai assess lines --reference reference_axes.gpkg --prediction predicted_axes.gpkg \
  --aoi annotated_windows.gpkg --tolerance-m 0.15 --output line_metrics.json
```

The review manifest has a `sites` array. Each entry requires `site`,
`original_rgb` (calibrated uint8 RGB) and `strata_raster` (0=neither prediction,
1=SAM-only, 2=CNN-only, 3=both; NoData excluded). Use absolute file paths and
the same projected metre CRS. Optional `site_role` values
`development_site` and `held_out_site` separate model development from the primary
evaluation. Points are sampled without replacement inside each site/stratum;
inverse inclusion probabilities and pixel areas supply design weights. Crop
overlap is permitted to avoid biasing sample inclusion by spacing. The unit is
the physical point inside the open crosshair, not an entire crop. Predictions
CSV columns are `sample_id,method,predicted`, where `predicted` is 0 or 1 and every
method covers every sampled point. The review form exports named human labels;
AI drafts use separate `ai_label`, `ai_confidence` and `ai_reason` columns.

Unknown, obscured and ambiguous targets are excluded and their weighted coverage
is reported. Metrics on a partly assessed domain are conditional estimates, not
validated whole-map accuracy. A small pilot should be expanded and adjudicated
before estimating confidence intervals or comparing methods for publication.
Independent references should use the original imagery and any separate field
evidence before exposing predictions or enhancement views. The assessment pack
creates unknown-only raster templates; these are not annotated masks.

Point/pixel metrics include TP, FP, FN, TN, precision, recall, specificity, F1,
IoU, balanced accuracy and MCC. Mask metrics also include boundary precision,
recall, F1 and symmetric 95th-percentile boundary distance with an explicit metre
tolerance. Unknown-mask margins are excluded from boundary matching. Object
matching uses maximum-cardinality one-to-one pairs above the selected IoU;
there is no natural object TN. Centerline metrics compare unioned lengths inside
the annotated AOI. Polygon census counts feature rows and reports MultiPolygon
parts separately; split chambers must be grouped into biological log instances
before interpreting their number as a log count.

## Citation

Software citation metadata are provided in `CITATION.cff`.

If DeadwoodAI contributes to a publication, cite the software release/version used in the analysis and, when available, the associated methodological publication. The release DOI and manuscript citation should be added to the citation metadata when they become available.

## License

DeadwoodAI is licensed under the **GNU Affero General Public License v3.0 only (AGPL-3.0-only)**.

Third-party packages, Segment Anything software, and pretrained model checkpoints retain their respective upstream licenses and terms. See `THIRD_PARTY_NOTICES.md`.

---

## Quick reference

```bash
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
