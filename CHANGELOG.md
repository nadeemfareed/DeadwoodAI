# Changelog

## Unreleased

## 0.3.2 - 2026-12-23

- Added workflow product sets for SAM, U-Net scores, U-Net pools/logs, and combined logs.
- Added a product glossary, output paths, and PowerShell examples to the README.
- Added per-stage and total elapsed wall-clock timing to new workflow manifests.

## 0.3.1 - 2026-12-11

- Added a CNN-specific conservative GIS profile so irregular and fragmented CWD candidates are not eliminated by the legacy strict shape gate; SAM label selection keeps its existing profile.
- Preserved raw CNN polygons and added per-polygon wood-probability summaries plus identifiable RGB proxy fields to the candidate GeoPackage.
- Added an optional object-level mean wood-probability gate for CNN and combined GIS-refinement inputs; raw CNN and combined candidates remain available.
- Corrected optional RGB evidence handling so unidentified multiband imagery is not guessed to be RGB.

## 0.3.0 - 2026-12-09

- Replaced the manual scene-manifest path in the primary local workflow with one command for SAM labeling, same-image U-Net training, full-image inference, and CWD products.
- Added saved SAM-derived training-label rasters, raw combined SAM/CNN candidates, refined polygons, centerlines, and deadwood/CWD reports.
- Added pseudo-only training mode without validation metrics and recorded the no-independent-validation policy in model metadata.
- Added reproducible training-tile limits and refreshed the README, project title, and citation metadata.
- Removed exploratory CNN-prompted SAM, learned super-resolution, and alternate illumination-preprocessing paths from the public command surface.
- Removed machine-specific migration-bundle scripts and generated figures from the public source tree.

## 0.2.0 - 2026-12-08

- Added optional supervised U-Net training, tiled inference, and label preparation.
- Added independent point, mask, object, and centerline assessment tools.
- Added junction-aware polygon refinement and unsplit area/volume-proxy summaries.
- Added real-data README examples and CNN architecture documentation.
- Made NAIP/STAC dependencies optional at import time and clarified installation extras.
- Removed experimental image-boundary refinements that were not reliable across inputs.
- Condensed the README to the core reproduction steps and updated the project license to GPL-3.0-only.
- Simplified the Conda bootstrap and documented CPU/CUDA installation choices.

## 0.1.2 - 2026-10-07

- Hardened Windows installation by using the pip-managed headless OpenCV runtime.
- Renamed SAM checkpoint management CLI from `model` to `sam-model`.
- Added SHA-256 verification before managed SAM checkpoints are installed or automatically used.
- Added safe replacement of invalid managed SAM checkpoints.
- Preserved automatic acquisition of the validated SAM ViT-H reference checkpoint.
- Retained `deadwoodai-sam1-v1` as the validated reference segmentation profile.


## 0.1.0 - release candidate

- Added managed and SHA-256-verified SAM checkpoints.
- Established `deadwoodai-sam1-v1` reference segmentation profile.
- Established `deadwoodai-post-v1` reference log-selection profile.
- Added complete local GeoTIFF `deadwoodai predict` workflow.
- Integrated log refinement, centerlines, distributions, and CWD indicators into the mapping workflow.
- Added processing manifest for run provenance.
- Pinned NumPy/OpenCV compatibility for the validated SAM1/PyTorch runtime.
- Fixed CWD centerline metrics result unpacking.
