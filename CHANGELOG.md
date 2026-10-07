# Changelog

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
- Integrated log refinement, centerlines, distributions, and CWD indicators into the publication workflow.
- Added processing manifest for run provenance.
- Pinned NumPy/OpenCV compatibility for the validated SAM1/PyTorch runtime.
- Fixed CWD centerline metrics result unpacking.
