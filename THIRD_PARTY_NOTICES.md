# Third-Party Software and Models

DeadwoodAI is distributed under AGPL-3.0-only. It depends on third-party software with its own licenses and terms. Users and redistributors are responsible for complying with those terms.

## Segment Anything

DeadwoodAI can use Meta AI's Segment Anything (SAM) software and pretrained SAM checkpoints. SAM is not bundled in this repository. DeadwoodAI's model manager downloads supported checkpoints from Meta's public model-hosting endpoint and verifies the validated ViT-H checkpoint by SHA-256.

Project: Segment Anything (`facebookresearch/segment-anything`). Consult the upstream repository for its current license, model terms, citation, and notices.

## PyTorch and geospatial dependencies

DeadwoodAI also relies on PyTorch/TorchVision and open-source geospatial/scientific Python packages including Rasterio, GeoPandas, Shapely, Fiona, PyProj, GDAL-related components, NumPy, SciPy, pandas, OpenCV, Matplotlib, and related dependencies. Their licenses remain their own.

This notice is informational and does not replace the license files or notices distributed by those projects.
