# DeadwoodAI

![DeadwoodAI banner](docs/images/deadwoodai_github_banner.png)

[![CI](https://github.com/nadeemfareed/DeadwoodAI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nadeemfareed/DeadwoodAI/actions/workflows/ci.yml)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-2E6B57?logo=gnu&logoColor=white)](LICENSE)

Map candidate downed wood from your own georeferenced aerial imagery using SAM, U-Net and GIS.

## Products

| Product set | What you get | Main files |
| --- | --- | --- |
| `sam` | SAM candidates, selected log polygons and centerlines | `sam/segmentation/`, `sam/deadwood/` |
| `scores` | SAM products plus U-Net wood scores and low/medium/high classes | `cnn/wood_probability.tif`, `cnn/score_classes/` |
| `unet` | Scores plus U-Net pools, screened logs and centerlines | `cnn/unet_products_t050/` |
| `combined` | U-Net products plus consolidated SAM–U-Net logs and reports | `outputs/combined_logs_t050/`, `outputs/refined/`, `reports/` |
| `all` | Complete workflow, including separate CNN GIS refinement and raw candidates | All folders above, plus `cnn/refined/` and `outputs/raw/` |

Every run saves `rgb.tif` and `workflow_manifest.json`. U-Net runs use SAM-derived training labels. Scores are uncalibrated. Pools contain connected pixels with scores greater than 0.50, and logs are the geometrically screened subset.

## Install

Create the environment from the repository root.

```powershell
git clone https://github.com/nadeemfareed/DeadwoodAI.git
cd DeadwoodAI
conda env create -f environment/deadwoodai.yml
conda activate deadwoodai
```

Choose one PyTorch build.

```powershell
# CPU
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

```powershell
# NVIDIA CUDA 12.1
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple
```

```powershell
python -m pip install "git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf"
python -m pip install -e ".[cnn,refinement]"
deadwoodai sam-model download
deadwoodai doctor
```

## Run

Use a north-up, square-pixel, 8-bit RGB GeoTIFF in a projected CRS with metre units. Choose a new or empty output directory.

```powershell
deadwoodai workflow `
    --input "path\to\orthomosaic_rgb.tif" `
    --output "results\site_unet" `
    --product-set unet
```

Change `unet` to `sam`, `scores`, `combined` or `all` as needed. The default is `all`.

```powershell
deadwoodai workflow --help
deadwoodai workflow --input "path\to\orthomosaic_rgb.tif" --output "results\site_compare" --compare-label-schemes
```

## Workflow

![DeadwoodAI workflow](docs/images/deadwoodai_workflow.png)

## Examples

![Lubrecht RGB and U-Net wood score](docs/images/site_examples/Lubrecht_RGB.png)

![6b3 RGB and U-Net wood score](docs/images/site_examples/6b3.png)

![Franza RGB and U-Net wood score](docs/images/site_examples/Franza.png)

[Image credits](docs/site_examples.md) · [Workflow details](docs/full_workflow.md) · [QGIS plugin](qgis_plugin/README.md) · [License](LICENSE) · [Citation](CITATION.cff)
