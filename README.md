# DeadwoodAI

![Illustrated UAV forest imagery with deadwood candidate and refined vector overlays](docs/images/deadwoodai_github_banner.png)

[![CI](https://github.com/nadeemfareed/DeadwoodAI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nadeemfareed/DeadwoodAI/actions/workflows/ci.yml)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-2E6B57?logo=gnu&logoColor=white)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/nadeemfareed/DeadwoodAI?style=flat)](https://github.com/nadeemfareed/DeadwoodAI/stargazers)

*The banner is illustrative; real study imagery and processing examples appear below.*

DeadwoodAI maps **downed deadwood** (coarse woody debris, such as fallen logs and branches) from georeferenced aerial imagery using tiled Segment Anything (SAM), a compact U-Net pixel classifier, and GIS geometry processing. It does not target standing dead trees (snags).

The public repository contains the software and example figures. It does **not** include the study orthomosaics, SAM-derived label layers, prepared training rasters, trained CNN checkpoints, or full-resolution processing outputs. Supply those data locally to reproduce the study runs.

## Reproduce the processing

### 1. Install the reference environment

The supplied Conda file creates a small Python 3.10 base environment. PyTorch is installed separately for the machine's hardware, and the pinned Segment Anything implementation and DeadwoodAI package are then installed into that environment.

~~~bash
git clone https://github.com/nadeemfareed/DeadwoodAI.git
cd DeadwoodAI
conda env create -f environment/deadwoodai.yml
conda activate deadwoodai
python -m pip install --upgrade pip
~~~

Choose **one** PyTorch build for your computer.

CUDA 12.1:

~~~bash
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple
~~~

CPU-only:

~~~bash
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
~~~

Then install the pinned SAM implementation and DeadwoodAI:

~~~bash
python -m pip install "git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf"
python -m pip install -e .
deadwoodai sam-model download
deadwoodai sam-model verify
deadwoodai doctor
~~~

The PyTorch commands install pinned builds for CUDA 12.1 or CPU-only Windows/Linux. The first SAM ViT-H download is several gigabytes. The model is stored outside the repository and checked against its SHA-256 digest.

### 2. Run SAM candidate mapping and GIS refinement

Use a georeferenced RGB orthomosaic in GeoTIFF format:

~~~bash
deadwoodai predict --input path/to/orthomosaic_rgb.tif --output results/sam_gis --device auto
~~~

The command applies the versioned profiles **deadwoodai-sam1-v1** and **deadwoodai-post-v1**. It writes a processing manifest, SAM candidate polygons, refined log polygons, straightened polygons, centerlines, and summary products under the output directory. The manifest records the software version and run settings.

The profile definitions are in [SAM profiles](deadwoodai/sam/profiles.py), [GIS profiles](deadwoodai/post/profiles.py), and [SAM configuration](configs/sam_amg.yaml). Change these only when intentionally running a different experiment, and retain the resulting manifest.

### 3. Prepare CNN training labels

The CNN uses three image channels and pixel labels on the exact same raster grid: background = 0, wood = 1, and unknown/ignored = 255. Inputs must be uint8 GeoTIFFs with at least three bands; labeled RGB color interpretations are used when present, otherwise the first three bands are read.

Create a JSON manifest with one entry per scene. Training entries may use SAM-derived positive polygons; validation entries must use independently reviewed annotations. Keep sites separate between splits unless a spatial split is explicitly designed and documented.

~~~json
{
  "scenes": [
    {
      "scene_id": "training_scene",
      "site_id": "training_site",
      "split": "train",
      "label_source": "pseudo",
      "image": "training_rgb.tif",
      "positives": "training_sam_logs.gpkg"
    },
    {
      "scene_id": "validation_scene",
      "site_id": "validation_site",
      "split": "validation",
      "label_source": "reviewed",
      "image": "validation_rgb.tif",
      "positives": "reviewed_wood.gpkg",
      "background": "reviewed_background.gpkg"
    }
  ]
}
~~~

Run label preparation from the directory containing the manifest. The example uses a 0.03 m wood inset, a 0.4 m provisional exterior background ring, and a 0.03 m boundary guard; replace the guard width with the image ground-sample distance for each case.

~~~bash
deadwoodai cnn prepare --manifest cnn_manifest.json --output cnn_labels --inset-m 0.03 --boundary-ring-m 0.4 --boundary-guard-m 0.03
~~~

### 4. Train and run the U-Net

The study configuration used a three-band U-Net with 16 base channels, 128-pixel tiles, 20 epochs, batch size 4, AdamW at 0.001, generalized cross-entropy q = 0.7, pseudo-label weight 0.5, and seed 27. Training is performed separately for each image/band case.

~~~bash
deadwoodai cnn train --dataset cnn_labels/dataset.json --output cnn_model --epochs 20 --tile-size 128 --batch-size 4 --base-channels 16 --learning-rate 0.001 --loss-q 0.7 --pseudo-weight 0.5 --seed 27 --device cuda

deadwoodai cnn predict --input path/to/orthomosaic_3band.tif --checkpoint cnn_model/last_model.pt --output results/wood_probability.tif --tile-size 128 --halo 16 --device cuda
~~~

The model has a U-Net encoder-decoder with skip connections, GroupNorm and ReLU convolution blocks, and a two-logit pixel head. Softmax converts the logits to background and wood probabilities. Inference writes a georeferenced wood-probability raster.

Use **cpu** instead of **cuda** in the commands when a CUDA-capable NVIDIA GPU is unavailable; the SAM ViT-H stage will be substantially slower on CPU.

**Reproduction limit:** the CNN training code requires an independently reviewed validation partition. This is necessary to report validation metrics responsibly, but it is not the same as reproducing a same-case pseudo-label-only training run. The study inputs, prepared labels, and trained weights are not included here.

### 5. Vectorize CNN predictions and refine GIS products

Convert the georeferenced wood-probability raster into candidate polygons, then pass those polygons to the GIS refinement pipeline. The candidate step thresholds the probability raster, polygonizes 8-connected regions, repairs invalid geometries, and removes components below the minimum mapped area. The GeoPackage records area, minimum-rectangle length and width, and elongation for each retained candidate. The threshold and area cutoff shown below match the study workflow.

~~~bash
deadwoodai cnn vectorize --probability results/wood_probability.tif --output results/cnn_candidates.gpkg --threshold 0.5 --min-area-m2 0.1

deadwoodai post --in results/cnn_candidates.gpkg --out_dir results/cnn_final --reference-raster path/to/orthomosaic_3band.tif --split-junctions --straighten
~~~

The vectorization command also writes a thresholded mask beside the GeoPackage (by default, `cnn_mask_050.tif`). The `post` command performs the GIS geometry refinement and writes the final polygon and centerline products. Use `deadwoodai cnn vectorize --help` and `deadwoodai post --help` to inspect the options and their defaults.

Assess accuracy against independent human reference data. SAM-derived training labels and agreement between SAM and CNN are not independent validation. The assessment commands are available under **deadwoodai assess --help**; choose point, pixel, object, or centerline metrics to match the reference design and mapping objective.

## Example figures

![Example UAV processing stages from study imagery](docs/images/real_uav_processing_stages_10m.png)

Each row shows the same 10 m × 10 m study-area window across input imagery and processing outputs. These examples illustrate processing only; they are not independent validation samples. The source imagery and processing layers used to regenerate the figure are not distributed in this repository. See [the figure script](scripts/make_readme_example_figure.py).

The CNN architecture drawing is available as [PNG](docs/images/deadwoodai_cnn_architecture.png), [PDF](docs/images/deadwoodai_cnn_architecture.pdf), and [SVG](docs/images/deadwoodai_cnn_architecture.svg).

## Citation

Citation metadata are provided in [CITATION.cff](CITATION.cff). Cite the software version used and the associated study publication when available.

## License

DeadwoodAI is licensed under the **GNU General Public License v3.0 only (GPL-3.0-only)**. The full terms are in [LICENSE](LICENSE). Third-party software and model weights retain their own licenses and terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
