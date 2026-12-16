# DeadwoodAI: A Hybrid Deep Learning and GIS Framework for Spatially Explicit Deadwood Mapping from UAS Imagery

![Illustrated UAV forest imagery with deadwood candidate and refined vector overlays](docs/images/deadwoodai_github_banner.png)

[![CI](https://github.com/nadeemfareed/DeadwoodAI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nadeemfareed/DeadwoodAI/actions/workflows/ci.yml)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-2E6B57?logo=gnu&logoColor=white)](LICENSE)

## Cite this software

Fareed, N. (2026). *DeadwoodAI: Integrating SAM, CNNs, and GIS-Based Geometric Refinement for Automated Coarse Woody Debris Mapping from UAS Imagery* (Version 0.3.1) [Computer software]. GitHub. https://github.com/nadeemfareed/DeadwoodAI

```bibtex
@software{fareed_deadwoodai_2026,
  author  = {Fareed, Nadeem},
  title   = {DeadwoodAI: Integrating SAM, CNNs, and GIS-Based Geometric Refinement for Automated Coarse Woody Debris Mapping from UAS Imagery},
  year    = {2026},
  version = {0.3.1},
  url     = {https://github.com/nadeemfareed/DeadwoodAI}
}
```

The same metadata are in [CITATION.cff](CITATION.cff), which GitHub uses to provide citation formats. Cite the associated study separately when its publication details are available.

**DeadwoodAI** maps downed deadwood (coarse woody debris, including fallen logs and branches) from georeferenced aerial imagery. The local-image workflow uses Segment Anything (SAM) to create candidate masks, GIS selection to derive pseudo-labels, a compact U-Net to learn pixel-wise wood probabilities, and GIS refinement to produce log polygons, centerlines, and summaries. It targets downed material, not standing dead trees.

See the [complete study workflow](docs/full_workflow.md) for RGB-guided label refinement, training, blended inference and GIS outputs.

The public repository includes the software and resampled example panels. Full study orthomosaics, SAM annotations, trained weights, and full-resolution outputs are not included. Provide your own input imagery; the workflow downloads the pretrained SAM checkpoint on first use.

## Test imagery

Public UAS imagery for test cases can be discovered and downloaded from [OpenAerialMap](https://map.openaerialmap.org/#/-122.4151611328125,40.24179856487036,7). Coverage, image resolution, and available metadata vary by location. For the workflow, use a georeferenced orthomosaic that meets the input requirements below.

## Install

Create the reference environment:

```bash
git clone https://github.com/nadeemfareed/DeadwoodAI.git
cd DeadwoodAI
conda env create -f environment/deadwoodai.yml
conda activate deadwoodai
python -m pip install --upgrade pip
```

Install **one** PyTorch build that matches your hardware.

CUDA 12.1:

```bash
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple
```

CPU-only:

```bash
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

Install the pinned SAM implementation and DeadwoodAI, then download and verify the SAM ViT-H checkpoint:

```bash
python -m pip install "git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf"
python -m pip install -e ".[refinement]"
deadwoodai sam-model download
deadwoodai sam-model verify
deadwoodai doctor
```

The SAM checkpoint is several gigabytes and is stored outside the repository. The workflow needs a north-up, square-pixel GeoTIFF in a projected metre-based CRS with at least three 8-bit bands. CNN training and prediction use the RGB bands identified by the raster color interpretation, or the first three bands when RGB interpretations are absent.

### QGIS plugin

A lightweight QGIS plugin is provided in [`qgis_plugin`](qgis_plugin/). It launches the same complete workflow in a separate DeadwoodAI Python environment and, when complete, loads the source orthomosaic and available SAM/CNN training and result layers into the QGIS project. Build its installable ZIP from the repository root with:

```bash
python scripts/build_qgis_plugin.py --output-dir dist
```

In QGIS, install the ZIP through **Plugins → Manage and Install Plugins → Install from ZIP**. See [`qgis_plugin/README.md`](qgis_plugin/README.md) for requirements and setup.

## Run the complete workflow

Run one command per orthomosaic. The output directory must be new or empty; existing results are never overwritten.

```bash
deadwoodai workflow --input path/to/orthomosaic_rgb.tif --output results/site_01
```

![Static portrait diagram of the DeadwoodAI processing workflow](docs/images/deadwoodai_workflow.png)

The command saves the RGB extent as `rgb.tif` and processes that **full image extent** in tiles without a user-authored scene manifest. It runs these stages:

1. SAM segmentation and GIS selection of log-shaped polygons.
2. Merge overlapping or edge-sharing polygons, grow RGB-similar regions from centerlines, and screen sections by geometry. A guarded exterior ring supplies provisional background and the eastern 20% is held out of training.
3. Refine labels with a spatially cross-fitted RGB/index proxy model. Train a three-band U-Net on the recommended distribution-refined labels and predict the full image with cosine-blended tiles.
4. Export continuous scores, low/medium/high score classes and a binary candidate map. Convert scores to polygons at 0.35 and 0.20 and retain separate SAM and CNN products.
5. Conservative GIS refinement of CNN and combined candidates. The CNN profile screens area, length, and extreme shapes without requiring a high elongation or low compactness score, which can discard valid irregular or fragmented logs.

The SAM and CNN layers remain separate throughout the run. The CNN predicts over the full image and can detect objects beyond the SAM pseudo-label polygons used for training.

Optional review steps are described in [Conservative probability cleanup](docs/conservative_probability_refinement.md), [Road context for wood predictions](docs/road_context.md), [Wood-score distribution and classes](docs/wood_score_classes.md), and [RGB greenness review](docs/rgb_greenness_review.md). All preserve the raw prediction raster.

The model uses 128-pixel training tiles, at most 2,000 labeled tiles, 20 epochs, batch size 4, AdamW, generalized cross-entropy and seed 32 by default. Inference uses 256-pixel cores, stride 192 and a 64-pixel halo. Defaults can be changed with `deadwoodai workflow --help`.

To train and map all three label schemes in the same run, add `--compare-label-schemes`. The alternatives are saved under `cnn/alternatives/initial/` and `cnn/alternatives/strict_shape_pass/`. Use `--label-scheme initial` or `--label-scheme strict_shape_pass` to make either the primary run. The strict screen can remove genuine logs. A scheme with no usable training class is recorded as skipped when comparing.

```bash
deadwoodai workflow --input path/to/orthomosaic_rgb.tif --output results/site_compare --compare-label-schemes
```

The score classes use four weighted Fisher–Jenks groups from a 2,048-bin histogram. The lowest group is a background/noise candidate, and the remaining groups are low, medium and high. `cnn/score_classes/classification.json` records the breaks or the fixed fallback used when fewer than four bins are occupied. The continuous score raster remains available for comparison.

RGB is the consistent input for every scene. To give the U-Net additional RGB-derived cues, set `--cnn-feature-recipe rgb_indices`; this appends excess green (ExG = 2g − r − b), VARI ((g − r)/(g + r − b)), and brightness (0.299r + 0.587g + 0.114b) to the three normalized RGB channels. VARI is clipped to [−1, 1], and near-zero denominators are set to zero. No multispectral bands are required. The default `rgb` recipe preserves the established baseline, and the selected recipe is recorded in the checkpoint and workflow manifest. Treat the index recipe as a model variant and compare it against independently reviewed annotations; its accuracy advantage has not yet been established.

Each raw CNN GeoPackage also stores per-polygon mean/median/90th-percentile wood probability, the share of pixels with probability ≥0.75, and (when RGB channels can be identified) RGB means plus brownness, green-excess, NGRDI, and VARI proxies. These summarize pixel evidence for review; RGB proxies are not fixed rejection rules because their usefulness can vary by image and model.

The experimental [RGB-guided pseudo-label refinement](docs/rgb_pseudolabel_refinement.md) uses indices to refine SAM-derived labels before RGB U-Net training. It includes a reusable command, manuscript methods and limitations.

For a more selective run, add `--min-object-probability 0.85`. This optional object-level gate retains a CNN polygon only when its mean pixel-wise P(wood) meets the threshold before CNN/combined GIS refinement. The unfiltered CNN polygons and raw combined layer are always preserved. The default is off to avoid discarding lower-confidence valid logs; choose a threshold for the application and review the per-polygon probability fields. SAM pseudo-label selection is unchanged.

```bash
deadwoodai workflow --input path/to/orthomosaic_rgb.tif --output results/site_01 --min-object-probability 0.85
```

## Outputs

```text
results/site_01/
├── rgb.tif                                    # RGB extent used by all stages
├── sam/
│   ├── segmentation/sam_candidates.gpkg        # raw SAM masks
│   └── deadwood/
│       ├── logs_only.shp                       # selected SAM log candidates
│       ├── logs_merged_straightened.shp        # refined SAM polygons
│       └── logs_centerlines.shp
├── cnn/
│   ├── training/label_preparation/             # merged sections and initial labels
│   ├── training/rgb_refinement/                # distribution and strict label rasters
│   ├── training/labels/<scene>/labels.tif
│   ├── training/model/last_model.pt
│   ├── wood_probability.tif
│   ├── score_classes/                          # Jenks classes and break report
│   ├── alternatives/<scheme>/                  # optional comparison runs
│   ├── cnn_candidates.gpkg                     # raw CNN polygons (source = CNN)
│   ├── cnn_candidates.shp                      # same raw detections as SHP
│   ├── cnn_candidates_selected.gpkg            # optional mean-probability selection
│   └── refined/
│       ├── logs_only.shp                       # CNN polygons retained by GIS selection
│       ├── logs_merged_straightened.shp        # refined CNN polygons
│       └── logs_centerlines.shp
├── outputs/
│   ├── raw/sam_cnn_candidates.gpkg             # combined raw candidates; source = SAM or CNN
│   ├── raw/sam_cnn_candidates.shp
│   ├── selected/sam_cnn_candidates.gpkg        # optional CNN evidence selection + SAM
│   └── refined/                                # combined SAM–CNN product
│       ├── logs_merged_straightened.shp
│       └── logs_centerlines.shp
├── reports/
│   ├── deadwood/summary_stats.csv
│   └── cwd_indicators/cwd_summary.csv
└── workflow_manifest.json
```

The `cnn/refined` and `outputs/refined` folders retain intermediate GIS layers, including junction parts, generalized candidates, and selected polygons. Use the separate `sam` and `cnn` folders to compare model outputs; the `outputs` folder contains their combined candidates and combined refined product. CNN and combined products use `deadwoodai-cnn-conservative-v1`; SAM pseudo-label selection retains the existing `deadwoodai-post-v1` profile. Reports include per-feature size and shape summaries plus spatial CWD indicators and 10 m density grids. Shapefile attribute names are subject to the ESRI 10-character limit; GeoPackages retain longer field names.

The `cnn_candidates_selected.gpkg` and `outputs/selected/` layer are written only when `--min-object-probability` is supplied. The probability gate is applied only to CNN candidates; SAM candidates remain available in the combined input.

For applications that need the unrefined CNN polygons only, retain `cnn/cnn_candidates.gpkg` and skip downstream CNN/combined GIS refinement and reports:

```bash
deadwoodai workflow --input path/to/orthomosaic_rgb.tif --output results/site_01 --skip-refinement
```

SAM log selection still runs in this mode because its polygons are used to create the CNN training labels. The raw CNN and combined candidate vectors remain available; the selected/refined CNN and combined products are not created.

`workflow_manifest.json` records the inputs, selected label source, settings, output locations, and completion status. If SAM finds no selected logs, the manifest records the condition and the CNN stage is skipped. It also records total elapsed time and per-stage wall-clock durations in seconds for stages that ran.

## Latest study workflow and examples

The study compares three RGB U-Net training sets: screened sections, RGB/index-refined sections, and an additional strict shape screen. The RGB indices refine the provisional labels. The study U-Net receives RGB. The strict screen can remove genuine logs, so compare all three on matched areas before choosing a map.

![Study workflow for the three label versions](docs/images/rgb_label_refinement_workflow.png)

![Matched 50 m Lubrecht example showing the image, merged sections, growth, three label versions and three U-Net score maps](docs/images/lubrecht_50m_rgb_refinement.png)

The Lubrecht example is an illustrative pilot window. The labels and models share study imagery. The example cannot establish independent accuracy. Orange indicates provisional wood in panels c–f. Red boundaries and cyan centerlines appear in panel b. Panels g–i use the same 0–1 score scale and hide scores below 0.10 for display.

See [the study methods and commands](docs/rgb_pseudolabel_refinement.md) and [pixel coverage and neighborhood analysis](docs/pixel_neighborhood_coverage.md). The default `workflow` runs distribution refinement and prepares the strict labels automatically.

The [Lubrecht SAM label-refinement detail](docs/lubrecht_sam_refinement_figure.md) shows the 20 m window, RGB indices, proxy score, region growth, training labels and U-Net output. The page includes panel definitions, a PDF and a reproduction command.

## Interpretation and accuracy assessment

The CNN is trained from SAM-derived pseudo-labels on the same image it predicts. These outputs are useful for mapping and workflow comparison, but they are **not an independent accuracy assessment** and the self-trained model may reproduce errors in its pseudo-labels. Report accuracy only after comparison with independently reviewed reference annotations. DeadwoodAI provides separate assessment commands; see `deadwoodai assess --help`.

## RGB and wood-score examples

Each pair shows the same 30 x 30 m window in RGB and the continuous U-Net wood probability output. All score panels use the same 0-1 scale. The model probabilities are uncalibrated. Examples were selected to illustrate a range of scores and do not provide independent accuracy estimates.

### Primary sites

#### Lubrecht

![Lubrecht RGB and U-Net wood score](docs/images/site_examples/Lubrecht_RGB.png)

#### Sycan Grass

![Sycan Grass RGB and U-Net wood score](docs/images/site_examples/Sycan_Grass.png)

#### TH A

![TH A RGB and U-Net wood score](docs/images/site_examples/TH_A.png)

#### 5cd

![5cd RGB and U-Net wood score](docs/images/site_examples/5cd.png)

#### 6b3

![6b3 RGB and U-Net wood score](docs/images/site_examples/6b3.png)

#### Franza

![Franza RGB and U-Net wood score](docs/images/site_examples/Franza.png)

#### Lana

![Lana RGB and U-Net wood score](docs/images/site_examples/Lana.png)

#### Kals

![Kals RGB and U-Net wood score](docs/images/site_examples/Kals.png)

#### Caore

![Caore RGB and U-Net wood score](docs/images/site_examples/Caore.png)

#### Molina

![Molina RGB and U-Net wood score](docs/images/site_examples/Molina.png)

[Image credits and selection notes](docs/site_examples.md). Full orthomosaics and GIS layers are not distributed here.

## Study documentation

The [harmonized study documentation](docs/study/README.md) includes the ten-site metadata table, methods, visual benchmarking guidance, descriptive results and historical timing estimates. The [combined site figure](docs/images/study_site_rgb_wood_scores.png) and [Figure 5 comparison](docs/images/study_figure_5.png) are available for manuscript preparation. Full imagery and GIS outputs remain in the study archive.

## License

DeadwoodAI is licensed under **GPL-3.0-only**; see [LICENSE](LICENSE). Third-party software and model weights retain their own license terms, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
