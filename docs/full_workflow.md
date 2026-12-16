# DeadwoodAI study workflow

![SAM-to-output workflow](figures/deadwoodai_full_workflow.png)

[PDF](figures/deadwoodai_full_workflow.pdf) · [SVG](figures/deadwoodai_full_workflow.svg)

The numbered boxes follow the arrows. The figure summarizes the RGB distribution-refined study configuration and the optional GIS products. The study trained each RGB U-Net on a selected pilot area and applied it to the full image. The reusable default pipeline can also train from its baseline SAM–GIS labels. Record the label version and inference mode when reporting a run.

## Label refinement

Selected SAM polygons are merged where they overlap or share an edge, without smoothing their boundaries. Unsmoothed centerlines guide initial growth. Grown sections are screened by area, dimensions, elongation, circularity, rectangular fill and centerline coverage. A balanced, regularized logistic model scores RGB, red and green chromatic coordinates, normalized ExG, clipped VARI, NGBDI and brightness using provisional interior and nearby-background samples. Spatial groups support cross-fitting. Centerline seeds scoring at least 0.35 grow through four-connected pixels scoring at least 0.55 within the section. Unretained candidate pixels are ignored. An optional second shape screen produces the strict label variant.

## Training and outputs

The study's distribution model used three RGB input channels and 0/1/255 labels for background/wood/ignored pixels. The indices informed label refinement. Training used 128-pixel patches, 20 epochs, AdamW and masked class-balanced generalized cross-entropy. Full-image inference used 256-pixel cores, 192-pixel stride, 64-pixel context and normalized cosine blending. Raw scores are uncalibrated. Thresholded vectors, geometric screening, centerlines and spatial summaries are separate products. Keep the raw score raster for review.

See [RGB pseudo-label refinement](rgb_pseudolabel_refinement.md) for rules, limitations and commands. The baseline nonblended predictor and optional RGB-index network input are separate configurations.

## Reproduce the diagram

From the repository root, with Matplotlib installed

~~~powershell
python scripts/plot_full_workflow.py --output-dir docs/figures
~~~

## Manual benchmarking

See [manual benchmarking clips](benchmark_clips.md) for reproducible RGB, score and polygon extracts.

## Results reporting

See [image-only results reporting](results_reporting.md) for figures, metrics and interpretation limits.
