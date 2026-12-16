# DeadwoodAI study workflow

![SAM-to-output workflow](figures/deadwoodai_full_workflow.png)

[PDF](figures/deadwoodai_full_workflow.pdf) · [SVG](figures/deadwoodai_full_workflow.svg)

The figure summarizes the RGB distribution-refined configuration and GIS products. The automated workflow trains on the western 80% of each image and predicts the full image. Record the label version and inference mode when reporting a run.

Run `deadwoodai workflow --input rgb.tif --output results/site` for the recommended distribution-refined scheme. Add `--compare-label-schemes` to train and predict independently with the initial and strict shape-pass labels. Each alternative has its own checkpoint, score raster, class map and GIS products. Use `--label-scheme initial` or `--label-scheme strict_shape_pass` to change the primary scheme.

## Label refinement

Selected SAM polygons are merged where they overlap or share an edge, without smoothing their boundaries. Unsmoothed centerlines guide initial growth. Grown sections are screened by area, dimensions, elongation, circularity, rectangular fill and centerline coverage. A balanced, regularized logistic model scores RGB, red and green chromatic coordinates, normalized ExG, clipped VARI, NGBDI and brightness using provisional interior and nearby-background samples. Spatial groups support cross-fitting. Centerline seeds scoring at least 0.35 grow through four-connected pixels scoring at least 0.55 within the section. Unretained candidate pixels are ignored. An optional second shape screen produces the strict label variant.

## Training and outputs

The distribution model uses three RGB input channels and 0/1/255 labels for background/wood/ignored pixels. The indices inform label refinement. Training defaults to 128-pixel patches, 20 epochs, AdamW and masked class-balanced generalized cross-entropy. Full-image inference uses 256-pixel cores, 192-pixel stride, 64-pixel context and normalized cosine blending. Raw scores are uncalibrated. Thresholded vectors at 0.35 and 0.20, geometric screening, centerlines and spatial summaries are separate products. The auxiliary class map uses four weighted Fisher–Jenks groups from a 2,048-bin histogram. Code 0 is the lowest-score group, codes 1–3 are low, medium and high, and 255 is nodata. The lowest group is only a background/noise candidate. When fewer than four bins are occupied, fixed breaks are recorded in the classification report. Keep the raw score raster for review.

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
