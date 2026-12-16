# Workflow

Run the complete pipeline on a north-up, square-pixel RGB GeoTIFF in a projected CRS with metre units.

~~~powershell
deadwoodai workflow --input rgb.tif --output results/site
~~~

The workflow saves the RGB extent, runs SAM and GIS selection, prepares pseudo-labels, trains a U-Net, and predicts the full image. It exports continuous scores, categorical score maps, candidate polygons, refined polygons, centerlines and summaries. The manifest records paths, parameters and elapsed times.

## Label schemes

The default `rgb_distribution_refined` scheme uses RGB and derived indices to refine screened SAM sections. The `initial` scheme uses screened sections before RGB distribution refinement. The `strict_shape_pass` scheme applies an additional geometry screen to the refined sections.

~~~powershell
deadwoodai workflow --input rgb.tif --output results/comparison --compare-label-schemes
~~~

Use `--label-scheme initial` or `--label-scheme strict_shape_pass` to select a different primary scheme. Comparison runs are saved under `cnn/alternatives/`. A scheme lacking a training class is marked as skipped.

## Training and outputs

Defaults use RGB input, 128-pixel training tiles, 20 epochs, AdamW and masked generalized cross-entropy. Blended inference uses 256-pixel cores, 192-pixel stride and 64-pixel context. The score raster is retained alongside a categorical map using four weighted Fisher-Jenks groups. Code 0 is the lowest-score group, codes 1-3 are low, medium and high, and 255 is nodata. The lowest group is a background or noise candidate. The report records any fixed fallback breaks.

Candidate polygons use a default score threshold of 0.35 and a secondary threshold of 0.20. GIS refinement produces polygons and centerlines. Use `--skip-refinement` to omit downstream GIS refinement while retaining raw candidates.

See [RGB pseudo-label refinement](rgb_pseudolabel_refinement.md), [manual benchmarking clips](benchmark_clips.md) and [pixel coverage](pixel_neighborhood_coverage.md) for command details. Scores are uncalibrated. Independently reviewed reference data are required to assess accuracy.
