# Workflow

Run the complete pipeline with a north-up projected RGB GeoTIFF in metre units.

~~~powershell
deadwoodai workflow --input rgb.tif --output results/site
~~~

The workflow runs SAM segmentation and GIS selection, prepares pseudo-labels, trains U-Net and predicts the full image. It exports candidate polygons, refined polygons, centerlines and summaries. The manifest records settings and elapsed time.

## Label refinement

The optional [RGB pseudo-label refinement](rgb_pseudolabel_refinement.md) uses spatial cross-fitting and centerline-guided growth within selected sections. Provisional labels and scores require independent review.

## Outputs

Use the separate SAM and CNN outputs to inspect their predictions. Score rasters are uncalibrated. Independently reviewed references are needed for accuracy assessment.
