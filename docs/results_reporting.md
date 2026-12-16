# Reporting image-only mapping results

## Coverage and products

Report the valid image area, resolution and provenance for each site. Distinguish training crops from inference footprints. Describe the SAM proposals and selected polygons, U-Net score rasters, thresholded polygons and centerlines. Keep site-specific score breaks and fixed thresholds distinct.

## Visual and independent assessment

Show matched RGB, continuous scores and model polygons at the same extent and scale. Document how examples were selected. For accuracy assessment, compare both models against the same independently interpreted reference on the same observable area. Prespecify thresholds, record uncertain areas and check overlap with training data.

Report pixel precision, recall, F1 and intersection over union by site and model. For object assessment, define individual objects, boundary rules and one-to-one matching before counting matches, misses and unmatched predictions. Object-level true negatives have no natural definition. Account for spatial grouping when estimating uncertainty.

Score-stratified examples support inspection of the sampled clips. Whole-site accuracy and area estimates require an appropriate probability sampling design and analysis. See [Olofsson et al. 2014](https://doi.org/10.1016/j.rse.2014.02.015) and [Roberts et al. 2017](https://doi.org/10.1111/ecog.02881).

## Spatial summaries

Report mapped polygon area and centerline length per unit of valid image area for each model. Explain how overlaps and boundary features were handled. Treat counts and dimensions as properties of mapped features until verified against reference objects.

Aggregate continuous scores to aligned coarse grids using valid-area weights. Report spatial variation and persistence of high-score regions across scales. Evaluate sensitivity to thresholds, grid origin and coverage. Model-score summaries do not establish temporal change or agreement with satellite observations without matched time-series data.

## Interpretation

SAM-derived pseudo-labels and U-Net outputs share information. Agreement between them is not an independent accuracy estimate. Uncalibrated scores should be described as model scores. Differences among separately trained site models can reflect imagery and training. See [Guo et al. 2017](https://proceedings.mlr.press/v70/guo17a).
