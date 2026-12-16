# RGB pseudo-label refinement

The workflow prepares three label schemes from selected SAM polygons. The default distribution-refined scheme uses RGB features to refine screened sections. The initial scheme uses the sections before this refinement. The strict scheme applies an additional geometry screen.

Overlapping or edge-sharing polygons are merged. Centerline-guided growth and geometry screening produce initial sections. Guarded rings outside selected polygons supply provisional background. Labels use 0 for background, 1 for wood and 255 for unknown. The eastern 20% of the image is excluded from training.

The distribution refinement uses RGB, red and green chromatic coordinates, normalized ExG, clipped VARI, NGBDI and brightness. A balanced regularized logistic model uses interior and nearby background proxy samples. Sections are assigned to five spatial groups on a 50 m grid for cross-fitting. Growth starts at centerline pixels scoring at least 0.35 and proceeds through adjacent pixels scoring at least 0.55 within each section. Unretained pixels are unknown.

The strict screen requires area at least 1 m², centerline length at least 2 m, minimum-rectangle width at most 1.5 m, elongation at least 6, circularity at most 0.25, rectangle fill at least 0.35 and centerline coverage at least 0.70.

## Automated workflow

~~~powershell
deadwoodai workflow --input rgb.tif --output results/site
deadwoodai workflow --input rgb.tif --output results/comparison --compare-label-schemes
~~~

The default U-Net receives three RGB channels. The optional `rgb_indices` feature recipe adds derived channels to the network. Labels and scores are provisional and require independent review for accuracy assessment.

## Standalone refinement

Install `python -m pip install -e ".[refinement,cnn]"` with a compatible PyTorch build. Supply a north-up, square-pixel projected RGB raster in metres, non-overlapping section polygons and matching centerlines with unique `section_id` values. Full and training label rasters must match the image grid.

~~~powershell
python -m deadwoodai.learning.refinement --image rgb.tif --sections retained_sections.gpkg --lines retained_centerlines.gpkg --full-labels labels_full.tif --train-labels labels_train.tif --output refined_labels
~~~

The output includes distribution and strict label rasters, candidate scores, section counts and a JSON record. If a cross-fitting group lacks training samples, the full proxy model is used and the fallback is recorded. Inspect these records before interpreting held-out results.
