# Lubrecht SAM label-refinement figure

![Matched Lubrecht SAM label refinement and U-Net prediction](images/lubrecht_sam_refinement_workflow.png)

[Publication PDF](figures/lubrecht_sam_refinement_workflow.pdf) · [Window and source layers](figures/lubrecht_refinement_window.json)

The 2,200 × 1,400 pixel figure uses a shared 50 × 24 m window centered at 314719.225 E, 5196682.738 N in NAD83 / UTM zone 12N (EPSG:26912). The center is approximately 46.897828° N, 113.432499° W. The supplied identify screenshot provided the center coordinate. The window size is illustrative.

## Suggested caption

**Figure X.** Example of SAM-derived pseudo-label preparation and U-Net prediction at Lubrecht. Panels show the original RGB orthomosaic (a), selected SAM polygon boundaries (b), exact merged polygons and unsmoothed centerlines (c), polygon-constrained region growth (d), geometrically screened section labels (e), the RGB proxy score within screened sections (f), RGB-refined wood labels (g), the alternative strict shape-pass labels (h), and the full U-Net wood-score raster trained using the RGB-refined labels (i). Orange indicates retained wood labels. Purple indicates pixels labeled as wood in the preceding relevant stage that were not retained in the displayed stage. These pixels may be ignored during training and are not confirmed non-wood. Red outlines and cyan centerlines are widened for display. Panels (f) and (i) use the same 0–1 color scale for different model scores. The scores are uncalibrated. This example illustrates the workflow and does not provide independent accuracy validation.

## Reproduce

The script requires the saved study products listed in the window JSON. Install the repository dependencies, then run the command from the repository root with the study root and output directory for your machine.

~~~powershell
python scripts/plot_lubrecht_refinement_figure.py --study-root path/to/Harmonized_Deadwood_Study --output path/to/figure_output
~~~

The original imagery and processing layers are not distributed with the repository. Raster resampling and line widths are for display only.
