# Lubrecht SAM label-refinement detail

![Eight matched Lubrecht refinement panels](images/lubrecht_sam_refinement_workflow.png)

[Publication PDF](figures/lubrecht_sam_refinement_workflow.pdf) · [Window, panel key and display settings](figures/lubrecht_refinement_window.json)

The panels share an approximately 20 × 20 m window in NAD83 / UTM zone 12N (EPSG:26912). The window was selected to contain both retained and excluded training pixels. Only panel letters appear in the figure.

## Panel key

- (a) Selected SAM boundaries in red and unsmoothed merged centerlines in cyan over RGB.
- (b) Initial polygon-constrained growth in orange and geometrically retained section boundaries in cyan.
- (c) Normalized excess green, (2G−R−B)/(R+G+B).
- (d) VARI, (G−R)/(G+R−B), clipped to the interval −1 to 1 by the feature calculation.
- (e) NGBDI, (G−B)/(G+B).
- (f) Cross-fitted RGB proxy score within screened sections.
- (g) Refined training labels. Orange marks retained wood, cyan marks retained centerline seeds, and purple marks ignored candidate pixels.
- (h) Full U-Net wood score from the RGB-refined-label model.

The proxy used RGB, red and green chromatic coordinates, ExG, VARI, NGBDI and brightness. Growth started from centerline pixels with proxy score at least 0.35 and propagated through eligible pixels scoring at least 0.55 within each section. The proxy samples were provisional wood interiors and nearby background. The U-Net received RGB imagery and the refined training labels. The scores are uncalibrated and the labels are unverified.

The index panels use zero-centered display scales recorded in the window JSON. Values outside the display limits use the endpoint colors. All panels share a footprint. Reprojection and line widths are for display only.

## Reproduce

~~~powershell
python scripts/plot_lubrecht_refinement_detail.py --study-root path/to/Harmonized_Deadwood_Study --output path/to/figure_output
~~~

The saved study imagery and processing layers are required. They are not distributed with the repository. The center can be changed with `--center-x` and `--center-y` in EPSG:26912.
