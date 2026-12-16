# Visual assessment and benchmarking

## Assessment target

The target is an individually recognizable downed tree stem or bole visible in the RGB orthomosaic. Record a stem only when its identity can be resolved consistently. Record ambiguous fragments and occlusion separately. Exclude attached branches of standing trees and pieces that cannot be linked confidently to a distinct downed stem. Apply the same eligibility and plot-edge rules to both models. This subset does not represent all coarse woody debris or standing dead trees.

## Clips and review

The study prepared three non-overlapping 50 × 50 m clips per site. Candidate windows on a 25 m lattice were ranked by mean U-Net score on an approximately 0.25 m overview. A seeded shuffle selected one eligible window per within-site third, with at least 99.9% valid coverage. Low, medium and high describe regional ranks. The pixel display uses fixed intervals below 0.20, 0.20 to below 0.75, and at least 0.75.

Each clip contains RGB, the continuous score and class displays, SAM proposals and selected, merged, straightened and centerline products, plus U-Net masks, raw polygons, refined polygons and centerlines. Shapefiles need their matching sidecar files. Review centerlines or polygons against the RGB image. Independently scan the entire plot for eligible stems, including those missed by both models, and use the same reference inventory for each model. Record one-to-one matches and how split, merged and boundary-crossing cases were handled.

These clips support a comparison within the reviewed plots. Whole-site accuracy needs a probability sampling design, appropriate weights and a reference protocol. The score-based selection may overlap training data. Centerline-guided checks alone cannot establish missed stems.

## Metrics

For one-to-one matches, TP is a matched eligible stem, FP is an unmatched assessable prediction and FN is an unmatched reference stem. Npred and Nref are the corresponding eligible counts.

| Metric | Calculation |
|---|---|
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | 2 TP / (2 TP + FP + FN) |
| Critical success index | TP / (TP + FP + FN) |
| Commission error (%) | 100 × FP / (TP + FP) |
| Omission error (%) | 100 × FN / (TP + FN) |
| Count bias (%) | 100 × (Npred − Nref) / Nref |

Report undefined ratios as unavailable. Precision and commission error can be reported for reviewed candidates if review is complete for those candidates. Recall, F1, CSI, omission error and count bias require an independent inventory of eligible stems. Object-level TN has no defined population in this design. Length-based mapping completeness was excluded because recovered length is difficult to establish consistently for fragmented or occluded stems.

The continuous U-Net score map may show additional wood-like branches and fragmented stems that cannot be counted reliably as individual boles. Interpret that spatial detail qualitatively. No independent accuracy or decay-class estimate is established by the score map.

![Figure 5. SAM–GIS and U-Net visual comparison](../images/study_figure_5.png)

**Figure 5.** SAM–GIS detections overlaid on RGB imagery in panel (a) and continuous U-Net wood scores in panel (b) for the same area. Outlines mark areas for visual comparison. Scores range from 0 to 1 and are uncalibrated.

The package provides separate [assessment commands](../../README.md#interpretation-and-accuracy-assessment) for independent point, mask, polygon and line references. Polygon IoU matching requires reference polygons and does not replace the visual stem inventory described above. The [object assessment](https://doi.org/10.3390/rs9070646) literature discusses matching considerations.
