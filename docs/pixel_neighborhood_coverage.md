# Pixel coverage and local continuity

Use the raw U-Net score raster to examine the spatial extent of predicted wood. `assess coverage` reports native-resolution score-weighted area and thresholded pixel area. Score-weighted area is the sum of scores multiplied by pixel area. Its interpretation as expected wood area requires calibrated scores, which the study has yet to establish.

The neighborhood analysis averages the raster onto an approximately square metric grid. It identifies eight-connected components at the chosen threshold, measures the fraction of positive cells with at least two positive neighbors, and proposes links between nearby aligned fragments. A link uses endpoint distance and component orientation. Short fragments can attach to a directed fragment. All components remain in the inventory. Proposed links do not alter the input raster or add area across gaps. The grid, threshold and maximum gap affect the result.

## Commands

Run on a cropped score raster in a north-up, projected CRS with metre units. Use the same extent and grid for all three versions. The neighborhood grid is limited to four million cells. Crop large maps or explicitly increase the grid size.

~~~powershell
deadwoodai assess coverage --probability section_probability.tif --output section_coverage.json
deadwoodai assess coverage --probability distribution_probability.tif --output distribution_coverage.json
deadwoodai assess coverage --probability strict_probability.tif --output strict_coverage.json
~~~

The optional arguments are `--analysis-grid-m 0.25`, `--threshold 0.35`, `--max-gap-m 2` and `--max-angle-deg 30`. Check that all three outputs cover the same valid pixels before comparing areas. For threshold sensitivity, repeat with `--threshold 0.5` and `--threshold 0.7`.

The comparison command checks grid and valid-pixel agreement and reports all three threshold areas. Supply the section model first as the baseline and the strict model last.

~~~powershell
deadwoodai assess compare-coverage --raster section=section_probability.tif --raster distribution=distribution_probability.tif --raster strict=strict_probability.tif --output comparison.json
~~~

The exploratory selection minimizes the relative area change from 0.35 to 0.70 among models retaining at least 50% of baseline area at 0.35 and 90% of baseline neighbor support. Ties favor greater support and then the later input. These safeguards help flag large reductions in mapped area. They do not validate accuracy.

For the study's latest label preparation and training, see [RGB pseudo-label refinement](rgb_pseudolabel_refinement.md). The RGB-refined and strict versions can be trained with the same settings by pointing separate dataset manifests to `labels_train.tif` and `labels_shape_pass_train.tif` respectively. Use separate model and prediction paths.

~~~powershell
python -m deadwoodai.learning.refinement --image rgb.tif --sections retained_sections.gpkg --lines retained_centerlines.gpkg --full-labels labels_full.tif --train-labels labels_train.tif --output refined_labels
deadwoodai cnn train --dataset dataset.json --output model --pseudo-only --tile-size 128 --max-tiles 2000 --epochs 20 --batch-size 4 --seed 32 --feature-recipe rgb --device cuda
deadwoodai cnn predict --input rgb.tif --checkpoint model/last_model.pt --output wood_probability_blended.tif --tile-size 256 --stride 192 --halo 64 --device cuda
~~~

Use `--device cpu` where CUDA is unavailable. The refinement inputs must meet the alignment and schema requirements in the linked guide.

The study's working configuration uses `refined_labels/labels_train.tif` for the distribution version. A minimal `dataset.json` can be placed next to `rgb.tif` and the `refined_labels` directory.

~~~json
{
  "format_version": 1,
  "split_strategy": "site",
  "classes": {"background": 0, "wood": 1, "unknown": 255},
  "scenes": [{
    "scene_id": "site_01", "site_id": "site_01", "split": "train",
    "image": "rgb.tif", "labels": "refined_labels/labels_train.tif",
    "rgb_bands": [1, 2, 3], "label_source": "pseudo", "background_weight": 1.0
  }]
}
~~~

For the strict comparison, make a separate manifest pointing to `refined_labels/labels_shape_pass_train.tif` and train into a separate directory. The default workflow remains available for the baseline SAM-label process.

## Interpreting comparisons

Matched windows selected from existing predictions favor places with visible predicted wood. Record the window bounds, valid area and overlap with training imagery. The comparison can describe score coverage, local continuity and threshold sensitivity. It cannot establish detection accuracy or prove that refinement is necessary. Use independently reviewed reference plots to assess omissions and false detections. Examine raw scores for small logs and crossings before adopting strict shape screening.

The [50 m Lubrecht example](images/lubrecht_50m_rgb_refinement.png) uses a deliberately illustrative pilot window in EPSG:26912 with bounds 314793.753, 5196707.5, 314843.753, 5196757.5. The source imagery and study rasters are retained with the study data. The example shows section, RGB-refined and strict U-Net outputs on the same area and display scale.

## Study comparison

The study selected one approximately 250 m × 250 m window per site from a 1 m preview of the three maps. Selection favored spatially supported predictions. No-data padding was retained for narrow image footprints. The study searched windows at 25 m steps and required at least 90% of the maximum candidate valid coverage. Several windows overlap training imagery.

Relative change is the area at score 0.35 minus the area at 0.70, divided by the area at 0.35. The selected configuration is the RGB distribution-refined model at all five windows under the exploratory rule above.

| Site | Section change | Distribution change | Strict change | Distribution area relative to section at 0.35 |
|---|---:|---:|---:|---:|
| Lubrecht | 0.271 | 0.227 | 0.203 | 0.717 |
| Sycan | 0.285 | 0.220 | 1.000 | 0.920 |
| TH_A | 0.163 | 0.150 | 0.244 | 0.959 |
| 5cd | 0.154 | 0.147 | 0.170 | 0.622 |
| 6b3 | 0.257 | 0.193 | 0.196 | 0.759 |

The strict model was ineligible at several sites because of reduced area or local support. The distribution model had lower threshold sensitivity among eligible models. The selected windows and reference-free rule cannot establish that label refinement improves accuracy. Independent review remains necessary.

With the study folder layout and source maps available, the following commands reproduce the comparison and illustrative figure. Use a new output directory to preserve earlier results. The comparison reads large rasters and `--final` copies the selected full-site GeoTIFFs.

~~~powershell
python scripts/compare_study_unet_windows.py --study-root PATH_TO_STUDY --output-dir NEW_OUTPUT
python scripts/compare_study_unet_windows.py --study-root PATH_TO_STUDY --output-dir NEW_OUTPUT --final
python scripts/plot_matched_pixel_comparison.py --study-root PATH_TO_STUDY --comparison-dir NEW_OUTPUT
python scripts/plot_lubrecht_50m_workflow.py --study-root PATH_TO_STUDY --output-dir NEW_FIGURES --bounds 314793.7531492248 5196707.5 314843.7531492248 5196757.5
~~~

The figure widens boundary and centerline strokes for display. Original geometries remain unchanged. Regenerate the diagram with `python scripts/plot_rgb_refinement_workflow.py`.
