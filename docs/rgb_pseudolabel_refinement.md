# Manuscript methods draft

The complete `deadwoodai workflow` now prepares all three label rasters automatically. It trains the RGB distribution-refined scheme by default. Add `--compare-label-schemes` to train and predict the initial and strict shape-pass schemes as well. See [the full workflow](full_workflow.md) for outputs and settings.

## RGB pseudo-label refinement and U-Net training

For each study site, SAM-derived candidate polygons were merged where they overlapped or shared an edge, retaining their original boundaries. Polygon-constrained region growth and centerline extraction were used to characterize candidate wood sections. Sections were screened using area, length, width, elongation, circularity, rectangular fill and centerline coverage. The retained sections supplied provisional training regions. Geometry was kept at the image-pixel scale without smoothing or simplification.

RGB-based refinement was applied to reduce contamination within these regions. Red, green and blue intensities were scaled to 0–1. The refinement features comprised the RGB intensities, red and green chromatic coordinates, normalized excess green, the visible atmospherically resistant index, the normalized green–blue difference index and weighted brightness. Positive proxy samples were drawn from the interior near the section centerline and negative proxy samples from nearby background pixels. A regularized logistic model was fitted with balanced proxy-class weights. Sections were assigned to five spatial groups using 50 m coordinate cells for cross-fitting. Growth was restricted to the candidate polygon, starting from centerline pixels with a proxy score of at least 0.35 and propagating through adjacent pixels with scores of at least 0.55. Unretained candidate pixels were assigned an unknown label.

For the strict-label experiment, connected regions produced by growth were screened again. The criteria were area ≥ 1 m², centerline length ≥ 2 m, minimum-rectangle width ≤ 1.5 m, length-to-width ratio ≥ 6, circularity ≤ 0.25, rectangular fill ≥ 0.35 and centerline coverage ≥ 0.70. Shape-pass pixels were labeled as wood. Remaining candidate pixels and the spatial holdout stripe were ignored during training. Other valid pixels provided provisional background labels. The distribution-only experiment used the grown labels before this final shape screen.

A separate RGB U-Net was trained for each site. The network used three downsampling stages, skip-connected bilinear decoding and a two-class output. The base width was 16 channels. Training used 128 × 128 pixel patches, batches of four, up to 2,000 class-aware sampled patches, 20 epochs, the AdamW optimizer with a learning rate of 0.001, and a random seed of 32. Random right-angle rotations and horizontal flips augmented the patches. A class-balanced generalized cross-entropy loss with parameter q = 0.7 was applied to valid labels. Wood pseudo-labels received weight 0.5, background labels weight 1, and unknown pixels contributed no loss. The U-Net received three RGB channels. The RGB indices were used to refine the labels.

Full-extent inference used overlapping 256-pixel prediction cores at a stride of 192 pixels, with a 64-pixel context halo. Overlapping softmax scores were combined using normalized cosine weights. The resulting wood-score rasters were retained at the source image resolution. Raw vector products were generated from thresholds of 0.35 and 0.20 using eight-neighbor connectivity, with no smoothing, sieving or simplification. Separate exploratory GIS subsets applied relaxed geometric criteria. The raw probability rasters and raw vectors were retained for review.

## Interpretation and evaluation

The labels were derived from the same imagery used for training and may retain systematic errors. Held-out agreement with SAM labels is a proxy measure. Independent visual reference logs within the 30 m × 30 m assessment plots are needed to estimate object-level precision and recall. U-Net softmax scores have not been calibrated as probabilities of a true log. Counts of connected regions can differ from counts of individual logs because of fragmentation and merging.

## Additional ALS and UAS sample

The paired sample experiments used RGB orthomosaics associated with the ALS and UAS surveys. The associated point clouds were not network inputs. The same RGB refinement and strict-label training settings were applied separately to each image. A spatial stripe covering the eastern 20% of each image was excluded from training. The sample-specific preparation manifests report the number of initial and retained sections. The ALS image has 0.15 m pixels and the UAS image approximately 0.0236 m pixels. Pixel size differences affect the physical extent of training patches and the number of resolved features.

## Reproducibility

The five-site label preparation and training records are in `07_section_refinement_blended_20261214`, `09_rgb_distribution_label_refinement_20261215` and `11_strict_shape_unet_20261214`. The raw vector exports and rules are in `15_unet_raw_vectors_gis_20261215`. The ALS and UAS preparation manifests and models are in `16_ALS_UAS_refined_unet_20261215`. The scripts are in the study's `scripts` directory. Report any changes to the exploratory thresholds and validate the selected configuration on independently reviewed plots.

## Running the reusable refinement command

Install the optional dependencies with `pip install -e ".[refinement,cnn]"`. The command expects a north-up, square-pixel, metre-based projected raster with uint8 RGB in bands 1–3. Supply merged, non-overlapping candidate sections and one unsmoothed centerline per section. Both vector files must share the raster CRS and a unique `section_id`. The full and training label rasters must match the image grid. Use 0 for provisional background, 1 for provisional wood and 255 for unknown. The training raster must mark all held-out pixels as 255.

~~~powershell
python -m deadwoodai.learning.refinement --image rgb.tif --sections retained_sections.gpkg --lines retained_centerlines.gpkg --full-labels labels_full.tif --train-labels labels_train.tif --output refined_labels
~~~

The output directory must be empty. The command writes distribution-refined and strict shape-pass label rasters for both splits, a candidate score raster, section counts and a JSON record of the rules. Sections with insufficient training samples can still be scored. If a fold has no remaining training samples, the command uses the full training proxy model and records the fallback in the JSON. Review such outputs for leakage before using them for evaluation. The supplied training mask remains unknown in the output.

The standalone command starts from merged and geometrically screened sections. The complete `workflow` command handles SAM selection, merging, centerline preparation and training automatically. The separate `rgb_indices` recipe adds channels to the network and constitutes a different experiment.

## Observed results and limitations

The five-site strict experiment produced fewer retained connected components than the preceding section-label model at every site. This is consistent with more selective outputs and can reduce visual speckle in some areas. It also risks missing real logs. In the held-out stripe, pixel agreement with the original SAM labels decreased at every site. The SAM labels contain contamination, so this comparison cannot determine independent detection accuracy. Sycan produced no components under the common strict compilation rules. Assess the raw score maps alongside independently reviewed 30 m plots before claiming improved precision or recall.

The ALS and UAS examples use the associated RGB imagery. They do not use point-cloud features. The ALS sample had only two strict shape-pass sections before the spatial holdout, so its model is exploratory.

## Smoothed distributions and feature comparison

The original diagnostic plots displayed 12 features. The refinement model used nine features, comprising RGB, red and green chromatic coordinates, normalized ExG, clipped VARI, NGBDI and brightness. ExR, GLI, NGRDI, MGRVI and RGBVI were displayed for exploration and were not included in that model. The U-Net used three RGB channels in the strict experiment.

The plotting command samples up to 128 pixels per class per label-raster block, using seed 32. Each class density is normalized separately. A Gaussian filter smooths a 512-bin histogram with reflection at the feature bounds. The shared bandwidth is 0.12 times the pooled standard deviation, with a minimum of two bins. The displayed curves summarize the section-label training raster. They do not alter the training labels or inference scores.

~~~powershell
python -m deadwoodai.learning.distributions --site Lubrecht --image rgb.tif --labels labels_train.tif --output figures
python -m deadwoodai.learning.ablation --site Lubrecht --image rgb.tif --sections retained_sections.gpkg --lines retained_centerlines.gpkg --train-labels labels_train.tif --output proxy_ablation.csv
~~~

The ablation fits balanced logistic models to RGB, derived features, and their combination using the same interior and nearby-background proxy samples as label refinement. Five spatial groups provide held-out predictions. The CSV records fold and pooled AUC, balanced log loss and balanced Brier score. Add `--exclude-clipped` to repeat the comparison after excluding sampled pixels with any channel at 0 or 255. The sample labels remain provisional and spatial folds can share local conditions.

In the five-site study, RGB plus derived features had slightly higher pooled proxy AUC than RGB alone at all sites. The gains ranged from approximately 0.002 to 0.017. The comparison was repeated without channel-endpoint pixels and the direction remained positive at each site. These results describe proxy discrimination. They do not establish a gain in U-Net detection accuracy or probability calibration. In particular, 28.1% of sampled Sycan wood pixels were white in all three channels. Review image coverage and clipping before interpreting these peaks or using them for training.

## Training and blended inference commands

Create a version 1 dataset manifest with a training scene that points to the image and `labels_shape_pass_train.tif`, and mark its `label_source` as `pseudo`. See the existing CNN dataset format in the project documentation. The study settings can be requested explicitly.

~~~powershell
deadwoodai cnn train --dataset dataset.json --output model --pseudo-only --tile-size 128 --max-tiles 2000 --epochs 20 --batch-size 4 --seed 32 --feature-recipe rgb --device cuda
deadwoodai cnn predict --input rgb.tif --checkpoint model/last_model.pt --output wood_probability_blended.tif --tile-size 256 --stride 192 --halo 64 --device cuda
~~~

Omit `--stride` to use the existing nonblended prediction mode. Cosine blending reduces tile-edge discontinuities. Softmax scores remain uncalibrated.
