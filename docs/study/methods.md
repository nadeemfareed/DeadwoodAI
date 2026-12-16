# Study processing methods

## Extent and inputs

The study used RGB orthomosaics at ten primary sites. The five legacy sites used their full valid RGB footprints for inference and GIS processing, with selected crops for training labels. The five publication sites used documented study windows. The paired ALS-derived and UAS orthophotos were processed over their common footprint as a supplementary comparison. No point clouds were processed. Caore and Molina have approximate georeferencing that requires independent verification.

## SAM proposals and labels

SAM ViT-H generated proposals from contrast-enhanced RGB imagery. Per-channel 1st–99th percentile clipping, gamma 1.2 and CLAHE were used. Automatic segmentation used 1,024-pixel tiles, 256-pixel overlap, 32 points per side, predicted IoU 0.65, stability 0.75, box NMS 0.90 and a minimum mask region of 40 pixels. Geometric filtering selected candidates with a minimum area of 0.5 m², minimum length of 1 m, maximum width of 2.5 m, and minimum length-to-width and elongation ratios of 6.

Three pseudo-label schemes were retained. The reported U-Net used the RGB-distribution-refined scheme. A balanced regularized logistic model used RGB, chromaticity, excess green, VARI, NGBDI and brightness to refine candidate cores against provisional background. Spatial cross-fitting used 50 m cells where both classes were available. Centerline seeds required a proxy score of at least 0.35 and growth inside candidates required at least 0.55. A guarded background ring supplied provisional negatives. Other pixels and the eastern 20% of the training crop were marked unknown.

## U-Net and GIS products

A compact U-Net was fitted separately at each site using the RGB pseudo-labels. Encoder widths were 16, 32, 64 and 128 channels with group normalization, ReLU and bilinear upsampling. Training used 128 × 128-pixel patches, batch size 4, 20 epochs, AdamW at 0.001 and masked class-balanced generalized cross-entropy with q = 0.7 and positive weight 0.5. A seeded selection limited training to 2,000 labeled patches. Unknown pixels contributed no loss. Independent validation and calibration were unavailable.

Inference used 256-pixel cores, a 192-pixel stride and 64 pixels of context. Overlapping predictions were blended with normalized cosine weights. The continuous wood score is uncalibrated. Site-specific Fisher–Jenks breaks were calculated from a 2,048-bin score histogram with the lowest of four groups omitted from the three-class display. These classes differ from the fixed intervals used in example panels.

Binary masks at 0.35 and 0.20 supported GIS extraction and threshold sensitivity. Eight-connected components were polygonized and attributed with score and RGB summaries. Conservative geometric screening and junction-aware splitting produced refined polygons and centerlines. Splits that failed coverage checks retained the original polygon for review. Feature counts and geometry depend on filtering and splitting and cannot automatically be interpreted as numbers or dimensions of biological logs.

## Scale analysis

Continuous scores were aggregated to aligned 10, 20 and 30 m grids using source-pixel and cell intersection areas. Outputs retain valid coverage, area-weighted mean score and fractions of valid area at or above 0.20, 0.35, 0.50 and 0.75. Spatial variation and hotspot persistence were compared on common eligible support. Sensitivity checks varied grid origin and minimum valid coverage. Adjacent cells are spatially dependent. No satellite time series, measured wood volume or avalanche protection estimates were included.

## Relationship to the software

The [single-image workflow](../../README.md#run-the-complete-workflow) implements SAM, pseudo-label training, U-Net inference and GIS refinement. It has its own versioned profiles and defaults. The study also used historical, site-specific RGB label refinement, different inference tiling and additional scale-analysis scripts. The installed command should not be assumed to reproduce the archived study exactly. The repository also provides separate [RGB-guided label refinement commands](../rgb_pseudolabel_refinement.md). Historical run scripts and per-site products remain in the study archive.

## References

- [Bührle et al. (2026)](https://doi.org/10.1016/j.ecolind.2026.115505) and the associated datasets [Franza](https://doi.org/10.5281/zenodo.19485391), [Col di Lana and Kals](https://doi.org/10.5281/zenodo.19681140), and [Caore and Molina](https://doi.org/10.5281/zenodo.20185048)
- [Segment Anything](https://openaccess.thecvf.com/content/ICCV2023/papers/Kirillov_Segment_Anything_ICCV_2023_paper.pdf)
- [U-Net](https://arxiv.org/abs/1505.04597)
- [Generalized cross-entropy loss](https://papers.nips.cc/paper/2018/hash/f2925f97bc13ad2852a7a551802feea0-Abstract.html)
