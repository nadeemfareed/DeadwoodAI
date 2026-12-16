# Descriptive study results

The ten primary sites cover approximately 2.63 to 131.04 ha of valid processed imagery per site. The [mapped quantities](data/site_mapped_density.csv) describe the refined U-Net features and score threshold coverage. Polygon area sums can include overlaps. Polygon counts and centerline lengths are processing outputs and can change with splitting and filtering.

Across ten sites, the area-weighted spatial standard deviation of cell-mean scores decreased by a median of 41.8% from 10 m to 30 m, with a range of 18.7% to 53.8%. This describes spatial averaging. On the aligned grid, the highest-scoring 20% of 30 m area captured a median of 44.8% of the highest-scoring 10 m area, with a range of 34.3% to 52.7%. Both rankings used the same eligible footprint.

Across sites with nonzero area at or above 0.35, a median of 92.1% of that area also met 0.50, with a range of 87.0% to 95.3%. This is a score-threshold sensitivity result. The thresholds do not establish an optimal cutoff or measured wood cover.

The supplementary paired orthophotos had a Spearman correlation of −0.042 across 209 matched 10 m cells with at least 95% valid coverage in both images. Separate model fits and differences in imagery prevent attributing the result to sensor alone.

## Timing

[Processing time estimates](data/processing_times.csv) are reconstructed stage spans from file timestamps and manifests. They can include waiting, retries and writes. Stage spans may overlap and should not be added. Blank values marked unavailable indicate inconsistent timestamps. The overall span includes gaps. Future runs should record stage start and end times with a monotonic clock.

## Interpretation

The site-specific scores are uncalibrated. SAM proposals supplied training pseudo-labels, so agreement between SAM and U-Net does not establish independent accuracy. Detection accuracy, true wood cover, volume and decay-class distributions require appropriate independent reference observations. Benchmark quantification remains pending until the clips are reviewed.
