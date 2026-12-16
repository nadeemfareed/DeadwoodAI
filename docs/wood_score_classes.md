# Wood-score distribution and classes

The automated workflow exports a separate Fisher-Jenks classification under `cnn/score_classes/`. It groups a 2,048-bin histogram into four classes. Code 0 is the lowest-score group, codes 1-3 are low, medium and high, and 255 is nodata. Fixed breaks are recorded in the report when fewer than four bins are occupied.

## Standalone valley classifier

The optional classifier retains a view of the complete U-Net score raster and exports a three-class raster and a binary wood-candidate raster. It uses all valid native-grid pixels, including background. It does not use reference labels or change the source scores.

~~~powershell
python scripts/classify_wood_scores.py --probability wood_probability.tif --output score_classes --name Site
~~~

Outputs include a complete-score VRT, class GeoTIFFs, histogram CSV, distribution plot and a JSON report. The VRT references the original GeoTIFF and requires it to remain available. Class codes are 0 low, 1 medium, 2 high, and 255 no-data. The binary raster uses 0 below the split and 1 at or above it.

## Threshold selection

The default histogram has 512 equal-width bins on [0, 1]. A Gaussian filter with a standard deviation of four bins smooths the histogram only. The algorithm finds the largest smoothed bin in each half of the score range and the minimum between them. A valley is accepted when the peaks are separated by at least one quarter of the range, the minimum is interior, both peaks are at least twice the minimum, and each side contains at least 0.1% of pixels.

The binary split uses the center of the minimum bin. The medium class covers the contiguous valley bins whose smoothed counts are at most 1.5 times the minimum. The low and high classes lie below and above that interval. These are operational choices. The report records the thresholds and whether a valley was accepted.

If the criteria fail, the method uses an Otsu split and a provisional band of ±0.05, clipped to [0, 1]. A histogram with only one occupied bin cannot be split.

## Interpretation

Scores are uncalibrated and the histogram includes background. Low, medium and high describe model scores. A valley can arise from sigmoid saturation or the predominance of background. Independent visual reference plots are needed to assess whether a split improves wood detection. Compare the binary and three-class products against the complete raster and report missed logs and false positives.
