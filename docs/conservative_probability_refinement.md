# Conservative wood-score cleanup

The optional cleanup keeps the raw U-Net score raster and writes a separate GeoTIFF. It removes very low scores and isolated low-score speckles. It uses no RGB indices and performs no smoothing, gap filling or score increases.

~~~powershell
deadwoodai cnn refine-probability --probability wood_probability_raw.tif --output wood_probability_refined.tif --report refinement_report.json --zero-below 0.03 --support-score 0.10 --radius-m 0.12 --min-support-pixels 4
~~~

Scores at or below 0.03 become zero. Scores between 0.03 and 0.10 become zero only when the square neighborhood contains no score at or above 0.10 and fewer than four pixels above 0.03. All scores at or above 0.10 and retained lower scores keep their original values. The neighborhood half-width is rounded up to whole pixels in each direction. No-data pixels remain no-data.

The input must be a float32 score GeoTIFF on a north-up, metre-based projected grid. The report records the parameters, counts and areas at several thresholds. The operation is optional and does not change the default prediction workflow.

The Lubrecht study pass preserved all 11,249,482 pixels scoring at least 0.10. The result retains the original areas at thresholds 0.10, 0.35, 0.50, 0.70 and 0.80. A low score can still belong to a real log. High-score false positives remain for review. The cleanup does not establish detection accuracy or calibrate the scores.
