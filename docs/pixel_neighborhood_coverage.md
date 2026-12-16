# Pixel coverage and local continuity

Use a continuous U-Net score raster to summarize score-weighted area and thresholded pixel area. Score-weighted area is the sum of scores multiplied by pixel area. Scores are uncalibrated, so this is not an independently verified wood area.

Neighborhood analysis averages scores onto a metric grid, identifies eight-connected components, and measures local support. It can propose links between nearby aligned fragments without filling gaps or changing source scores. Grid size, threshold and maximum gap affect the result.

~~~powershell
deadwoodai assess coverage --probability probability.tif --output coverage.json
deadwoodai assess compare-coverage --raster initial=initial_probability.tif --raster distribution=distribution_probability.tif --raster strict=strict_probability.tif --output comparison.json
~~~

Use matching raster grids and valid extents. See `deadwoodai assess coverage --help` for options. Crop large rasters or increase the analysis grid size when the grid exceeds the cell limit. Comparisons describe score coverage and continuity, not independently validated detection accuracy.
