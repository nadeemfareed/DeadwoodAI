# Manual benchmarking clips

Prepare three spatially distinct, georeferenced clips per site for manual comparison of SAM and U-Net products.

Create a JSON manifest with a "sites" array. Each entry contains "site", "rgb" and "score" paths. Optional "sam", "unet" and "unet_raw" paths point to polygon layers. RGB must be uint8 with its first three bands in RGB order, on exactly the score grid. Use a north-up projected CRS in metres.

    python -m deadwoodai.assessment.clips --manifest sites.json --output benchmarking

The default window is approximately 50 by 50 metres, rounded to native pixels. Candidate windows lie on a 25 m lattice. Windows with less than 99.9% valid score coverage are excluded. Candidates are ranked within each site by mean score on an approximately 0.25 m average-resampled overview. A seeded shuffle selects one non-overlapping window from each third. Ties are ordered by row and column. The index records each score, extent, coverage and seed. The levels are relative to each site and are not calibrated probabilities or fixed regional thresholds. The pixel-level display uses 0.20 and 0.75.

Each site and level contains RGB, continuous scores, a three-level score raster and any supplied clipped polygon layers. Polygon intersections are clipped to the window, with invalid geometries repaired for clipping. No independent reference labels or accuracy estimates are generated. These selected clips are useful for manual assessment and do not support unbiased site-wide accuracy estimates by themselves.
