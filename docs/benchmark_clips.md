# Manual benchmarking clips

Prepare three spatially distinct, georeferenced clips per site for manual comparison of SAM and U-Net products.

Create a JSON manifest with a "sites" array. Each entry contains "site", "rgb" and "score" paths. RGB must be uint8 with its first three bands in RGB order, on exactly the score grid. Use a north-up projected CRS in metres.

Optional polygon paths are "sam", "sam_candidates", "sam_selected", "sam_straightened", "unet", "unet_raw", "unet_raw020" and "unet_straightened". The "sam" and "unet" paths represent the selected merged polygons. The "unet_raw" path represents the 0.35 threshold. Optional line paths are "sam_centerlines" and "unet_centerlines". Optional categorical raster paths are "classes", "mask020" and "mask035". They must share the score grid. The optional "class_report" path is copied as the site-level Jenks break report.

    python -m deadwoodai.assessment.clips --manifest sites.json --output benchmarking

The default window is approximately 50 by 50 metres, rounded to native pixels. Candidate windows lie on a 25 m lattice. Windows with less than 99.9% valid score coverage are excluded. Candidates are ranked within each site by mean score on an approximately 0.25 m average-resampled overview. A seeded shuffle selects one non-overlapping window from each third. Ties are ordered by row and column. The index records each score, extent, coverage and seed. The levels are relative to each site and are not calibrated probabilities or fixed regional thresholds. The pixel-level display uses 0.20 and 0.75.

Each site and level contains RGB, continuous scores, a three-level score raster and any supplied clipped stage products. Vector outputs are ESRI shapefiles for direct GIS drag and drop. Keep the matching .dbf, .shx, .prj and .cpg files beside each .shp. A .fields.json file records renamed fields when a name exceeds the DBF limit. Empty layers are retained.

Polygon intersections are clipped to the window, with invalid geometries repaired for clipping. Centerlines are clipped to the same window. Features crossing a clip boundary may be truncated. No independent reference labels or accuracy estimates are generated. These selected clips are useful for manual assessment and do not support unbiased site-wide accuracy estimates by themselves.
