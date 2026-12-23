# Log-density review plots

The benchmark selects three non-overlapping, approximately 50 m × 50 m plots per site. Selection uses the centroid count of the combined, deduplicated SAM–U-Net log candidates. Distinct observed counts are divided into three ordered groups within each site. A seeded draw selects one plot per group. Plots must have at least 99% valid score and SAM-input coverage at native resolution. A coarse coverage screen is applied first.

Counts and groups are site-specific. The index gives each selected count, density per hectare, area and coverage. The count describes mapped candidates whose centroids fall inside the plot. Clipped layers may also contain features crossing the boundary. Sampling from model outputs can bias evaluation. Use independent visual references to assign TP, FP and FN.

## Products

Each plot contains the continuous uncalibrated U-Net score, the site-specific Jenks score-class raster, SAM–GIS merged log polygons and centerlines, U-Net log polygons and centerlines, U-Net pools, and combined candidates and centerlines. The site folder includes class breaks and a full-site class raster. The legacy class raster uses 1 for low, 2 for medium and 3 for high. Code 0 is the omitted lowest-score group or nodata. These score classes differ from the density strata used to select plots.

The U-Net pool layer contains connected components above 0.50. The log layer is the geometry-screened subset. Scores and candidates are model outputs. The review sheet is blank until a person checks the RGB imagery and matches visible fallen stems.

The full workflow exports `cnn/unet_products_t050/` when refinement is enabled.
`deadwood_pools_UNet.gpkg` preserves every eight-connected component above
0.50. Components crossing processing tiles are reconciled before measurement.
`logs_Unet.shp` uses the SAM profile with area ≥0.5 m², length ≥1 m, width
≤2.5 m, length/width ≥6 and compactness ≤0.30. The profile also screens
oversized features and rectangular artifacts. `logs_Unet_centerlines.shp`
contains native-grid skeletons where available, with clipped major-axis
fallbacks. The manifest records the centerline method counts.

The workflow also writes `outputs/combined_logs_t050/`. Overlap groups with
intersection area at least 70% of the smaller polygon retain the largest
original candidate, with U-Net preferred for exact ties. The link table records
which candidates were consolidated. These links are geometric matches.

The same products can be generated from an existing score raster.

~~~powershell
python -m deadwoodai.post.unet_products --score wood_probability.tif --output new_unet_products
~~~

## Reproduce

Prepare a JSON configuration with one entry per site. Paths can be absolute or relative to the configuration file. See [the example](../configs/log_density.example.json). The score, RGB and class raster must share a projected metre grid. The SAM input must align to the score grid. Vector inputs can use another CRS.

~~~powershell
python -m deadwoodai.assessment.log_density --config sites.json --output new_benchmarks
python scripts/validate_log_density_benchmarks.py --root new_benchmarks
~~~

An interrupted run can reuse completed site folders with --resume. Inspect any incomplete site folder before retrying. The seed defaults to 20261216 and can be set with --seed.

To build QGIS projects, run the following with a Python environment that provides qgis.core.

~~~powershell
python scripts/build_log_density_qgis.py --root new_benchmarks
~~~

## Local benchmark products

Generated benchmark data remain local. To restore RGB clips from aligned original mosaics, supply a site-to-RGB configuration and run

~~~powershell
python scripts/restore_benchmark_rgb.py --root new_benchmarks --config sites.json
python scripts/build_log_density_qgis.py --root new_benchmarks
~~~

The restore configuration only needs site and rgb fields. The original RGB mosaic must match the source score grid. Existing RGB clips are never overwritten.
