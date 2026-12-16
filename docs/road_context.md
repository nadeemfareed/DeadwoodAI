# Road context for wood predictions

Road centerlines can identify places where bright road surfaces may resemble wood. A buffer is a spatial review layer. Road width, position and mapping completeness vary, and real wood can occur on or beside roads. Retain the raw U-Net scores and validate any proposed exclusion against imagery and independent reference plots.

## Open road sources

| Source | Coverage and access | Use for this study |
| --- | --- | --- |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) / [Geofabrik extracts](https://download.geofabrik.de/) | Global community mapping, ODbL. Download regional PBF, shapefile or GeoPackage extracts where offered. | First global source to check for local roads and tracks. Coverage varies. |
| [Overture Maps Transportation](https://docs.overturemaps.org/guides/transportation/) | Global segments, downloadable by bounding box. Transportation is ODbL and includes OSM and other sources. | Useful second source; overlaps with OSM. |
| [GRIP4](https://www.globio.info/download-grip-dataset) | Global and regional road vectors, CC0. | Regional context and cross-checking. Verify local alignment before applying buffers. |
| [NASA SEDAC gROADS v1](https://doi.org/10.7927/H4VD6WCT) | Global compilation with dates ranging from the 1980s to 2010 and variable accuracy. Check country-specific terms. | Historical context. Avoid assuming pixel-level alignment. |
| [USGS National Transportation Dataset](https://www.usgs.gov/the-national-map-data-delivery/gis-data-download) | US roads and other transportation features through The National Map. | Check alongside OSM for US sites. |
| [US Forest Service National Forest System Roads](https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_RoadBasic_01/MapServer/0) | US Forest Service road segments with attributes. | Useful on relevant Forest Service lands. Coverage does not imply all roads on private land are mapped. |
| [US Census TIGER/Line roads](https://www.census.gov/cgi-bin/geo/shapefiles/index.php?layergroup=Roads&year=2024) | US road segments by release. | Supplementary road context; verify against local imagery. |

## Build a review mask

Use a line layer containing the roads of interest. For OSM extracts, select road and track classes and review the attributes before running the command. The script accepts any vector format supported by Fiona.

~~~powershell
python scripts/build_road_context.py --probability wood_probability_raw.tif --roads roads.gpkg --layer roads --buffer-m 5 --output road_context
~~~

The buffer distance is a half-width in metres. Five metres is an exploratory value, and road width and positional error should guide adjustments. The output includes a raster aligned to the probability grid, centerlines and buffer polygons in WGS84, and a report. Raster values are 1 inside a mapped buffer, 0 outside, and 255 for probability-raster no-data. A zero can include unmapped roads. No wood scores are changed.

Overlay the buffer on the original orthomosaic and inspect road segments before using the mask. Brightness and low greenness can provide additional evidence, although exposed wood can have similar values. Compare unmasked and masked predictions on independent plots and report any lost true logs.
