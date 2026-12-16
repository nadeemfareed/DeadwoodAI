# Study sites and imagery

**Table 1.** Primary sites and imagery used in the RGB analysis. Coordinates approximate the centers of the processed windows. Area is valid processed coverage and does not represent the full forest. Study IDs connect the table to the exported analysis files.

| Study ID | Country | Location | Coordinates (WGS84) | Acquisition date | UAV / sensor | Native GSD (cm) | Processed pixel size (cm) | Area (ha) |
|---|---|---|---|---|---|---:|---:|---:|
| TH_A | USA | Tate’s Hell State Forest, Florida | 29.962° N, 84.535° W | Jan. 2020* | DJI Zenmuse X3 / FC350* | 5.00* | 5.00 | 8.31 |
| Lubrecht_RGB | USA | Lubrecht Experimental Forest, Montana | 46.897° N, 113.433° W | May 2019* | DJI Zenmuse X3 / FC350* | 3.69* | 3.69 | 17.06 |
| 6b3 | USA | Taylor Creek, Lake Tahoe, California | 38.934° N, 120.056° W | July 2017* | DJI Phantom 4 Pro / Advanced* | 3.31* | 3.31 | 131.04 |
| Sycan_Grass | USA | Sycan Marsh Preserve, Oregon | 42.855° N, 121.166° W | Sept. 2019* | DJI Zenmuse X3 / FC350* | 4.68* | 4.68 | 8.91 |
| 5cd | Canada | Valemount–Crooked Creek, British Columbia | 52.860° N, 119.326° W | 11 May 2019* | DJI FC220* | 6.58* | 6.58 | 25.14 |
| Franza | Italy | Franza, Veneto | 46.491° N, 11.977° E | 26 Oct. 2019 | DJI Phantom 4 / FC6310 | 2.12 | 2.12 | 2.63 |
| Lana | Italy | Col di Lana, Veneto | 46.486° N, 11.964° E | 15 Sept. 2020† | DJI Phantom 4 / FC6310 | 2.32 | 2.32 | 2.63 |
| Kals | Austria | Kals am Großglockner, Tyrol | 46.996° N, 12.625° E | 27 Oct. 2021 | DJI Mavic 2 Pro | 1.75 | 4.00 | 2.74 |
| Caore | Italy | Malga Caore, Trentino | ≈46.233° N, 11.463° E | Oct. 2024 | Orthophoto, RGB camera unconfirmed‡ | — | ≈3.50§ | ≈2.63 |
| Molina | Italy | Molina, Trentino | ≈46.269° N, 11.424° E | Oct. 2024 | Orthophoto, RGB camera unconfirmed‡ | — | ≈3.50§ | ≈2.63 |

**Metadata note.** Acquisition dates, sensors and native GSD for the first five sites were retained from the earlier study table. Confirm the source metadata before publication. Sycan’s 8.91 ha is valid coverage, while the earlier 8.99 ha described its bounding rectangle.

† The local Col di Lana raster and report are dated 15 September 2020. The overview caption in [Bührle et al. (2026)](https://doi.org/10.1016/j.ecolind.2026.115505) labels its displayed orthophoto October 2020. Confirm the date for this raster.

‡ The [Caore and Molina dataset](https://doi.org/10.5281/zenodo.20185048) provides orthophoto JPEGs. The associated surveys are identified as Riegl miniVUX in Bührle et al. The RGB camera provenance of the JPEGs is unconfirmed. Only the orthophotos were processed.

§ The 3.50 cm grid was assumed during preparation and is not a verified native GSD. Coordinates were assigned approximately from published bounds and require independent georeferencing checks. Areas are approximate for the same reason.

## Supplementary imagery

The Lubrecht multispectral dataset was not a separate primary run in this RGB analysis. The ALS-labelled and UAS-labelled orthophotos cover the same approximately 2.40 ha common area and form one supplementary paired comparison. Their acquisition metadata and sensor provenance require confirmation.

## Sources

The table combines the earlier site metadata, local photogrammetry reports and the [processed-area summary](data/site_mapped_density.csv). Published site information is available in [Bührle et al. (2026)](https://doi.org/10.1016/j.ecolind.2026.115505) and the [Franza](https://doi.org/10.5281/zenodo.19485391), [Col di Lana and Kals](https://doi.org/10.5281/zenodo.19681140), and [Caore and Molina](https://doi.org/10.5281/zenodo.20185048) datasets.
