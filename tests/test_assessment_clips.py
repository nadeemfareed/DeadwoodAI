"""Tests for the manual benchmarking clip exporter."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import rasterio
import fiona
from rasterio.transform import from_origin
from rasterio.windows import Window
from shapely.geometry import LineString, box, mapping, shape

from deadwoodai.assessment.clips import candidates, clip_lines, clip_polygons, clip_raster, prepare, select_windows


class ClipExportTest(unittest.TestCase):
    def test_stage_clips(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            crs = rasterio.crs.CRS.from_epsg(32632)
            with fiona.open(root/"source.gpkg", "w", driver="GPKG", crs_wkt=crs.to_wkt(),
                            schema={"geometry": "LineString", "properties": {"id": "int"}}) as dst:
                dst.write({"geometry": mapping(LineString([(-1, 1), (3, 1)])),
                           "properties": {"id": 7}})
            clip_lines(root/"source.gpkg", (0, 0, 2, 2), crs, root/"lines.gpkg")
            with fiona.open(root/"lines.gpkg", layer="lines") as src:
                feature = next(iter(src))
                self.assertEqual(feature["properties"]["id"], 7)
                self.assertEqual(shape(feature["geometry"]).length, 2)
            clip_lines(root/"source.gpkg", (10, 10, 12, 12), crs, root/"empty.gpkg")
            with fiona.open(root/"empty.gpkg", layer="lines") as src:
                self.assertEqual(len(src), 0)
            clip_lines(root/"source.gpkg", (0, 0, 2, 2), crs, root/"lines.shp")
            with fiona.open(root/"lines.shp") as src:
                self.assertEqual(shape(next(iter(src))["geometry"]).length, 2)
            with fiona.open(root/"poly.gpkg", "w", driver="GPKG", crs_wkt=crs.to_wkt(),
                            schema={"geometry": "Polygon", "properties": {"candidate_id": "int"}}) as dst:
                dst.write({"geometry": mapping(box(-1, -1, 1, 1)), "properties": {"candidate_id": 9}})
            clip_polygons(root/"poly.gpkg", (0, 0, 2, 2), crs, root/"poly.shp")
            with fiona.open(root/"poly.shp") as src:
                feature = next(iter(src))
                self.assertEqual(feature["properties"]["cand_id"], 9)
                self.assertEqual(shape(feature["geometry"]).area, 1)
            self.assertTrue((root/"poly.fields.json").exists())
            profile = dict(driver="GTiff", width=4, height=4, count=1, dtype="uint8",
                           crs=crs, transform=from_origin(0, 4, 1, 1), nodata=255)
            with rasterio.open(root/"stage.tif", "w", **profile) as dst:
                dst.write(np.ones((4, 4), dtype="uint8"), 1)
            with rasterio.open(root/"stage.tif") as score:
                clip_raster(root/"stage.tif", score, Window(1, 1, 2, 2),
                            np.ones((2, 2), dtype=bool), root/"clip.tif")
            with rasterio.open(root/"clip.tif") as src:
                self.assertEqual(src.shape, (2, 2))
                self.assertEqual(src.transform, from_origin(1, 3, 1, 1))
                self.assertEqual(src.nodata, 255)

    def test_clip_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            transform = from_origin(500000, 5100000, 1, 1)
            profile = dict(driver="GTiff", width=150, height=150, crs="EPSG:32632",
                           transform=transform)
            scores = np.repeat(np.array([0.05, 0.5, 0.95], "float32"), 50)
            scores = np.broadcast_to(scores, (150, 150)).copy()
            with rasterio.open(root/"score.tif", "w", count=1, dtype="float32", nodata=np.nan,
                               **profile) as dst:
                dst.write(scores, 1)
            with rasterio.open(root/"rgb.tif", "w", count=3, dtype="uint8", **profile) as dst:
                dst.write(np.full((3, 150, 150), 80, "uint8"))
            manifest = root/"sites.json"
            manifest.write_text(json.dumps({"sites": [{"site": "test", "rgb": "rgb.tif",
                                                        "score": "score.tif"}]}))
            with rasterio.open(root/"score.tif") as src:
                groups = candidates(src, size_m=25, stride_m=25)
                a = select_windows(src, groups, 12)
                self.assertEqual(a, select_windows(src, groups, 12))
                self.assertEqual(set(a), {"low", "medium", "high"})
            rows = prepare(manifest, root/"out", size_m=25, stride_m=25, seed=12)
            self.assertEqual(len(rows), 3)
            self.assertLess(rows[0]["overview_mean_score"], rows[-1]["overview_mean_score"])
            with rasterio.open(root/"out/test/low/rgb.tif") as rgb, \
                    rasterio.open(root/"out/test/low/wood_score.tif") as score:
                self.assertEqual(rgb.transform, score.transform)
                self.assertEqual(rgb.shape, (25, 25))
            with self.assertRaises(FileExistsError):
                prepare(manifest, root/"out", size_m=25)


if __name__ == "__main__":
    unittest.main()
