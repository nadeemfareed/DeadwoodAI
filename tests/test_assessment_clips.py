"""Tests for the manual benchmarking clip exporter."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin

from deadwoodai.assessment.clips import candidates, prepare, select_windows


class ClipExportTest(unittest.TestCase):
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
