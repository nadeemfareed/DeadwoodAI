import json

import numpy as np
import rasterio
from rasterio.transform import from_origin

from scripts.assess_rgb_greenness import assess, rgb_indices


def test_green_and_white_indices():
    rgb = np.array([[[100, 255]], [[200, 255]], [[100, 255]]], dtype="uint8")
    gli, ngrdi, exg, _ = rgb_indices(rgb)
    assert gli[0, 0] > .05 and ngrdi[0, 0] > .05 and exg[0, 0] > .05
    assert gli[0, 1] == ngrdi[0, 1] == exg[0, 1] == 0


def test_context_flags_white_pixel_without_modifying_scores(tmp_path):
    common = dict(driver="GTiff", width=16, height=16, crs="EPSG:26912",
                  transform=from_origin(100, 200, .1, .1))
    p = np.full((16, 16), .8, dtype="float32")
    p[0, 0] = np.nan
    with rasterio.open(tmp_path/"p.tif", "w", count=1, dtype="float32", nodata=np.nan,
                       **common) as dst:
        dst.write(p, 1)
    rgb = np.empty((3, 16, 16), dtype="uint8")
    rgb[0], rgb[1], rgb[2] = 100, 200, 100
    rgb[:, 8, 8] = 255
    with rasterio.open(tmp_path/"rgb.tif", "w", count=3, dtype="uint8", **common) as dst:
        dst.write(rgb)
    (tmp_path/"classification.json").write_text(json.dumps({"thresholds": {"binary": .6}}))
    report = assess(tmp_path/"p.tif", tmp_path/"rgb.tif", tmp_path/"classification.json",
                    tmp_path/"out")
    with rasterio.open(tmp_path/"out/bright_green_flags.tif") as src:
        flags = src.read(1)
    assert flags[8, 8] == 2 and flags[0, 0] == 255
    assert report["high_score_pixels"] == 255
    with rasterio.open(tmp_path/"p.tif") as src:
        assert np.array_equal(src.read(1), p, equal_nan=True)
