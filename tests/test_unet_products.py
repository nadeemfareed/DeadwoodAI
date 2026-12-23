import json

import fiona
import numpy as np
import rasterio
from rasterio.transform import from_origin

from deadwoodai.post.unet_products import export_unet_products


def test_pools_logs_and_tile_seams(tmp_path):
    score = np.zeros((100, 100), dtype="float32")
    score[20:24, 10:85] = 0.9
    score[60:62, 60:62] = 0.8
    score[80, 10] = 0.5
    score[70, 20] = 0.9
    score[71, 21] = 0.9  # diagonal contact across an eight-connected component
    path = tmp_path / "score.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=100,
        height=100,
        count=1,
        dtype="float32",
        crs="EPSG:32632",
        transform=from_origin(500000, 5200000, 0.1, 0.1),
    ) as dst:
        dst.write(score, 1)
    a = export_unet_products(path, tmp_path / "a", tile_size=16)
    b = export_unet_products(path, tmp_path / "b", tile_size=100)
    assert a["threshold_pixels"] == b["threshold_pixels"] == 306
    assert a["polygon_pixels"] == b["polygon_pixels"] == 306
    assert a["components"] == b["components"] == 3
    assert a["logs"] == b["logs"] == 1
    with fiona.open(tmp_path / "a" / "logs_Unet.shp") as logs:
        assert len(logs) == 1
        assert next(iter(logs)).properties["lw_ratio"] > 6
    with fiona.open(tmp_path / "a" / "logs_Unet_centerlines.shp") as lines:
        assert len(lines) == 1
    assert json.loads((tmp_path / "a" / "manifest.json").read_text())["comparison"] == ">"
