import json
import subprocess
import sys
from pathlib import Path

import fiona
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, mapping


def test_review_mask_aligns_and_preserves_nodata(tmp_path):
    probability = tmp_path / "probability.tif"
    roads = tmp_path / "roads.gpkg"
    output = tmp_path / "context"
    data = np.ones((20, 20), dtype="float32")
    data[0, 0] = -9999
    with rasterio.open(probability, "w", driver="GTiff", width=20, height=20, count=1,
                       dtype="float32", crs="EPSG:26912", transform=from_origin(100, 200, 1, 1),
                       nodata=-9999) as dst:
        dst.write(data, 1)
    with fiona.open(roads, "w", driver="GPKG", layer="roads", crs="EPSG:26912",
                    schema={"geometry": "LineString", "properties": {"name": "str"}}) as dst:
        dst.write({"geometry": mapping(LineString([(90, 190), (130, 190)])),
                   "properties": {"name": "test"}})
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_road_context.py"
    subprocess.run([sys.executable, str(script), "--probability", str(probability),
                    "--roads", str(roads), "--layer", "roads", "--buffer-m", "2",
                    "--output", str(output)], check=True)
    with rasterio.open(probability) as src, rasterio.open(output / "road_buffer_mask.tif") as mask:
        values = mask.read(1)
        assert mask.transform == src.transform and mask.crs == src.crs
        assert values[0, 0] == 255
        assert np.count_nonzero(values == 1) == 80
    report = json.loads((output / "road_context_report.json").read_text())
    assert report["mapped_segments"] == 1 and report["road_pixels"] == 80
