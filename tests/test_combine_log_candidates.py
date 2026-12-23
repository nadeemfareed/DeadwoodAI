import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from deadwoodai.post.combine_log_candidates import combine_logs, representatives


def test_overlap_groups_keep_largest_and_prefer_unet_on_ties():
    sam = gpd.GeoDataFrame(geometry=[box(0, 0, 4, 1), box(10, 0, 14, 1)], crs=32632)
    unet = gpd.GeoDataFrame(
        geometry=[box(1, 0, 5, 1), box(10, 0, 14, 1), box(20, 0, 22, 1)], crs=32632
    )
    _, rep, winners, counts = representatives(sam, unet)
    assert set(winners) == {2, 3, 4}
    assert rep.tolist() == [2, 3, 2, 3, 4]
    assert counts == {"cross_links": 2, "sam_links": 0}


def test_combined_files(tmp_path):
    crs = "EPSG:32632"
    sam = gpd.GeoDataFrame(
        {"log_id": [1]}, geometry=[box(500000, 5199999, 500004, 5200000)], crs=crs
    )
    unet = gpd.GeoDataFrame(
        {"poly_id": [2], "p_mean": [0.9]}, geometry=[box(500000, 5199999, 500005, 5200000)], crs=crs
    )
    sam.to_file(tmp_path / "sam.shp")
    unet.to_file(tmp_path / "unet.shp")
    with rasterio.open(
        tmp_path / "score.tif",
        "w",
        driver="GTiff",
        width=10,
        height=10,
        count=1,
        dtype="float32",
        crs=crs,
        transform=from_origin(500000, 5200000, 1, 1),
    ) as dst:
        dst.write(np.ones((10, 10), dtype="float32"), 1)
    result = combine_logs(
        tmp_path / "sam.shp", tmp_path / "unet.shp", tmp_path / "score.tif", tmp_path / "out"
    )
    assert result["combined"] == result["kept_unet"] == 1
    polygons = gpd.read_file(tmp_path / "out" / "polygons.shp")
    assert polygons.iloc[0].source == "UNET"
    assert len(gpd.read_file(tmp_path / "out" / "centerlines.shp")) == 1
