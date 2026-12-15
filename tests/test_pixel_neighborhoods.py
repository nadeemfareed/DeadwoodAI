import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from deadwoodai.assessment.pixel_neighborhoods import neighborhood_summary, score_coverage
from deadwoodai.assessment.raster_coverage import summarize_raster, compare_rasters


def test_aligned_fragments_remain_separate_and_can_be_linked():
    a = np.zeros((30, 50), dtype=np.float32)
    a[14:16, 3:17] = .9
    a[14:16, 22:36] = .9
    a[14, 40] = .9
    result = neighborhood_summary(a, .25, max_gap_m=2)
    assert result["components"] == 3
    assert result["proposed_links"] == 2
    assert result["linked_components"] == 3
    assert np.count_nonzero(a >= .35) == 57


def test_cross_direction_gap_is_not_linked():
    a = np.zeros((40, 40), dtype=np.float32)
    a[10, 2:14] = .8
    a[18:32, 20] = .8
    assert neighborhood_summary(a, .25, max_gap_m=3)["proposed_links"] == 0


def test_native_coverage_and_nodata(tmp_path):
    a = np.array([[.8, .4], [0, np.nan]], dtype="float32")
    assert score_coverage(a, .25)["area_ge_0.5_m2"] == .25
    p = tmp_path / "scores.tif"
    with rasterio.open(p, "w", driver="GTiff", width=2, height=2, count=1,
                       dtype="float32", crs="EPSG:26912", transform=from_origin(0, 1, .5, .5),
                       nodata=np.nan) as dst:
        dst.write(a, 1)
    result = summarize_raster(p, analysis_grid_m=.5)
    assert result["valid_area_m2"] == .75
    assert result["threshold_area_m2"] == .5
    assert result["score_weighted_area_m2"] == pytest.approx(.3)
    with pytest.raises(ValueError):
        summarize_raster(p, analysis_grid_m=0)


def test_comparison_requires_same_grid_and_valid_pixels(tmp_path):
    def write(name, a):
        p = tmp_path / name
        with rasterio.open(p, "w", driver="GTiff", width=2, height=2, count=1,
                           dtype="float32", crs="EPSG:26912", transform=from_origin(0, 1, .5, .5),
                           nodata=np.nan) as dst:
            dst.write(np.array(a, dtype="float32"), 1)
        return p
    a = write("a.tif", [[.9, .6], [.2, np.nan]])
    b = write("b.tif", [[.9, .8], [.2, np.nan]])
    c = write("c.tif", [[.9, .8], [.2, 0]])
    result = compare_rasters([("baseline", a), ("refined", b)], analysis_grid_m=.5)
    assert result["selected"] == "refined"
    with pytest.raises(ValueError, match="valid pixels"):
        compare_rasters([("baseline", a), ("other", c)], analysis_grid_m=.5)
