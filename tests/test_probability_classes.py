import numpy as np
import rasterio
from rasterio.transform import from_origin

from deadwoodai.post.probability_classes import (
    choose_thresholds, classify_array, export_classes, export_study_classes, fisher_jenks_breaks,
    score_histogram,
)


def test_valley_and_fallback():
    x = (np.arange(512) + .5) / 512
    bimodal = 1000*np.exp(-x/.03) + 200*np.exp(-(1-x)/.05)
    t = choose_thresholds(bimodal)
    assert t["clear_valley"] and t["lower"] < t["binary"] < t["upper"]
    monotonic = np.exp(-x/.2)
    assert choose_thresholds(monotonic)["method"] == "otsu_fallback_no_clear_valley"


def test_classes_preserve_nodata_and_boundaries():
    a = np.array([[0., .3, .6, .9, 1., np.nan]], dtype="float32")
    three, binary = classify_array(a, dict(lower=.3, binary=.6, upper=.9))
    assert three.tolist() == [[0, 1, 1, 2, 2, 255]]
    assert binary.tolist() == [[0, 0, 1, 1, 1, 255]]


def test_export_aligned_with_complete_view(tmp_path):
    source = tmp_path / "source.tif"
    data = np.array([[0, .01, .1, .3], [.6, .8, .99, 1], [.01, .02, .97, np.nan]],
                    dtype="float32")
    with rasterio.open(source, "w", driver="GTiff", width=4, height=3, count=1,
                       dtype="float32", crs="EPSG:26912", nodata=np.nan,
                       transform=from_origin(100, 200, .1, .1)) as dst:
        dst.write(data, 1)
    hist = score_histogram(source)
    result = export_classes(source, tmp_path / "out", hist)
    assert sum(result["class_counts"]) == 11
    with rasterio.open(tmp_path / "out/wood_probability_complete.vrt") as src:
        assert np.array_equal(src.read(1), data, equal_nan=True)
    with rasterio.open(tmp_path / "out/wood_score_classes.tif") as src:
        assert src.nodata == 255 and src.read(1)[2, 3] == 255


def test_study_jenks_groups_and_fallback(tmp_path):
    assert fisher_jenks_breaks([10, 0, 10, 0, 10, 0, 10, 0]) == [.125, .375, .625]
    assert fisher_jenks_breaks([10, 0, 0, 0]) is None
    source = tmp_path / "source.tif"
    data = np.array([[.01, .21, .51, .91, np.nan]], dtype="float32")
    with rasterio.open(source, "w", driver="GTiff", width=5, height=1, count=1,
                       dtype="float32", crs="EPSG:26912", nodata=np.nan,
                       transform=from_origin(100, 200, .1, .1)) as dst:
        dst.write(data, 1)
    result = export_study_classes(source, tmp_path / "classes")
    assert result["method"] == "weighted_fisher_jenks_4"
    with rasterio.open(tmp_path / "classes/wood_score_classes.tif") as src:
        assert src.read(1).tolist() == [[0, 1, 2, 3, 255]]
    with rasterio.open(source, "r+") as dst:
        dst.write(np.full(data.shape, .6, dtype="float32"), 1)
    result = export_study_classes(source, tmp_path / "fallback")
    assert result["method"] == "fixed_fallback_fewer_than_4_bins"
