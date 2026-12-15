import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from deadwoodai.post.probability_refinement import ConservativeRefinement, refine_array, refine_raster


def test_only_low_scores_are_zeroed_and_neighbors_are_kept():
    p = np.zeros((15, 15), dtype="float32")
    p[7, 7] = .8
    p[7, 8] = .06
    p[7, 9] = .02
    p[1, 1] = .08
    p[12, 12] = .11
    p[0:2, 11:13] = .07
    p[0, 0] = np.nan
    q = refine_array(p, .04, .04, ConservativeRefinement(radius_m=.05))
    assert q[7, 7] == p[7, 7] and q[7, 8] == p[7, 8]
    assert q[7, 9] == q[1, 1] == 0
    assert q[12, 12] == p[12, 12] and np.isnan(q[0, 0])
    assert np.array_equal(q[0:2, 11:13], p[0:2, 11:13])
    assert np.all(q[np.isfinite(p)] <= p[np.isfinite(p)])
    with pytest.raises(ValueError):
        ConservativeRefinement(zero_below=.2).validate()


def test_tiled_matches_whole_and_refuses_overwrite(tmp_path):
    rng = np.random.default_rng(21)
    p = rng.random((520, 530), dtype=np.float32) ** 5
    p[10:20, 10:20] = np.nan
    common = dict(driver="GTiff", width=p.shape[1], height=p.shape[0], count=1,
                  crs="EPSG:26912", transform=from_origin(100, 200, .04, .04),
                  dtype="float32", nodata=np.nan)
    prob, out = tmp_path / "p.tif", tmp_path / "out.tif"
    with rasterio.open(prob, "w", **common) as dst:
        dst.write(p, 1)
    result = refine_raster(prob, out)
    with rasterio.open(out) as src:
        q = src.read(1)
    assert np.array_equal(q, refine_array(p, .04, .04), equal_nan=True)
    assert result["protected_changed"] == result["changed_to_nonzero"] == 0
    with pytest.raises(FileExistsError):
        refine_raster(prob, out)
