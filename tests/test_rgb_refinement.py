"""Tests for RGB-guided provisional label refinement."""
import json

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

from deadwoodai.learning.refinement import (
    FEATURES, fit_proxy, grow_from_line, predict_proxy, refine, rgb_features, shape_metrics,
    shape_pass,
)


def test_features_and_proxy():
    rgb = np.array([[[0, 255]], [[0, 100]], [[0, 40]]], dtype=np.uint8)
    features = rgb_features(rgb)
    assert features.shape == (1, 2, len(FEATURES))
    assert np.isfinite(features).all()
    x = np.array([[0., 0.], [.1, .1], [.9, .9], [1., 1.]])
    model = fit_proxy(x, np.array([0., 0., 1., 1.]))
    assert predict_proxy(x, model)[0] < predict_proxy(x, model)[-1]


def test_growth_is_connected_and_constrained():
    inside = np.ones((3, 7), bool)
    line = np.zeros_like(inside)
    line[1, 0] = True
    scores = np.ones(inside.shape)
    scores[:, 3] = .1
    inside[0, 0] = False
    grown = grow_from_line(inside, line, scores)
    assert grown[:, :3].any()
    assert not grown[:, 3:].any()
    assert not grown[0, 0]


def test_shape_rules():
    assert shape_pass(shape_metrics(box(0, 0, 12, 1), 11, 1))
    assert not shape_pass(shape_metrics(box(0, 0, 2, 2), 1, 1))


def test_refinement_writes_split_and_preserves_holdout(tmp_path):
    pytest.importorskip("skimage")
    height, width = 40, 170
    transform = from_origin(500000, 5100000, 1, 1)
    crs = "EPSG:32610"
    rgb = np.zeros((3, height, width), dtype="uint8")
    rgb[:] = np.array([40, 150, 40], dtype="uint8")[:, None, None]
    full = np.zeros((height, width), dtype="uint8")
    polygons, lines = [], []
    for x in (10, 70, 125):
        full[18:20, x:x+14] = 1
        rgb[:, 18:20, x:x+14] = np.array([210, 170, 120])[:, None, None]
        left, top = transform*(x, 18)
        right, bottom = transform*(x+14, 20)
        polygons.append(box(left, bottom, right, top))
        lines.append(LineString([(left+.5, top-1), (right-.5, top-1)]))
    train = full.copy()
    train[:, 150:] = 255
    common = dict(driver="GTiff", width=width, height=height, crs=crs, transform=transform)
    for name, data in (("rgb", rgb), ("full", full[None]), ("train", train[None])):
        with rasterio.open(tmp_path/f"{name}.tif", "w", count=len(data), dtype="uint8", **common) as ds:
            ds.write(data)
    ids = [1, 2, 3]
    for name, geometries in (("sections", polygons), ("lines", lines)):
        gpd.GeoDataFrame({"section_id": ids}, geometry=geometries, crs=crs).to_file(tmp_path/f"{name}.gpkg")
    out = tmp_path/"out"
    report = refine(tmp_path/"rgb.tif", tmp_path/"sections.gpkg", tmp_path/"lines.gpkg",
                    tmp_path/"full.tif", tmp_path/"train.tif", out)
    assert report["proxy_samples"] > 0
    assert json.loads((out/"refinement.json").read_text())["folds"] == 5
    with rasterio.open(out/"labels_train.tif") as ds:
        labels = ds.read(1)
        assert (labels[:, 150:] == 255).all()
        assert (labels == 1).any()
    with rasterio.open(out/"labels_shape_pass_train.tif") as ds:
        assert (ds.read(1)[:, 150:] == 255).all()
    with rasterio.open(out/"candidate_rgb_score.tif") as ds:
        assert np.isfinite(ds.read(1)).any()
