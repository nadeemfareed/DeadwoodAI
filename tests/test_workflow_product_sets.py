"""Exercise product selection using small local rasters and a stub SAM model."""
import json
import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, box


@pytest.mark.parametrize("product_set", ["sam", "scores", "unet", "combined"])
def test_product_sets(tmp_path, monkeypatch, product_set):
    pytest.importorskip("torch")
    pytest.importorskip("skimage")
    from deadwoodai import pipeline, workflow
    from deadwoodai.learning import pseudo_labels, refinement, run

    image = tmp_path / "site.tif"
    profile = dict(driver="GTiff", width=64, height=64, count=3, dtype="uint8",
                   crs="EPSG:32612", transform=from_origin(300000, 5000007, .05, .05))
    with rasterio.open(image, "w", **profile) as dst:
        dst.write(np.full((3, 64, 64), 80, dtype="uint8"))
    log = box(300000.2, 5000005.5, 300002.8, 5000005.8)
    line = LineString([(300000.2, 5000005.65), (300002.8, 5000005.65)])

    def vector(path, geom, driver):
        path.parent.mkdir(parents=True, exist_ok=True)
        gpd.GeoDataFrame({"geometry": [geom]}, crs="EPSG:32612").to_file(
            path, driver=driver, index=False)

    def sam(image_path, out_dir, **kwargs):
        raw = out_dir / "segmentation" / "sam_candidates.gpkg"
        post = out_dir / "deadwood"
        vector(raw, log, "GPKG")
        for name in ("logs_only.shp", "logs_merged.shp", "logs_merged_straightened.shp"):
            vector(post / name, log, "ESRI Shapefile")
        vector(post / "logs_centerlines.shp", line, "ESRI Shapefile")
        return {"sam_output": str(raw), "post_output_dir": str(post)}

    def prepare(image_path, selected, out_dir, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        p = {**profile, "count": 1, "nodata": 255}
        labels = np.zeros((64, 64), dtype="uint8")
        labels[24:30, 4:56] = 1
        with rasterio.open(out_dir / "base_train.tif", "w", **p) as dst:
            dst.write(labels, 1)

    def refine(image_path, sections, lines, full, train, out_dir):
        out_dir.mkdir(parents=True)
        for name in ("labels_train.tif", "labels_shape_pass_train.tif"):
            shutil.copyfile(train, out_dir / name)

    def train(dataset, model_dir, **kwargs):
        model_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = model_dir / "last_model.pt"
        checkpoint.write_bytes(b"test")
        return checkpoint

    def predict(image_path, checkpoint, output, **kwargs):
        output.parent.mkdir(parents=True, exist_ok=True)
        p = {**profile, "count": 1, "dtype": "float32", "nodata": np.nan}
        values = np.full((64, 64), .1, dtype="float32")
        values[24:30, 4:56] = .8
        with rasterio.open(output, "w", **p) as dst:
            dst.write(values, 1)

    def geometry_refinement(source, out_dir, reference, post_profile):
        for name in ("logs_only.shp", "logs_merged.shp", "logs_merged_straightened.shp"):
            vector(out_dir / name, log, "ESRI Shapefile")
        vector(out_dir / "logs_centerlines.shp", line, "ESRI Shapefile")

    monkeypatch.setattr(pipeline, "predict", sam)
    monkeypatch.setattr(pseudo_labels, "prepare_initial", prepare)
    monkeypatch.setattr(refinement, "refine", refine)
    monkeypatch.setattr(run, "train", train)
    monkeypatch.setattr(run, "predict_blended", predict)
    monkeypatch.setattr(workflow, "_run_geometry_refinement", geometry_refinement)
    from deadwoodai.post import cwd_indicators, stats_and_viz
    monkeypatch.setattr(cwd_indicators, "run", lambda *a, **kw: None)
    monkeypatch.setattr(stats_and_viz, "run_stats", lambda *a, **kw: None)

    output = tmp_path / product_set
    result = workflow.run_workflow(image, output, product_set=product_set, device="cpu",
                                   compare_label_schemes=product_set in {"scores", "unet"})
    assert result["status"] == "complete"
    assert json.loads((output / "workflow_manifest.json").read_text())["product_set"] == product_set
    assert (output / "sam" / "deadwood" / "logs_only.shp").exists()
    assert (output / "cnn" / "wood_probability.tif").exists() == (product_set != "sam")
    pools = output / "cnn" / "unet_products_t050"
    assert (pools / "deadwood_pools_UNet.gpkg").exists() == (product_set in {"unet", "combined"})
    assert (pools / "logs_Unet.shp").exists() == (product_set in {"unet", "combined"})
    assert (output / "outputs" / "combined_logs_t050" / "polygons.shp").exists() == (product_set == "combined")
    assert not (output / "cnn" / "refined").exists()
    if product_set in {"scores", "unet"}:
        for scheme in ("initial", "strict_shape_pass"):
            assert result["label_schemes"]["alternatives"][scheme]["status"] == "complete"


@pytest.mark.parametrize("kwargs", [
    {"product_set": "unknown"},
    {"product_set": "sam", "compare_label_schemes": True},
    {"product_set": "unet", "refine_outputs": False},
    {"product_set": "scores", "min_object_probability": .8},
])
def test_invalid_product_combinations_fail_before_processing(tmp_path, kwargs):
    from deadwoodai.workflow import run_workflow
    with pytest.raises(ValueError):
        run_workflow(tmp_path / "missing.tif", tmp_path / "output", **kwargs)
    assert not (tmp_path / "output").exists()


def test_product_set_cli_default_and_choices():
    from deadwoodai.cli import build_parser
    parser = build_parser()
    base = ["workflow", "--input", "site.tif", "--output", "results"]
    assert parser.parse_args(base).product_set == "all"
    for name in ("sam", "scores", "unet", "combined", "all"):
        assert parser.parse_args(base + ["--product-set", name]).product_set == name
