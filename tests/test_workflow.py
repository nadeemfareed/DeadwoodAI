"""The public local workflow connects SAM labels to end-to-end CWD outputs."""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box


def _write_vectors(path, geometries):
    gpd.GeoDataFrame({"geometry": geometries}, crs="EPSG:32612").to_file(
        path, driver="GPKG", index=False
    )


def test_single_workflow_builds_labels_trains_and_exports_products(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("skimage")
    from deadwoodai import pipeline
    from deadwoodai.workflow import run_workflow

    image_path = tmp_path / "site.tif"
    image = np.full((3, 128, 128), 45, dtype=np.uint8)
    logs = [box(300001.0, 5000001.0, 300005.1, 5000001.3),
            box(300001.0, 5000003.0, 300005.1, 5000003.3)]
    for geometry in logs:
        c0 = int((geometry.bounds[0] - 300000) / 0.05)
        c1 = int((geometry.bounds[2] - 300000) / 0.05)
        r0 = int((5000007 - geometry.bounds[3]) / 0.05)
        r1 = int((5000007 - geometry.bounds[1]) / 0.05)
        image[:, r0:r1, c0:c1] = np.array([180, 150, 110], dtype=np.uint8)[:, None, None]
    with rasterio.open(
        image_path, "w", driver="GTiff", width=128, height=128, count=3,
        dtype="uint8", crs="EPSG:32612", transform=from_origin(300000, 5000007, .05, .05),
    ) as destination:
        destination.write(image)

    def fake_sam(input_image, out_dir, **kwargs):
        segmentation = out_dir / "segmentation"
        post = out_dir / "deadwood"
        segmentation.mkdir(parents=True)
        post.mkdir(parents=True)
        raw = segmentation / "sam_candidates.gpkg"
        selected = post / "logs_merged_straightened.shp"
        _write_vectors(raw, logs)
        for path in (selected, post / "logs_only.shp", post / "logs_merged.shp"):
            gpd.GeoDataFrame({"geometry": logs}, crs="EPSG:32612").to_file(
                path, driver="ESRI Shapefile", index=False
            )
        return {"sam_output": str(raw), "post_output_dir": str(post)}

    monkeypatch.setattr(pipeline, "predict", fake_sam)
    output = tmp_path / "workflow"
    result = run_workflow(
        image_path, output, device="cpu", epochs=1, tile_size=32,
        batch_size=2, max_tiles=20, boundary_ring_m=.3,
        boundary_guard_m=.05, min_object_probability=0.5,
        cnn_feature_recipe="rgb_indices", ripley=False,
        compare_label_schemes=True,
    )

    assert result["status"] == "complete"
    assert result["timing"]["elapsed_seconds"] >= 0
    assert result["timing"]["stages"]["train_same_image_unet"]["status"] == "complete"
    assert result["timing"]["stages"]["full_image_cnn_inference"]["status"] == "complete"
    persisted = json.loads((output / "workflow_manifest.json").read_text())
    assert persisted["timing"] == result["timing"]
    assert (output / "cnn" / "training" / "labels" / "site_sam_pseudo" / "labels.tif").is_file()
    assert (output / "cnn" / "training" / "model" / "last_model.pt").is_file()
    assert (output / "cnn" / "wood_probability.tif").is_file()
    assert (output / "cnn" / "unet_products_t050" / "deadwood_pools_UNet.gpkg").is_file()
    assert (output / "cnn" / "unet_products_t050" / "logs_Unet.shp").is_file()
    assert (output / "outputs" / "combined_logs_t050" / "polygons.shp").is_file()
    with rasterio.open(image_path) as original, rasterio.open(output / "rgb.tif") as exported:
        assert original.transform == exported.transform and original.crs == exported.crs
        assert np.array_equal(original.read(), exported.read())
        assert np.array_equal(original.dataset_mask(), exported.dataset_mask())
    assert (output / "cnn" / "score_classes" / "wood_score_classes.tif").is_file()
    assert (output / "cnn" / "training" / "label_preparation" / "base_train.tif").is_file()
    assert (output / "cnn" / "training" / "rgb_refinement" / "labels_shape_pass_train.tif").is_file()
    assert result["label_schemes"]["primary"] == "rgb_distribution_refined"
    for scheme in ("initial", "strict_shape_pass"):
        assert result["label_schemes"]["alternatives"][scheme]["status"] == "complete"
        assert (output / "cnn" / "alternatives" / scheme / "wood_probability.tif").is_file()
    assert (output / "cnn" / "cnn_candidates.gpkg").is_file()
    assert (output / "outputs" / "raw" / "sam_cnn_candidates.gpkg").is_file()
    assert (output / "outputs" / "raw" / "sam_cnn_candidates.shp").is_file()
    assert (output / "outputs" / "refined" / "logs_merged_straightened.shp").is_file()
    assert (output / "outputs" / "refined" / "logs_centerlines.shp").is_file()
    assert (output / "reports" / "deadwood" / "summary_stats.csv").is_file()
    assert (output / "reports" / "cwd_indicators" / "cwd_summary.csv").is_file()
    train_manifest = json.loads(
        (output / "cnn" / "training" / "model" / "training_manifest.json").read_text()
    )
    assert "no independent accuracy estimate" in train_manifest["validation_policy"]
    assert train_manifest["configuration"]["feature_recipe"] == "rgb_indices"
    combined = gpd.read_file(output / "outputs" / "raw" / "sam_cnn_candidates.gpkg")
    assert set(combined["source"]) <= {"SAM", "CNN"}
    assert "SAM" in set(combined["source"])
    assert result["sam"]["raw_candidate_count"] > 0
    assert result["sam"]["selected_log_count"] > 0
    assert result["cnn"]["raw_candidate_count"] >= 0
    assert result["parameters"]["minimum_object_mean_probability"] == pytest.approx(0.5)
    assert result["parameters"]["cnn_feature_recipe"] == "rgb_indices"
    assert result["refinement"]["enabled"] is True
    if result["cnn"]["raw_candidate_count"]:
        assert (output / "cnn" / "cnn_candidates_selected.gpkg").is_file()
        assert (output / "outputs" / "selected" / "sam_cnn_candidates.gpkg").is_file()
        assert result["cnn"]["evidence_selected_count"] > 0
        assert (output / "cnn" / "cnn_candidates.shp").is_file()
        raw_shp = gpd.read_file(output / "cnn" / "cnn_candidates.shp")
        assert "cand_id" in raw_shp.columns
        assert "source" in raw_shp.columns
        assert (output / "cnn" / "refined" / "logs_only.shp").is_file()
        assert (output / "cnn" / "refined" / "logs_merged_straightened.shp").is_file()
        refined_cnn = gpd.read_file(output / "cnn" / "refined" / "logs_merged_straightened.shp")
        assert set(refined_cnn["source"]) <= {"CNN"}


def test_workflow_cli_replaces_manual_scene_manifest(tmp_path):
    from deadwoodai.cli import build_parser

    args = build_parser().parse_args([
        "workflow", "--input", "site.tif", "--output", str(tmp_path / "out"),
    ])
    assert args.cmd == "workflow"
    assert args.epochs == 20
    assert args.tile_size == 128
    assert args.max_tiles == 2000
    assert args.boundary_guard_m is None
    assert args.cnn_feature_recipe == "rgb"
    assert args.label_scheme == "rgb_distribution_refined"
    assert args.compare_label_schemes is False
    assert args.skip_refinement is False
    assert args.min_object_probability is None
    args = build_parser().parse_args([
        "workflow", "--input", "site.tif", "--output", str(tmp_path / "raw-only"),
        "--skip-refinement", "--min-object-probability", "0.85",
        "--cnn-feature-recipe", "rgb_indices",
    ])
    assert args.skip_refinement is True
    assert args.min_object_probability == pytest.approx(0.85)
    assert args.cnn_feature_recipe == "rgb_indices"


def test_rgb_extent_preserves_band_order_and_mask(tmp_path):
    from deadwoodai.workflow import _export_rgb_extent

    source, target = tmp_path / "source.tif", tmp_path / "rgb.tif"
    values = np.zeros((4, 300, 300), dtype="uint8")
    for i in range(4):
        values[i] = i + 10
    mask = np.full((300, 300), 255, dtype="uint8")
    mask[:120, :120] = 0
    with rasterio.open(source, "w", driver="GTiff", width=300, height=300, count=4,
                       dtype="uint8", crs="EPSG:32612",
                       transform=from_origin(300000, 5000000, .05, .05)) as dst:
        dst.write(values)
        dst.write_mask(mask)
    _export_rgb_extent(source, target, [3, 1, 2])
    with rasterio.open(target) as src:
        assert np.array_equal(src.read(), values[[2, 0, 1]])
        assert np.array_equal(src.dataset_mask(), mask)


def test_workflow_skip_refinement_keeps_raw_model_outputs(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from deadwoodai import pipeline
    pytest.importorskip("skimage")
    from deadwoodai.learning import run, vectorize
    from deadwoodai.learning import pseudo_labels, refinement
    from deadwoodai.workflow import run_workflow

    image_path = tmp_path / "site.tif"
    with rasterio.open(
        image_path, "w", driver="GTiff", width=32, height=32, count=3,
        dtype="uint8", crs="EPSG:32612", transform=from_origin(300000, 5000007, .05, .05),
    ) as destination:
        destination.write(np.full((3, 32, 32), 50, dtype=np.uint8))

    log = box(300000.4, 5000005.0, 300002.0, 5000005.3)

    def fake_sam(input_image, out_dir, **kwargs):
        segmentation = out_dir / "segmentation"
        post = out_dir / "deadwood"
        segmentation.mkdir(parents=True)
        post.mkdir(parents=True)
        raw = segmentation / "sam_candidates.gpkg"
        _write_vectors(raw, [log])
        for name in ("logs_only.shp", "logs_merged_straightened.shp"):
            gpd.GeoDataFrame({"geometry": [log]}, crs="EPSG:32612").to_file(
                post / name, driver="ESRI Shapefile", index=False
            )
        return {"sam_output": str(raw), "post_output_dir": str(post)}

    def fake_prepare(image, selected, out_dir, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        with rasterio.open(image) as src:
            profile = src.profile.copy()
            profile.update(count=1, dtype="uint8", nodata=255)
            with rasterio.open(out_dir / "base_train.tif", "w", **profile) as dst:
                dst.write(np.ones(src.shape, dtype="uint8"), 1)

    def fake_refine(image, sections, lines, full, train, out_dir):
        import shutil
        out_dir.mkdir(parents=True)
        shutil.copyfile(train, out_dir / "labels_train.tif")

    def fake_train(dataset, model_dir, **kwargs):
        model_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = model_dir / "last_model.pt"
        checkpoint.write_bytes(b"checkpoint")
        return checkpoint

    def fake_predict(image, checkpoint, output, **kwargs):
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(image) as src:
            profile = src.profile.copy()
            profile.update(count=1, dtype="float32", nodata=np.nan)
            with rasterio.open(output, "w", **profile) as dst:
                dst.write(np.full(src.shape, .6, dtype="float32"), 1)

    def fake_vectorize(probability, output, **kwargs):
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        gpd.GeoDataFrame(
            {"candidate_id": [1], "source": ["CNN"], "geometry": [log]},
            crs="EPSG:32612",
        ).to_file(output, layer="cnn_candidates", driver="GPKG", index=False)
        return {"candidate_components": 1}

    def refinement_must_not_run(*args, **kwargs):
        raise AssertionError("GIS refinement was called despite refine_outputs=False")

    monkeypatch.setattr(pipeline, "predict", fake_sam)
    monkeypatch.setattr(pseudo_labels, "prepare_initial", fake_prepare)
    monkeypatch.setattr(refinement, "refine", fake_refine)
    monkeypatch.setattr(run, "train", fake_train)
    monkeypatch.setattr(run, "predict_blended", fake_predict)
    monkeypatch.setattr(vectorize, "vectorize_probability", fake_vectorize)
    monkeypatch.setattr("deadwoodai.post.postprocess_pipeline.run_pipeline", refinement_must_not_run)

    output = tmp_path / "raw-only"
    result = run_workflow(image_path, output, device="cpu", refine_outputs=False)

    assert result["status"] == "complete"
    assert result["refinement"]["enabled"] is False
    assert (output / "cnn" / "cnn_candidates.gpkg").is_file()
    assert (output / "cnn" / "cnn_candidates.shp").is_file()
    assert (output / "outputs" / "raw" / "sam_cnn_candidates.gpkg").is_file()
    assert not (output / "cnn" / "refined").exists()
    assert not (output / "outputs" / "refined").exists()
