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
    from deadwoodai import pipeline
    from deadwoodai.workflow import run_workflow

    image_path = tmp_path / "site.tif"
    image = np.full((3, 128, 128), 45, dtype=np.uint8)
    logs = [box(300001.2, 5000001.0, 300004.4, 5000001.4),
            box(300001.0, 5000003.0, 300004.2, 5000003.4)]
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
        gpd.GeoDataFrame({"geometry": logs}, crs="EPSG:32612").to_file(
            selected, driver="ESRI Shapefile", index=False
        )
        return {"sam_output": str(raw), "post_output_dir": str(post)}

    monkeypatch.setattr(pipeline, "predict", fake_sam)
    output = tmp_path / "workflow"
    result = run_workflow(
        image_path, output, device="cpu", epochs=1, tile_size=32,
        batch_size=2, max_tiles=20, boundary_ring_m=.3,
        boundary_guard_m=.05, min_object_probability=0.5,
        cnn_feature_recipe="rgb_indices", ripley=False,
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


def test_workflow_skip_refinement_keeps_raw_model_outputs(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from deadwoodai import pipeline
    from deadwoodai.learning import labels, run, vectorize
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

    def fake_prepare(manifest, out_dir, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        dataset = out_dir / "dataset.json"
        dataset.write_text("{}", encoding="utf-8")
        return dataset

    def fake_train(dataset, model_dir, **kwargs):
        model_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = model_dir / "last_model.pt"
        checkpoint.write_bytes(b"checkpoint")
        return checkpoint

    def fake_predict(image, checkpoint, output, **kwargs):
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"probability")

    def fake_vectorize(probability, output, **kwargs):
        gpd.GeoDataFrame(
            {"candidate_id": [1], "source": ["CNN"], "geometry": [log]},
            crs="EPSG:32612",
        ).to_file(output, layer="cnn_candidates", driver="GPKG", index=False)
        return {"candidate_components": 1}

    def refinement_must_not_run(*args, **kwargs):
        raise AssertionError("GIS refinement was called despite refine_outputs=False")

    monkeypatch.setattr(pipeline, "predict", fake_sam)
    monkeypatch.setattr(labels, "prepare_labels", fake_prepare)
    monkeypatch.setattr(run, "train", fake_train)
    monkeypatch.setattr(run, "predict", fake_predict)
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
