"""The public local workflow connects SAM labels to end-to-end CWD outputs."""
import json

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
        boundary_guard_m=.05, ripley=False,
    )

    assert result["status"] == "complete"
    assert (output / "cnn" / "training" / "labels" / "site_sam_pseudo" / "labels.tif").is_file()
    assert (output / "cnn" / "training" / "model" / "last_model.pt").is_file()
    assert (output / "cnn" / "wood_probability.tif").is_file()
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
    combined = gpd.read_file(output / "outputs" / "raw" / "sam_cnn_candidates.gpkg")
    assert set(combined["source"]) <= {"SAM", "CNN"}
    assert "SAM" in set(combined["source"])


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
