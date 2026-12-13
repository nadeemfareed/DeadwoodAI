"""Sparse supervision must avoid false background labels and site leakage."""
import json

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from deadwoodai.learning.features import feature_channels
from deadwoodai.learning.labels import prepare_labels


def _scene(directory, name, *, split="train", source="pseudo", site_id=None, x_offset=0):
    image = directory / f"{name}.tif"
    positives = directory / f"{name}_wood.gpkg"
    background = directory / f"{name}_background.gpkg"
    transform = from_origin(300000+x_offset, 5000041, 1, 1)
    rgb = np.full((3, 41, 45), 80, dtype=np.uint8)
    rgb[:, 8:33, 5:17] = np.array([190, 160, 120], dtype=np.uint8)[:, None, None]
    rgb[:, :, -2:] = 0
    with rasterio.open(image, "w", driver="GTiff", width=45, height=41, count=3,
                       dtype="uint8", crs=32612, transform=transform, nodata=0) as dst:
        dst.write(rgb)
    gpd.GeoDataFrame(geometry=[box(300005+x_offset, 5000008, 300017+x_offset, 5000033)], crs=32612).to_file(
        positives, driver="GPKG"
    )
    gpd.GeoDataFrame(geometry=[box(300025+x_offset, 5000000, 300043+x_offset, 5000041)], crs=32612).to_file(
        background, driver="GPKG"
    )
    return dict(scene_id=name, site_id=site_id or name, split=split, label_source=source,
                image=image.name, positives=positives.name, background=background.name)


def test_unknown_boundary_background_and_reviewed_validation(tmp_path):
    scenes = [_scene(tmp_path, "train"),
              _scene(tmp_path, "val", split="validation", source="reviewed")]
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps(dict(scenes=scenes)))
    output = prepare_labels(manifest, tmp_path / "dataset", inset_m=1)
    data = json.loads(output.read_text())
    with rasterio.open(data["scenes"][0]["labels"]) as src:
        labels = src.read(1)
        assert labels[10, 10] == 1
        assert labels[10, 5] == 255  # Contracted boundary remains unknown.
        assert labels[10, 2] == 255  # Unannotated pixels remain unknown.
        assert labels[10, 30] == 0  # Explicit background is supervised.
        assert labels[10, -1] == 255  # NoData is never background supervision.
    with rasterio.open(data["scenes"][1]["labels"]) as src:
        assert src.read(1)[10, 5] == 1  # Reviewed validation is never contracted.


def test_treatments_cannot_leak_across_site_splits(tmp_path):
    scenes = [_scene(tmp_path, "native", site_id="shared"),
              _scene(tmp_path, "sr", site_id="shared", split="validation", source="reviewed")]
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps(dict(scenes=scenes)))
    with pytest.raises(ValueError, match="multiple splits"):
        prepare_labels(manifest, tmp_path / "dataset")


def test_optional_boundary_rings_leave_guard_and_validation_unchanged(tmp_path):
    scenes = [_scene(tmp_path, "train"),
              _scene(tmp_path, "val", split="validation", source="reviewed")]
    # A second positive inside the first object's proposed exterior band must
    # not become background, even where its contracted edge is unknown.
    positives = tmp_path / scenes[0]["positives"]
    gpd.GeoDataFrame(geometry=[box(300005, 5000008, 300017, 5000033),
                              box(300020, 5000010, 300023, 5000031)],
                     crs=32612).to_file(positives, driver="GPKG")
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps(dict(scenes=scenes)))
    data = json.loads(prepare_labels(manifest, tmp_path / "dataset", inset_m=1,
                                    boundary_ring_m=4, boundary_guard_m=1).read_text())
    with rasterio.open(data["scenes"][0]["labels"]) as src:
        labels = src.read(1)
        assert labels[12, 17] == 255  # One-metre exterior guard.
        assert labels[12, 18] == 0  # Explicit exterior background supervision.
        assert labels[12, 20] == 255  # Another positive's contracted edge is protected.
        assert labels[12, 21] == 1  # Another positive's interior stays foreground.
        assert labels[12, -1] == 255  # NoData stays ignored.
    assert data["scenes"][0]["automatic_boundary_background_pixels"] > 0
    with rasterio.open(data["scenes"][1]["labels"]) as src:
        assert src.read(1)[12, 18] == 255  # Never create validation pseudo-background.
    assert data["scenes"][1]["boundary_ring_m"] == 0


def test_gce_ignores_unknown_pixels_and_tolerates_wrong_labels():
    torch = pytest.importorskip("torch")
    from deadwoodai.learning.model import masked_gce

    logits = torch.tensor([[[[0.0, 1.0]], [[-8.0, -1.0]]]], requires_grad=True)
    labels = torch.tensor([[[1, 255]]])
    loss = masked_gce(logits, labels, q=0.7)
    loss.backward()
    gce_gradient = logits.grad.abs().sum().item()
    assert torch.equal(logits.grad[:, :, :, 1], torch.zeros_like(logits.grad[:, :, :, 1]))
    logits.grad.zero_()
    masked_gce(logits, labels, q=0).backward()
    assert gce_gradient < logits.grad.abs().sum().item()
    logits.grad.zero_()
    ignored = masked_gce(logits, torch.full_like(labels, 255))
    ignored.backward()
    assert ignored.item() == 0
    assert logits.grad.abs().sum().item() == 0


@pytest.mark.parametrize("offset,allowed", [(0, False), (55, False), (100, True)])
def test_spatial_split_checks_overlap_and_buffer(tmp_path, offset, allowed):
    scenes = [_scene(tmp_path, "west", site_id="shared"),
              _scene(tmp_path, "east", site_id="shared", split="validation",
                     source="reviewed", x_offset=offset)]
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps(dict(scenes=scenes, split_strategy="spatial", split_buffer_m=20)))
    if allowed:
        dataset = prepare_labels(manifest, tmp_path / "dataset")
        assert json.loads(dataset.read_text())["split_strategy"] == "spatial"
    else:
        with pytest.raises(ValueError, match="overlap or violate"):
            prepare_labels(manifest, tmp_path / "dataset")


def test_cpu_training_resume_and_georeferenced_prediction(tmp_path):
    pytest.importorskip("torch")
    from deadwoodai.learning.run import predict, train

    scenes = [_scene(tmp_path, "train"),
              _scene(tmp_path, "val", split="validation", source="reviewed")]
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps(dict(scenes=scenes)))
    dataset = prepare_labels(manifest, tmp_path / "dataset", inset_m=1)
    output = tmp_path / "training"
    last = train(dataset, output, epochs=1, tile_size=32, batch_size=2, base_channels=8,
                 feature_recipe="rgb_indices")
    assert last.is_file()
    assert (output / "best_model.pt").is_file()
    train(dataset, output, epochs=2, tile_size=32, batch_size=2, base_channels=8,
          resume=last, feature_recipe="rgb_indices")
    probability = predict(tmp_path / "val.tif", last, tmp_path / "prediction.tif",
                          tile_size=32, halo=0)
    with rasterio.open(probability) as src, rasterio.open(tmp_path / "val.tif") as reference:
        assert (src.shape, src.crs, src.transform) == (
            reference.shape, reference.crs, reference.transform
        )
        values = src.read(1)
        assert np.isnan(values[:, -2:]).all()
        assert np.isfinite(values[:, :-2]).all()
        assert np.all((values[:, :-2] >= 0) & (values[:, :-2] <= 1))
    with pytest.raises(FileExistsError):
        predict(tmp_path / "val.tif", last, probability)


def test_training_rejects_missing_background(tmp_path):
    pytest.importorskip("torch")
    from deadwoodai.learning.run import train

    scene = _scene(tmp_path, "train")
    scene.pop("background")
    scenes = [scene, _scene(tmp_path, "val", split="validation", source="reviewed")]
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps(dict(scenes=scenes)))
    dataset = prepare_labels(manifest, tmp_path / "dataset")
    with pytest.raises(ValueError, match="background pixels"):
        train(dataset, tmp_path / "training", epochs=1, tile_size=32)


def test_provisional_background_confidence_reaches_the_loss_weights(tmp_path):
    pytest.importorskip("torch")
    from deadwoodai.learning.run import WoodPatches

    scene = _scene(tmp_path, "train")
    scene["background_weight"] = 0.25
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps(dict(scenes=[scene])))
    dataset = prepare_labels(manifest, tmp_path / "dataset")
    data = json.loads(dataset.read_text())
    patches = WoodPatches(data["scenes"], 64, pseudo_weight=0.5)
    _, labels, weights = patches[0]
    assert (weights[labels == 0] == 0.25).all()
    assert (weights[labels == 1] == 0.5).all()
    assert (weights[labels == 255] == 0).all()


def test_rgb_index_recipe_is_deterministic_and_retains_rgb():
    rgb = np.array([[[50]], [[150]], [[20]]], dtype=np.uint8)
    features = feature_channels(rgb, "rgb_indices")
    assert features.shape == (6, 1, 1)
    np.testing.assert_allclose(features[:3, 0, 0], rgb[:, 0, 0] / 255.0)
    assert features[3, 0, 0] == pytest.approx((2*150-50-20)/255)
    assert features[4, 0, 0] == pytest.approx((150-50)/(150+50-20))
    assert features[5, 0, 0] == pytest.approx(
        (0.299*50 + 0.587*150 + 0.114*20)/255
    )
    assert np.isfinite(features).all()
    assert np.isfinite(feature_channels(rgb, "rgb")).all()


def test_old_rgb_only_checkpoint_still_predicts(tmp_path):
    torch = pytest.importorskip("torch")
    from deadwoodai.learning.model import WoodUNet
    from deadwoodai.learning.run import predict

    scene = _scene(tmp_path, "val")
    checkpoint = tmp_path / "legacy.pt"
    torch.save({"configuration": {"architecture": "wood_unet_v1", "base_channels": 8},
                "model": WoodUNet(8).state_dict()}, checkpoint)
    output = predict(tmp_path / scene["image"], checkpoint, tmp_path / "legacy_probability.tif",
                     tile_size=32, halo=0)
    with rasterio.open(output) as result:
        assert result.tags()["feature_recipe"] == "rgb"
        assert result.tags()["input_channels"] == "red,green,blue"
        assert np.isfinite(result.read(1)[:, :-2]).all()
