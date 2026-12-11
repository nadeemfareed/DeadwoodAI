import fiona
import numpy as np
import pytest
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin

from deadwoodai.cli import build_parser, main
from deadwoodai.learning.vectorize import (
    select_candidates_by_mean_probability,
    vectorize_probability,
)


def _probability_raster(path, values, *, pixel_size=0.1, crs="EPSG:32616"):
    values = np.asarray(values, dtype=np.float32)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype="float32",
        crs=crs,
        transform=from_origin(500000, 4400000, pixel_size, pixel_size),
        nodata=-9999,
    ) as destination:
        destination.write(values, 1)
    return path


def test_vectorizes_probability_with_study_defaults_and_preserves_grid(tmp_path):
    values = np.zeros((8, 12), dtype=np.float32)
    values[1:5, 1:5] = 0.5  # Included at the threshold; area is 0.16 m².
    values[1:3, 8:10] = 0.9  # Removed by the 0.15 m² minimum.
    values[7, 11] = -9999
    probability = _probability_raster(tmp_path / "probability.tif", values)
    output = tmp_path / "candidates.gpkg"

    result = vectorize_probability(
        probability, output, threshold=0.5, min_area_m2=0.15
    )

    assert result["candidate_components"] == 1
    assert result["candidate_area_m2"] == pytest.approx(0.16)
    assert result["pixel_area_m2"] == pytest.approx(0.01)
    assert result["connectivity"] == 8
    assert result["mask_raster"] == str(tmp_path / "cnn_mask_050.tif")
    with fiona.open(output, layer="cnn_candidates") as candidates:
        assert len(candidates) == 1
        feature = next(iter(candidates))
        assert feature["properties"]["candidate_id"] == 2
        assert feature["properties"]["source"] == "CNN"
        assert feature["properties"]["area_m2"] == pytest.approx(0.16)
        assert feature["properties"]["length_m"] == pytest.approx(0.4)
        assert feature["properties"]["width_m"] == pytest.approx(0.4)
        assert feature["properties"]["elongation"] == pytest.approx(1.0)
        assert feature["geometry"]["type"] == "MultiPolygon"
    with rasterio.open(result["mask_raster"]) as mask:
        assert mask.crs.to_epsg() == 32616
        assert mask.transform == from_origin(500000, 4400000, 0.1, 0.1)
        assert set(np.unique(mask.read(1))) == {0, 1, 255}
        assert mask.nodata == 255


def test_minimum_area_cutoff_and_inclusive_probability_threshold(tmp_path):
    values = np.zeros((2, 7), dtype=np.float32)
    values[0, :4] = 0.5  # 4 × 0.25 × 0.25 m² = exactly 0.25 m².
    probability = _probability_raster(tmp_path / "probability.tif", values, pixel_size=0.25)
    at_cutoff = tmp_path / "at_cutoff.gpkg"
    above_cutoff = tmp_path / "above_cutoff.gpkg"

    vectorize_probability(
        probability,
        at_cutoff,
        threshold=0.5,
        min_area_m2=0.25,
        mask_path=tmp_path / "mask_at_cutoff.tif",
    )
    vectorize_probability(
        probability,
        above_cutoff,
        threshold=0.5,
        min_area_m2=0.2501,
        mask_path=tmp_path / "mask_above_cutoff.tif",
    )

    with fiona.open(at_cutoff, layer="cnn_candidates") as candidates:
        assert len(candidates) == 1
        assert next(iter(candidates))["properties"]["area_m2"] == pytest.approx(0.25)
    with fiona.open(above_cutoff, layer="cnn_candidates") as candidates:
        assert len(candidates) == 0


def test_candidate_pixel_evidence_uses_aligned_rgb_pixels(tmp_path):
    values = np.zeros((6, 6), dtype=np.float32)
    values[1:4, 1:4] = 0.8
    probability = _probability_raster(tmp_path / "probability.tif", values)
    rgb_path = tmp_path / "rgb.tif"
    rgb = np.zeros((3, 6, 6), dtype=np.uint8)
    rgb[0] = 80
    rgb[1] = 100
    rgb[2] = 60
    with rasterio.open(
        rgb_path,
        "w",
        driver="GTiff",
        width=6,
        height=6,
        count=3,
        dtype="uint8",
        crs="EPSG:32616",
        transform=from_origin(500000, 4400000, 0.1, 0.1),
    ) as destination:
        destination.write(rgb)
    output = tmp_path / "candidates.gpkg"

    vectorize_probability(probability, output, image_path=rgb_path)

    with fiona.open(output, layer="cnn_candidates") as candidates:
        feature = next(iter(candidates))
        props = feature["properties"]
        assert props["p_mean"] == pytest.approx(0.8)
        assert props["p_median"] == pytest.approx(0.8)
        assert props["p_p90"] == pytest.approx(0.8)
        assert props["p_frac75"] == pytest.approx(1.0)
        assert props["r_mean"] == pytest.approx(80.0)
        assert props["g_mean"] == pytest.approx(100.0)
        assert props["b_mean"] == pytest.approx(60.0)
        assert props["ngrdi"] == pytest.approx(20.0 / 180.0)


def test_rgb_evidence_requires_matching_image_grid(tmp_path):
    values = np.ones((4, 4), dtype=np.float32)
    probability = _probability_raster(tmp_path / "probability.tif", values)
    rgb_path = tmp_path / "rgb.tif"
    with rasterio.open(
        rgb_path,
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=3,
        dtype="uint8",
        crs="EPSG:32616",
        transform=from_origin(500001, 4400000, 0.1, 0.1),
    ) as destination:
        destination.write(np.zeros((3, 4, 4), dtype=np.uint8))

    with pytest.raises(ValueError, match="same grid"):
        vectorize_probability(probability, tmp_path / "candidates.gpkg", image_path=rgb_path)


def test_pixel_evidence_does_not_guess_rgb_from_untagged_multiband_image(tmp_path):
    values = np.ones((4, 4), dtype=np.float32)
    probability = _probability_raster(tmp_path / "probability.tif", values)
    multispectral_path = tmp_path / "multispectral.tif"
    with rasterio.open(
        multispectral_path,
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=4,
        dtype="uint8",
        crs="EPSG:32616",
        transform=from_origin(500000, 4400000, 0.1, 0.1),
    ) as destination:
        destination.write(np.full((4, 4, 4), 100, dtype=np.uint8))
        destination.colorinterp = (ColorInterp.undefined,) * 4

    vectorize_probability(
        probability, tmp_path / "candidates.gpkg", image_path=multispectral_path
    )

    with fiona.open(tmp_path / "candidates.gpkg", layer="cnn_candidates") as candidates:
        props = next(iter(candidates))["properties"]
        assert props["p_mean"] == pytest.approx(1.0)
        assert props["r_mean"] is None
        assert props["ngrdi"] is None


def test_optional_object_probability_selection_preserves_raw_candidates(tmp_path):
    values = np.zeros((8, 8), dtype=np.float32)
    values[1:3, 1:3] = 0.7
    values[5:7, 5:7] = 0.95
    probability = _probability_raster(tmp_path / "probability.tif", values)
    raw = tmp_path / "raw.gpkg"
    selected = tmp_path / "selected.gpkg"
    vectorize_probability(probability, raw, threshold=0.5)

    result = select_candidates_by_mean_probability(
        raw, selected, minimum_mean_probability=0.8
    )

    assert result["candidate_count"] == 2
    assert result["selected_count"] == 1
    with fiona.open(raw, layer="cnn_candidates") as candidates:
        assert len(candidates) == 2
    with fiona.open(selected, layer="cnn_candidates_selected") as candidates:
        assert len(candidates) == 1
        assert next(iter(candidates))["properties"]["p_mean"] == pytest.approx(0.95)


def test_optional_object_probability_selection_validates_threshold_and_evidence(tmp_path):
    values = np.ones((3, 3), dtype=np.float32)
    raw = tmp_path / "raw.gpkg"
    vectorize_probability(_probability_raster(tmp_path / "p.tif", values), raw)

    with pytest.raises(ValueError, match="between 0 and 1"):
        select_candidates_by_mean_probability(
            raw, tmp_path / "bad.gpkg", minimum_mean_probability=1.1
        )


def test_vectorization_validates_crs_and_refuses_overwrite(tmp_path):
    values = np.ones((2, 2), dtype=np.float32)
    geographic = _probability_raster(
        tmp_path / "geographic.tif", values, crs="EPSG:4326"
    )
    with pytest.raises(ValueError, match="projected"):
        vectorize_probability(geographic, tmp_path / "invalid.gpkg")

    projected = _probability_raster(tmp_path / "projected.tif", values)
    with pytest.raises(ValueError, match="Mask output"):
        vectorize_probability(
            projected,
            tmp_path / "bad_mask.gpkg",
            mask_path=tmp_path / "mask.png",
            min_area_m2=0,
        )
    output = tmp_path / "candidates.gpkg"
    vectorize_probability(projected, output, min_area_m2=0)
    with pytest.raises(FileExistsError, match="overwrite=True"):
        vectorize_probability(projected, output, min_area_m2=0)


def test_cnn_vectorize_cli_arguments_are_registered():
    args = build_parser().parse_args(
        [
            "cnn",
            "vectorize",
            "--probability",
            "probability.tif",
            "--output",
            "candidates.gpkg",
        ]
    )
    assert args.cnn_cmd == "vectorize"
    assert args.threshold == pytest.approx(0.5)
    assert args.min_area_m2 == pytest.approx(0.0)
    assert args.image is None


def test_cnn_vectorize_cli_runs_and_writes_outputs(tmp_path, monkeypatch):
    values = np.zeros((5, 5), dtype=np.float32)
    values[1:4, 1:4] = 0.8
    probability = _probability_raster(tmp_path / "probability.tif", values)
    output = tmp_path / "candidates.gpkg"
    monkeypatch.setattr(
        "sys.argv",
        [
            "deadwoodai",
            "cnn",
            "vectorize",
            "--probability",
            str(probability),
            "--output",
            str(output),
            "--min-area-m2",
            "0",
        ],
    )

    assert main() == 0
    assert output.is_file()
    assert (tmp_path / "cnn_mask_050.tif").is_file()
    with fiona.open(output, layer="cnn_candidates") as candidates:
        assert len(candidates) == 1
