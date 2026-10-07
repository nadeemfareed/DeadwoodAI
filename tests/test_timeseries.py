from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from deadwoodai.timeseries import (
    _date_from_text,
    discover_folder,
    prepare_acquisition,
)


def _write_tif(path: Path, x0: float):
    path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.ones((3, 20, 20), dtype=np.uint8)

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=20,
        height=20,
        count=3,
        dtype="uint8",
        crs="EPSG:32612",
        transform=from_origin(x0, 100, 1, 1),
    ) as dst:
        dst.write(arr)


def test_date_parser():
    assert _date_from_text("flight_2017-10-24") == (
        "2017-10-24", 2017, "day"
    )

    assert _date_from_text("survey_2019") == (
        "2019", 2019, "year"
    )


def test_folder_discovery_groups_same_year_folder(tmp_path):
    _write_tif(tmp_path / "2019" / "tile_1.tif", 0)
    _write_tif(tmp_path / "2019" / "tile_2.tif", 20)
    _write_tif(tmp_path / "2021" / "ortho.tif", 0)

    m = discover_folder(tmp_path)

    assert len(m["acquisitions"]) == 2

    a = m["acquisitions"][0]

    assert a["year"] == 2019
    assert a["n_source_images"] == 2


def test_folder_discovery_keeps_dates_separate(tmp_path):
    _write_tif(tmp_path / "2017-10-16" / "a.tif", 0)
    _write_tif(tmp_path / "2017-10-24" / "b.tif", 0)

    m = discover_folder(tmp_path)

    assert [x["date"] for x in m["acquisitions"]] == [
        "2017-10-16",
        "2017-10-24",
    ]


def test_prepare_mosaics_tiles(tmp_path):
    p1 = tmp_path / "2019" / "tile_1.tif"
    p2 = tmp_path / "2019" / "tile_2.tif"

    _write_tif(p1, 0)
    _write_tif(p2, 20)

    acq = {
        "id": "2019",
        "images": [str(p1), str(p2)],
    }

    out = prepare_acquisition(acq, tmp_path / "out")

    assert out.exists()

    with rasterio.open(out) as ds:
        assert ds.width == 40
        assert ds.height == 20
        assert ds.count == 3
from pathlib import Path

import deadwoodai.timeseries as ts


def test_prepare_acquisition_routes_naip(monkeypatch, tmp_path):
    expected = tmp_path / "imagery" / "input.tif"

    called = {}

    def fake_prepare(acq, out_dir, *, aoi_path):
        called["id"] = acq["id"]
        called["aoi"] = Path(aoi_path)
        return expected

    monkeypatch.setattr(
        ts,
        "prepare_naip_acquisition",
        fake_prepare,
    )

    acq = {
        "id": "2023-10-19_0.60m",
        "source": "naip",
        "items": [{"stac_id": "test-item"}],
        "images": [],
    }

    result = ts.prepare_acquisition(
        acq,
        tmp_path,
        aoi_path=tmp_path / "aoi.gpkg",
    )

    assert result == expected
    assert called["id"] == "2023-10-19_0.60m"
    assert called["aoi"].name == "aoi.gpkg"
