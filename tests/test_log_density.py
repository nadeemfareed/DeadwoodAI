import geopandas as gpd
import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import box

from deadwoodai.assessment.log_density import (
    LEVELS,
    candidate_groups,
    overlaps,
    select_plots,
)


def test_density_groups_are_distinct_and_selected_plots_do_not_overlap():
    transform = from_origin(500000, 5200000, 1, 1)
    profile = dict(driver="GTiff", width=300, height=300, crs="EPSG:32632", transform=transform)
    with MemoryFile() as score_mem, MemoryFile() as sam_mem:
        with score_mem.open(**profile, count=1, dtype="float32") as dst:
            dst.write(np.full((1, 300, 300), 0.7, dtype="float32"))
        with sam_mem.open(**profile, count=3, dtype="uint8") as dst:
            dst.write(np.full((3, 300, 300), 10, dtype="uint8"))
        # Increasing numbers of small polygons across the image.
        shapes = []
        for col, n in ((25, 1), (100, 3), (175, 7), (250, 12)):
            for row in range(n):
                x, y = transform * (col, 20 + row * 22)
                shapes.append(box(x - 0.2, y - 0.2, x + 0.2, y + 0.2))
        logs = gpd.GeoDataFrame(geometry=shapes, crs=profile["crs"])
        with score_mem.open() as score, sam_mem.open() as sam:
            groups, col, row = candidate_groups(score, sam, logs, size=50, stride=25, seed=7)
            assert set(groups) == set(LEVELS)
            ranges = [(min(v[1] for v in groups[k]), max(v[1] for v in groups[k])) for k in LEVELS]
            assert ranges[0][1] < ranges[1][0] < ranges[2][0]
            selected = select_plots(score, sam, groups, col, row, 7)
            assert all(selected[a][1] < selected[b][1] for a, b in zip(LEVELS, LEVELS[1:]))
            assert all(
                not overlaps(selected[a][0], selected[b][0])
                for a, b in (("low", "medium"), ("low", "high"), ("medium", "high"))
            )
            repeated = select_plots(score, sam, groups, col, row, 7)
            assert [selected[k][0] for k in LEVELS] == [repeated[k][0] for k in LEVELS]


def test_density_requires_distinct_counts():
    profile = dict(
        driver="GTiff",
        width=100,
        height=100,
        crs="EPSG:32632",
        transform=from_origin(500000, 5200000, 1, 1),
    )
    with MemoryFile() as score_mem, MemoryFile() as sam_mem:
        with score_mem.open(**profile, count=1, dtype="float32") as dst:
            dst.write(np.ones((1, 100, 100), dtype="float32"))
        with sam_mem.open(**profile, count=3, dtype="uint8") as dst:
            dst.write(np.ones((3, 100, 100), dtype="uint8"))
        logs = gpd.GeoDataFrame(geometry=[], crs=profile["crs"])
        with score_mem.open() as score, sam_mem.open() as sam:
            with pytest.raises(ValueError, match="distinct candidate counts"):
                candidate_groups(score, sam, logs)
