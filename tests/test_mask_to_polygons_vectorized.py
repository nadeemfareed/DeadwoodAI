import numpy as np
import cv2
import rasterio

from rasterio.transform import from_origin
from shapely.geometry import Polygon

from deadwoodai.sam.utils_geo import mask_to_polygons


def legacy_mask_to_polygons(mask, transform):
    mask_u8 = mask.astype(np.uint8) * 255

    contours, _ = cv2.findContours(
        mask_u8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    polys = []

    for cnt in contours:
        if len(cnt) < 3:
            continue

        cnt = cnt.reshape(-1, 2)

        coords = []

        for x_col, y_row in cnt:
            mx, my = rasterio.transform.xy(
                transform,
                y_row,
                x_col,
                offset="center",
            )

            coords.append((mx, my))

        poly = Polygon(coords)

        if not poly.is_valid or poly.area == 0:
            continue

        polys.append(poly)

    return polys


def _compare(mask, transform, tolerance=1e-8):
    legacy = legacy_mask_to_polygons(
        mask,
        transform,
    )

    optimized = mask_to_polygons(
        mask,
        transform,
    )

    assert len(legacy) == len(optimized)

    legacy = sorted(
        legacy,
        key=lambda polygon: (
            polygon.area,
            polygon.centroid.x,
            polygon.centroid.y,
        ),
    )

    optimized = sorted(
        optimized,
        key=lambda polygon: (
            polygon.area,
            polygon.centroid.x,
            polygon.centroid.y,
        ),
    )

    for old, new in zip(legacy, optimized):
        assert abs(old.area - new.area) < tolerance
        assert old.hausdorff_distance(new) < tolerance


def test_vectorized_axis_aligned_transform():
    mask = np.zeros(
        (100, 120),
        dtype=bool,
    )

    mask[10:35, 15:55] = True
    mask[55:90, 70:105] = True

    transform = from_origin(
        500000.0,
        4100000.0,
        0.25,
        0.25,
    )

    _compare(mask, transform)


def test_vectorized_rotated_affine_transform():
    mask = np.zeros(
        (80, 80),
        dtype=bool,
    )

    mask[10:50, 20:65] = True

    transform = rasterio.Affine(
        0.20,
        0.03,
        500000.0,
        0.02,
        -0.20,
        4100000.0,
    )

    _compare(
        mask,
        transform,
        tolerance=1e-7,
    )


def test_empty_mask():
    mask = np.zeros(
        (64, 64),
        dtype=bool,
    )

    transform = from_origin(
        0,
        100,
        1,
        1,
    )

    assert mask_to_polygons(
        mask,
        transform,
    ) == []