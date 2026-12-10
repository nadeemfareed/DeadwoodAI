"""Convert a CNN wood-probability raster into georeferenced candidates."""
from __future__ import annotations

import math
import os
import uuid
from pathlib import Path
from typing import Any

import fiona
import numpy as np
import rasterio
from pyproj import CRS
from rasterio.features import shapes
from shapely.geometry import MultiPolygon, mapping, shape

try:
    from shapely.validation import make_valid
except ImportError:  # pragma: no cover - compatibility with older Shapely
    make_valid = None


def _polygonal_geometry(geometry):
    """Repair a rasterized region and retain only its polygonal parts."""
    if geometry is None or geometry.is_empty:
        return None
    if not geometry.is_valid:
        geometry = make_valid(geometry) if make_valid is not None else geometry.buffer(0)
    if geometry.is_empty:
        return None

    if geometry.geom_type == "Polygon":
        parts = [geometry]
    elif geometry.geom_type == "MultiPolygon":
        parts = list(geometry.geoms)
    elif geometry.geom_type == "GeometryCollection":
        parts = [
            part
            for part in geometry.geoms
            if part.geom_type == "Polygon" and not part.is_empty
        ]
        if not parts:
            parts = [
                polygon
                for part in geometry.geoms
                if part.geom_type == "MultiPolygon"
                for polygon in part.geoms
                if not polygon.is_empty
            ]
    else:
        return None

    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    # Preserve separate lobes created when an 8-connected raster region only
    # touches diagonally. Unary union would turn that contact into an invalid ring.
    return MultiPolygon(parts)


def _metric_dimensions(geometry) -> tuple[float, float, float]:
    """Return major side, minor side, and their ratio for a polygon."""
    rectangle = geometry.minimum_rotated_rectangle
    if rectangle.is_empty or rectangle.geom_type != "Polygon":
        return 0.0, 0.0, 0.0
    coordinates = np.asarray(rectangle.exterior.coords, dtype=np.float64)
    if coordinates.shape[0] < 4:
        return 0.0, 0.0, 0.0
    edges = np.hypot(np.diff(coordinates[:, 0]), np.diff(coordinates[:, 1]))
    edges = edges[edges > 0]
    if not edges.size:
        return 0.0, 0.0, 0.0
    length_m = float(edges.max())
    width_m = float(edges.min())
    elongation = length_m / width_m if width_m > 0 else 0.0
    return length_m, width_m, elongation


def vectorize_probability(
    probability_path: str | Path,
    output_path: str | Path,
    *,
    threshold: float = 0.5,
    min_area_m2: float = 0.1,
    mask_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Polygonize thresholded CNN probabilities and save candidate metrics.

    The binary mask uses ``probability >= threshold``. Polygon regions use
    8-connectivity, matching the study's candidate extraction. Invalid diagonal
    contacts are repaired before the minimum-area test; regions below the
    cutoff are discarded. Candidate IDs retain the original raster-polygon
    sequence, so filtered regions leave ID gaps.

    The probability raster must be a single-band raster in a projected CRS whose
    horizontal units are metres. Candidate geometries and the optional mask
    retain the input raster's transform and CRS.
    """
    probability_path = Path(probability_path).expanduser()
    output_path = Path(output_path).expanduser()
    if not probability_path.is_file():
        raise FileNotFoundError(f"Probability raster not found: {probability_path}")
    if output_path.suffix.lower() != ".gpkg":
        raise ValueError("Candidate output must use the .gpkg extension")
    if not math.isfinite(float(threshold)) or not 0 <= float(threshold) <= 1:
        raise ValueError("threshold must be finite and between 0 and 1")
    if not math.isfinite(float(min_area_m2)) or float(min_area_m2) < 0:
        raise ValueError("min_area_m2 must be finite and non-negative")

    threshold = float(threshold)
    min_area_m2 = float(min_area_m2)
    if mask_path is None:
        threshold_code = int(round(threshold * 100))
        mask_path = output_path.with_name(f"cnn_mask_{threshold_code:03d}.tif")
    else:
        mask_path = Path(mask_path).expanduser()
    if mask_path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("Mask output must use the .tif or .tiff extension")

    resolved_probability = probability_path.resolve()
    resolved_output = output_path.resolve()
    resolved_mask = mask_path.resolve()
    if resolved_output == resolved_probability or resolved_mask == resolved_probability:
        raise ValueError("Output paths must not overwrite the probability raster")
    if resolved_output == resolved_mask:
        raise ValueError("The candidate GeoPackage and mask raster need different paths")
    if not overwrite and (output_path.exists() or mask_path.exists()):
        existing = output_path if output_path.exists() else mask_path
        raise FileExistsError(f"Output already exists: {existing}; pass overwrite=True to replace it")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    output_tmp = output_path.with_name(
        f".{output_path.stem}.{uuid.uuid4().hex}.tmp.gpkg"
    )
    mask_tmp = mask_path.with_name(
        f".{mask_path.stem}.{uuid.uuid4().hex}.tmp.tif"
    )

    try:
        with rasterio.open(probability_path) as source:
            if source.count != 1:
                raise ValueError(
                    f"Expected a single-band probability raster; found {source.count} bands"
                )
            if source.crs is None:
                raise ValueError("Probability raster has no CRS; a projected metre CRS is required")
            crs = CRS.from_user_input(source.crs)
            if not crs.is_projected or not crs.axis_info:
                raise ValueError("Probability raster CRS must be projected with metre units")
            unit_factors = [axis.unit_conversion_factor for axis in crs.axis_info[:2]]
            if len(unit_factors) < 2 or any(
                factor is None or abs(float(factor) - 1.0) > 1e-9
                for factor in unit_factors
            ):
                raise ValueError("Probability raster CRS horizontal units must be metres")

            transform = source.transform
            pixel_area_m2 = abs(
                float(transform.a) * float(transform.e)
                - float(transform.b) * float(transform.d)
            )
            if not math.isfinite(pixel_area_m2) or pixel_area_m2 <= 0:
                raise ValueError("Probability raster has a degenerate affine transform")

            probability = source.read(1, masked=True)
            values = np.asarray(probability.data)
            valid = (~np.ma.getmaskarray(probability)) & np.isfinite(values)
            if not np.any(valid):
                raise ValueError("Probability raster contains no valid pixels")
            valid_values = values[valid]
            if float(valid_values.min()) < -1e-6 or float(valid_values.max()) > 1.0 + 1e-6:
                raise ValueError("Valid probability values must be in the [0, 1] range")

            mask = np.zeros(values.shape, dtype=np.uint8)
            mask[valid & (values >= threshold)] = 1
            mask[~valid] = 255

            mask_profile = source.profile.copy()
            mask_profile.update(
                driver="GTiff",
                count=1,
                dtype="uint8",
                nodata=255,
                compress="deflate",
                predictor=2,
            )
            with rasterio.open(mask_tmp, "w", **mask_profile) as destination:
                destination.write(mask, 1)
                destination.set_band_description(1, "thresholded_wood_mask")
                destination.update_tags(
                    source_probability=str(probability_path.resolve()),
                    threshold=str(threshold),
                    threshold_operator=">=",
                    connectivity="8",
                    minimum_candidate_area_m2=str(min_area_m2),
                )

            schema = {
                "geometry": "MultiPolygon",
                "properties": [
                    ("candidate_id", "int"),
                    ("source", "str"),
                    ("area_m2", "float"),
                    ("length_m", "float"),
                    ("width_m", "float"),
                    ("elongation", "float"),
                ],
            }
            candidate_count = 0
            candidate_area_m2 = 0.0
            with fiona.open(
                output_tmp,
                mode="w",
                driver="GPKG",
                layer="cnn_candidates",
                schema=schema,
                crs_wkt=crs.to_wkt(),
            ) as destination:
                for candidate_id, (geometry_json, value) in enumerate(
                    shapes(
                        mask,
                        mask=mask == 1,
                        transform=transform,
                        connectivity=8,
                    ),
                    start=1,
                ):
                    if int(value) != 1:
                        continue
                    geometry = _polygonal_geometry(shape(geometry_json))
                    if geometry is None or geometry.is_empty or not geometry.is_valid:
                        continue
                    area_m2 = float(geometry.area)
                    if area_m2 < min_area_m2:
                        continue
                    length_m, width_m, elongation = _metric_dimensions(geometry)
                    if geometry.geom_type == "Polygon":
                        multipolygon = MultiPolygon([geometry])
                    else:
                        multipolygon = geometry
                    destination.write(
                        {
                            "geometry": mapping(multipolygon),
                            "properties": {
                                "candidate_id": int(candidate_id),
                                "source": "CNN",
                                "area_m2": area_m2,
                                "length_m": length_m,
                                "width_m": width_m,
                                "elongation": elongation,
                            },
                        }
                    )
                    candidate_count += 1
                    candidate_area_m2 += area_m2

        os.replace(mask_tmp, mask_path)
        os.replace(output_tmp, output_path)
    finally:
        for temporary in (mask_tmp, output_tmp):
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    return {
        "threshold": threshold,
        "minimum_candidate_area_m2": min_area_m2,
        "candidate_components": candidate_count,
        "candidate_area_m2": candidate_area_m2,
        "pixel_area_m2": pixel_area_m2,
        "connectivity": 8,
        "probability_raster": str(probability_path.resolve()),
        "candidate_vector": str(output_path.resolve()),
        "mask_raster": str(mask_path.resolve()),
    }
