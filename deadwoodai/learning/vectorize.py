"""Convert a CNN wood-probability raster into georeferenced candidates."""
from __future__ import annotations

import math
import os
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import fiona
import numpy as np
import rasterio
from pyproj import CRS
from rasterio.features import geometry_mask, geometry_window, shapes
from rasterio.windows import Window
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


def _rgb_band_indexes(source) -> list[int] | None:
    """Select identifiable uint8 RGB channels; return None when unavailable."""
    colors = [getattr(channel, "name", "undefined") for channel in source.colorinterp]
    if all(channel in colors for channel in ("red", "green", "blue")):
        indexes = [colors.index(channel) + 1 for channel in ("red", "green", "blue")]
    elif source.count == 3:
        # Three-band inputs without color tags are conventionally RGB in this
        # workflow; for multiband data, never guess which band is blue.
        indexes = [1, 2, 3]
    else:
        return None
    if any(source.dtypes[index - 1] != "uint8" for index in indexes):
        return None
    return indexes


def _candidate_pixel_evidence(
    probability_source,
    values: np.ndarray,
    valid: np.ndarray,
    geometry,
    rgb_source=None,
    rgb_indexes: list[int] | None = None,
) -> dict[str, float | None]:
    """Summarize CNN confidence and optional RGB proxies inside one polygon."""
    result: dict[str, float | None] = {
        "p_mean": None, "p_median": None, "p_p90": None, "p_frac75": None,
        "r_mean": None, "g_mean": None, "b_mean": None,
        "brown_idx": None, "green_idx": None, "ngrdi": None, "vari": None,
    }
    try:
        window = geometry_window(probability_source, [mapping(geometry)])
        window = window.round_offsets().round_lengths().intersection(
            Window(0, 0, values.shape[1], values.shape[0])
        )
    except (ValueError, rasterio.errors.WindowError):
        return result
    height, width = int(window.height), int(window.width)
    if height <= 0 or width <= 0:
        return result
    row, col = int(window.row_off), int(window.col_off)
    local_valid = valid[row:row + height, col:col + width]
    inside = geometry_mask(
        [mapping(geometry)],
        out_shape=(height, width),
        transform=probability_source.window_transform(window),
        invert=True,
    ) & local_valid
    p = values[row:row + height, col:col + width][inside].astype(np.float64)
    if not p.size:
        return result
    result.update({
        "p_mean": float(p.mean()),
        "p_median": float(np.median(p)),
        "p_p90": float(np.quantile(p, 0.90)),
        "p_frac75": float(np.mean(p >= 0.75)),
    })
    if rgb_source is None or rgb_indexes is None:
        return result
    rgb = rgb_source.read(rgb_indexes, window=window).astype(np.float64)
    rgb_valid = np.all(rgb_source.read_masks(rgb_indexes, window=window) > 0, axis=0)
    selected = inside & rgb_valid
    if not np.any(selected):
        return result
    red, green, blue = (band[selected] for band in rgb)
    eps = 1e-9
    result.update({
        "r_mean": float(red.mean()),
        "g_mean": float(green.mean()),
        "b_mean": float(blue.mean()),
        "brown_idx": float(np.mean((red - green) / (red + green + blue + eps))),
        "green_idx": float(np.mean((2 * green - red - blue) / (2 * green + red + blue + eps))),
        "ngrdi": float(np.mean((green - red) / (green + red + eps))),
        "vari": float(np.mean((green - red) / (green + red - blue + eps))),
    })
    return result


def vectorize_probability(
    probability_path: str | Path,
    output_path: str | Path,
    *,
    threshold: float = 0.5,
    min_area_m2: float = 0.0,
    image_path: str | Path | None = None,
    mask_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Polygonize thresholded CNN probabilities and save candidate evidence.

    The binary mask uses ``probability >= threshold``. Polygon regions use
    8-connectivity, matching the study's candidate extraction. Invalid diagonal
    contacts are repaired before the minimum-area test; regions below the
    cutoff are discarded. Candidate IDs retain the original raster-polygon
    sequence, so filtered regions leave ID gaps. Every feature stores pixel-level
    CNN probability summaries; when aligned RGB imagery is supplied, visible-band
    means and color-index proxies are added. These values are evidence fields,
    not automatic wood/non-wood decisions.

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
    image_path = Path(image_path).expanduser() if image_path is not None else None
    if image_path is not None and not image_path.is_file():
        raise FileNotFoundError(f"RGB image not found: {image_path}")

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
        image_context = rasterio.open(image_path) if image_path is not None else nullcontext(None)
        with rasterio.open(probability_path) as source, image_context as rgb_source:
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

            rgb_indexes = None
            if rgb_source is not None:
                if (
                    rgb_source.width != source.width
                    or rgb_source.height != source.height
                    or rgb_source.transform != source.transform
                    or rgb_source.crs != source.crs
                ):
                    raise ValueError("RGB image and probability raster must share the same grid and CRS")
                rgb_indexes = _rgb_band_indexes(rgb_source)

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
                    ("p_mean", "float"),
                    ("p_median", "float"),
                    ("p_p90", "float"),
                    ("p_frac75", "float"),
                    ("r_mean", "float"),
                    ("g_mean", "float"),
                    ("b_mean", "float"),
                    ("brown_idx", "float"),
                    ("green_idx", "float"),
                    ("ngrdi", "float"),
                    ("vari", "float"),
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
                    evidence = _candidate_pixel_evidence(
                        source, values, valid, geometry, rgb_source, rgb_indexes
                    )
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
                                **evidence,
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


def select_candidates_by_mean_probability(
    candidate_path: str | Path,
    output_path: str | Path,
    *,
    minimum_mean_probability: float,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create an optional object-evidence selection while preserving raw candidates.

    The input GeoPackage remains untouched. Candidate objects are retained when
    their mean per-pixel wood probability meets the requested threshold. RGB
    proxies are intentionally not used as hard filters because their behavior
    varies across imagery and model architectures.
    """
    import geopandas as gpd

    candidate_path = Path(candidate_path).expanduser()
    output_path = Path(output_path).expanduser()
    if not candidate_path.is_file():
        raise FileNotFoundError(f"Candidate polygons not found: {candidate_path}")
    if not math.isfinite(float(minimum_mean_probability)) or not 0 <= float(minimum_mean_probability) <= 1:
        raise ValueError("minimum_mean_probability must be finite and between 0 and 1")
    if candidate_path.resolve() == output_path.resolve():
        raise ValueError("Selected candidates must be written to a separate output path")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Selected candidate output already exists: {output_path}")

    frame = gpd.read_file(candidate_path)
    if "p_mean" not in frame.columns:
        raise ValueError("Candidate layer has no per-polygon mean wood probability ('p_mean')")
    probabilities = np.asarray(frame["p_mean"], dtype=np.float64)
    selected = frame.loc[np.isfinite(probabilities) & (probabilities >= minimum_mean_probability)].copy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.stem}.{uuid.uuid4().hex}.partial.gpkg")
    try:
        selected.to_file(temporary, layer="cnn_candidates_selected", driver="GPKG", index=False)
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "candidate_count": len(frame),
        "selected_count": len(selected),
        "minimum_mean_probability": float(minimum_mean_probability),
        "input_vector": str(candidate_path.resolve()),
        "selected_vector": str(output_path.resolve()),
    }
