from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import rasterio
from rasterio.mask import mask
from shapely.geometry import box, mapping, Polygon
from shapely.ops import transform as shp_transform

from pyproj import CRS, Transformer


@dataclass
class TrimResult:
    out_path: Path
    buffer_m: float
    src_crs: CRS
    used_projected_crs: CRS
    out_shape: Tuple[int, int]
    out_transform: rasterio.Affine


def _is_geographic(crs: CRS) -> bool:
    try:
        return crs.is_geographic
    except Exception:
        return False


def _guess_utm_crs(lon: float, lat: float) -> CRS:
    """
    Pick a reasonable UTM CRS from a lon/lat coordinate.
    """
    zone = int((lon + 180.0) // 6.0) + 1
    if lat >= 0:
        epsg = 32600 + zone  # WGS84 / UTM zone (north)
    else:
        epsg = 32700 + zone  # WGS84 / UTM zone (south)
    return CRS.from_epsg(epsg)


def _footprint_polygon(src: rasterio.io.DatasetReader) -> Polygon:
    """
    Footprint polygon from raster bounds (rectangular).
    """
    b = src.bounds
    return box(b.left, b.bottom, b.right, b.top)


def _buffer_inward_polygon_m(
    poly_in_src_crs: Polygon,
    src_crs: CRS,
    buffer_m: float,
    force_projected_crs: Optional[CRS] = None,
) -> Tuple[Polygon, CRS]:
    """
    Returns (buffered_polygon_in_src_crs, used_projected_crs)
    Buffer distance is interpreted in meters.
    """
    if buffer_m <= 0:
        raise ValueError(f"buffer_m must be > 0, got {buffer_m}")

    # If src CRS is projected in meters, buffer directly.
    if (not _is_geographic(src_crs)) and (src_crs.axis_info and src_crs.axis_info[0].unit_name.lower() in {"metre", "meter"}):
        buffered = poly_in_src_crs.buffer(-buffer_m)
        return buffered, src_crs

    # Otherwise buffer in a projected CRS.
    if force_projected_crs is not None:
        proj_crs = CRS.from_user_input(force_projected_crs)
    else:
        # Pick UTM based on polygon centroid (assume lon/lat if geographic)
        cx, cy = poly_in_src_crs.centroid.x, poly_in_src_crs.centroid.y
        if _is_geographic(src_crs):
            lon, lat = cx, cy
            proj_crs = _guess_utm_crs(lon, lat)
        else:
            # Projected but not meters (e.g., feet) – still use a local UTM by transforming centroid to WGS84 first
            to_wgs84 = Transformer.from_crs(src_crs, CRS.from_epsg(4326), always_xy=True).transform
            lon, lat = shp_transform(to_wgs84, poly_in_src_crs.centroid).coords[0]
            proj_crs = _guess_utm_crs(lon, lat)

    to_proj = Transformer.from_crs(src_crs, proj_crs, always_xy=True).transform
    to_src = Transformer.from_crs(proj_crs, src_crs, always_xy=True).transform

    poly_proj = shp_transform(to_proj, poly_in_src_crs)
    buffered_proj = poly_proj.buffer(-buffer_m)

    if buffered_proj.is_empty:
        raise ValueError(
            f"Buffer of {buffer_m} m is too large; buffered footprint became empty."
        )

    buffered_src = shp_transform(to_src, buffered_proj)
    return buffered_src, proj_crs


def trim_ortho_boundary(
    in_tif: Union[str, Path],
    out_tif: Union[str, Path],
    buffer_m: float = 5.0,
    force_projected_crs: Optional[Union[str, CRS]] = None,
    overwrite: bool = False,
    crop: bool = True,
    all_touched: bool = False,
) -> TrimResult:
    """
    Trim orthomosaic boundary inward by buffer_m (meters), then mask/crop.

    Parameters
    ----------
    in_tif : path
        Input orthomosaic GeoTIFF.
    out_tif : path
        Output trimmed GeoTIFF.
    buffer_m : float
        Inward buffer distance in meters (e.g., 5.0).
    force_projected_crs : optional
        Force buffering to happen in this projected CRS (EPSG string like "EPSG:32612").
        If None, a local UTM CRS is chosen when needed.
    overwrite : bool
        Overwrite output if exists.
    crop : bool
        If True, output is cropped to buffered polygon bounds.
        If False, output keeps original extent but masks outside buffered polygon.
    all_touched : bool
        Passed to rasterio.mask.mask to include any pixel touched by geometry.

    Returns
    -------
    TrimResult
    """
    in_tif = Path(in_tif)
    out_tif = Path(out_tif)

    if not in_tif.exists():
        raise FileNotFoundError(f"Input file not found: {in_tif}")

    if out_tif.exists():
        if overwrite:
            out_tif.unlink()
        else:
            raise FileExistsError(f"Output exists: {out_tif} (use overwrite=True)")

    with rasterio.open(in_tif) as src:
        if src.crs is None:
            raise ValueError("Input raster has no CRS. Buffering in meters requires a CRS.")

        src_crs = CRS.from_user_input(src.crs)
        footprint = _footprint_polygon(src)

        proj_crs_in = CRS.from_user_input(force_projected_crs) if force_projected_crs else None
        buffered_poly, used_proj = _buffer_inward_polygon_m(
            footprint, src_crs=src_crs, buffer_m=buffer_m, force_projected_crs=proj_crs_in
        )

        if buffered_poly.is_empty:
            raise ValueError("Buffered polygon is empty. Reduce buffer_m.")

        geom = [mapping(buffered_poly)]

        out_img, out_transform = mask(
            src,
            geom,
            crop=crop,
            nodata=src.nodata,
            all_touched=all_touched,
        )

        # If src.nodata is None, rasterio.mask will still mask using fill; we set a nodata
        out_nodata = src.nodata
        if out_nodata is None:
            # pick a safe nodata for common integer rasters; for float use NaN
            if np.issubdtype(out_img.dtype, np.floating):
                out_nodata = np.nan
            else:
                out_nodata = 0

        meta = src.meta.copy()
        meta.update(
            {
                "height": out_img.shape[1],
                "width": out_img.shape[2],
                "transform": out_transform,
                "nodata": out_nodata,
            }
        )

        out_tif.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_tif, "w", **meta) as dst:
            dst.write(out_img)

    return TrimResult(
        out_path=out_tif,
        buffer_m=buffer_m,
        src_crs=src_crs,
        used_projected_crs=used_proj,
        out_shape=(meta["height"], meta["width"]),
        out_transform=out_transform,
    )