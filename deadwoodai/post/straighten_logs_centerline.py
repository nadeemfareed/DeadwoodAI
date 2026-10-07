#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
DeadwoodAI - Straighten log polygons + derive centerlines.

Exports:
  - smooth_log_polygon(poly) -> Polygon | None
  - straighten_logs(gdf_m) -> GeoDataFrame (POLYGON)
  - polygons_to_centerlines(gdf_polys) -> GeoDataFrame (LINESTRING)
"""

from __future__ import annotations

import math
from typing import Optional, List

import numpy as np
import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon, LineString
from shapely.ops import unary_union

from deadwoodai.utils.progress import ProgressManager


# -------------------------
# Basic validity helpers
# -------------------------
def ensure_valid(geom):
    if geom is None or geom.is_empty:
        return None
    try:
        if not geom.is_valid:
            geom = geom.buffer(0)
        return geom
    except Exception:
        try:
            return geom.buffer(0)
        except Exception:
            return None


def _largest_poly(geom):
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom
    if isinstance(geom, MultiPolygon):
        return max(list(geom.geoms), key=lambda g: g.area) if len(geom.geoms) else None
    return None


# -------------------------
# Metrics (minimal)
# -------------------------
def compute_metrics(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gdf.copy()
    out["area_m2"] = out.geometry.area.astype(float)
    out["perim_m"] = out.geometry.length.astype(float)

    mbg_len = []
    mbg_wid = []
    elong = []
    compact = []

    for geom in out.geometry:
        poly = _largest_poly(geom)
        if poly is None or poly.is_empty:
            mbg_len.append(float("nan"))
            mbg_wid.append(float("nan"))
            elong.append(float("nan"))
            compact.append(float("nan"))
            continue

        mrr = poly.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        edges = []
        for i in range(4):
            x1, y1 = coords[i]
            x2, y2 = coords[i + 1]
            edges.append(math.hypot(x2 - x1, y2 - y1))
        L = float(max(edges))
        W = float(min(edges))
        mbg_len.append(L)
        mbg_wid.append(W)
        elong.append(L / W if W > 0 else float("nan"))

        A = float(poly.area)
        P = float(poly.length)
        compact.append((4.0 * math.pi * A) / (P * P) if P > 0 else float("nan"))

    out["mbg_len_m"] = mbg_len
    out["mbg_wid_m"] = mbg_wid
    out["elong"] = elong
    out["compact"] = compact
    return out


# -------------------------
# Straightening helpers
# -------------------------
def _rdp(points: np.ndarray, eps: float) -> np.ndarray:
    """Ramer–Douglas–Peucker for polyline simplification."""
    if len(points) < 3:
        return points

    start = points[0]
    end = points[-1]
    seg = end - start
    seg_len2 = float(np.dot(seg, seg))
    if seg_len2 == 0:
        dists = np.linalg.norm(points - start, axis=1)
    else:
        t = np.clip(np.dot(points - start, seg) / seg_len2, 0.0, 1.0)
        proj = start + np.outer(t, seg)
        dists = np.linalg.norm(points - proj, axis=1)

    idx = int(np.argmax(dists))
    dmax = float(dists[idx])
    if dmax > eps:
        left = _rdp(points[: idx + 1], eps)
        right = _rdp(points[idx:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([start, end])


def _chaikin(points: np.ndarray, iters: int = 2) -> np.ndarray:
    if len(points) < 3:
        return points
    pts = points.copy()
    for _ in range(iters):
        new_pts = [pts[0]]
        for i in range(len(pts) - 1):
            p = pts[i]
            q = pts[i + 1]
            new_pts.append(0.75 * p + 0.25 * q)
            new_pts.append(0.25 * p + 0.75 * q)
        new_pts.append(pts[-1])
        pts = np.asarray(new_pts, dtype=float)
    return pts


def _centerline_from_mrr(poly: Polygon) -> Optional[LineString]:
    """Centerline ≈ long diagonal of minimum rotated rectangle."""
    mrr = poly.minimum_rotated_rectangle
    coords = list(mrr.exterior.coords)[:4]  # 4 corners
    best = None
    best_d = -1.0
    for i in range(4):
        for j in range(i + 1, 4):
            d = math.hypot(coords[i][0] - coords[j][0], coords[i][1] - coords[j][1])
            if d > best_d:
                best_d = d
                best = (coords[i], coords[j])
    if best is None:
        return None
    return LineString([best[0], best[1]])


def smooth_log_polygon(
    poly: Polygon,
    rdp_tol: float = 0.15,
    chaikin_iters: int = 2,
) -> Optional[Polygon]:
    """
    Straighten a log polygon by:
      - extracting a stable centerline (MRR long axis)
      - simplifying/smoothing that line
      - rebuilding polygon by buffering centerline with half-width
    """
    poly = ensure_valid(poly)
    poly = _largest_poly(poly)
    if poly is None or poly.is_empty:
        return None

    cl = _centerline_from_mrr(poly)
    if cl is None or cl.length <= 0:
        return None

    pts = np.asarray(cl.coords, dtype=float)
    pts = _rdp(pts, rdp_tol)
    pts = _chaikin(pts, iters=chaikin_iters)
    cl2 = LineString(pts.tolist())
    if cl2.length <= 0:
        return None

    mrr = poly.minimum_rotated_rectangle
    coords = list(mrr.exterior.coords)
    edges = []
    for i in range(4):
        x1, y1 = coords[i]
        x2, y2 = coords[i + 1]
        edges.append(math.hypot(x2 - x1, y2 - y1))
    width = float(min(edges))
    if not math.isfinite(width) or width <= 0:
        return None

    rebuilt = cl2.buffer(width / 2.0, cap_style=2, join_style=2)  # flat caps, sharp joins
    rebuilt = ensure_valid(rebuilt)
    if rebuilt is None or rebuilt.is_empty:
        return None

    rebuilt = rebuilt.intersection(poly.buffer(width * 0.25))
    rebuilt = ensure_valid(rebuilt)
    if rebuilt is None or rebuilt.is_empty:
        return None

    if isinstance(rebuilt, MultiPolygon):
        rebuilt = max(list(rebuilt.geoms), key=lambda g: g.area)

    return rebuilt


def straighten_logs(
    gdf_m: gpd.GeoDataFrame,
    min_area_m2: float = 0.5,
    elong_min: float = 8.0,
    compact_max: float = 0.30,
    show_progress: bool = True,
) -> gpd.GeoDataFrame:
    """
    Apply smoothing ONLY to log-like shapes (gate by metrics).
    """
    gdf0 = gdf_m.copy()
    crs_back = gdf0.crs

    gdf_m = gdf0.copy()
    gdf_m["geometry"] = gdf_m["geometry"].apply(ensure_valid)
    gdf_m = gdf_m[gdf_m.geometry.notna() & ~gdf_m.geometry.is_empty].copy()
    gdf_m = compute_metrics(gdf_m).reset_index(drop=True)

    out_geoms: List[Optional[Polygon]] = []

    with ProgressManager(enabled=show_progress) as pm:
        for _, row in pm.track(list(gdf_m.iterrows()), total=len(gdf_m), description="Straightening polygons"):
            geom = ensure_valid(row.geometry)
            poly = _largest_poly(geom)
            if poly is None:
                out_geoms.append(None)
                continue

            area_m2 = float(row.get("area_m2", poly.area))
            elong = float(row.get("elong", 0.0))
            compact = float(row.get("compact", 1.0))

            is_log = (area_m2 >= min_area_m2) and (elong >= elong_min) and (compact <= compact_max)
            if not is_log:
                out_geoms.append(poly)
                continue

            sm = smooth_log_polygon(poly)
            out_geoms.append(sm if sm is not None else poly)

    out = gdf_m.copy()
    out["geometry"] = out_geoms
    out = out[out.geometry.notna() & ~out.geometry.is_empty].copy()
    out = compute_metrics(out)

    if crs_back is not None and out.crs is not None and str(out.crs) != str(crs_back):
        out = out.to_crs(crs_back)
    return out


def polygons_to_centerlines(
    gdf_polys: gpd.GeoDataFrame,
    id_field: str = "log_id",
    show_progress: bool = True,
) -> gpd.GeoDataFrame:
    """
    Produce a LineString centerline per polygon + length_m field.
    """
    rows = []
    items = list(gdf_polys.iterrows())

    with ProgressManager(enabled=show_progress) as pm:
        for i, row in pm.track(items, total=len(items), description="Building centerlines"):
            geom = ensure_valid(row.geometry)
            poly = _largest_poly(geom)
            if poly is None or poly.is_empty:
                continue

            cl = _centerline_from_mrr(poly)
            if cl is None or cl.length <= 0:
                continue

            rid = row.get(id_field, i + 1)
            rows.append({id_field: rid, "length_m": float(cl.length), "geometry": cl})

    return gpd.GeoDataFrame(rows, geometry="geometry", crs=gdf_polys.crs)