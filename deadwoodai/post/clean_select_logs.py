#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
DeadwoodAI - Clean raw SAM polygons and select LOGS ONLY.

Goal:
  STEP-1 stable cleaning BEFORE any merging:
    Stage A: remove tile artifacts (square tile edges / rectangles)
    Stage B: remove huge blobs (largest-area patches)
    Final : select logs-only using shape thresholds

Outputs (written by CLI):
  - raw_metrics_cleaned.shp   (after Stage A+B)
  - logs_only.shp             (final selected logs only)

Notes:
  - Works best if input CRS is projected meters. If input is geographic,
    it auto-projects to a local UTM zone (meters) based on dataset centroid.
"""

import argparse
import math
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon


# -------------------------
# Geometry helpers
# -------------------------
def _largest_poly(geom):
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom
    if isinstance(geom, MultiPolygon):
        return max(list(geom.geoms), key=lambda g: g.area) if len(geom.geoms) else None
    return None


def _ensure_valid(geom):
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


def _min_rot_rect_fill(poly: Polygon) -> float:
    """area / area(minimum rotated rectangle). Close to 1.0 => very rectangle-like."""
    if poly is None or poly.is_empty:
        return float("nan")
    mrr = poly.minimum_rotated_rectangle
    a = float(poly.area)
    b = float(mrr.area) if mrr is not None else 0.0
    if b <= 0:
        return float("nan")
    return a / b


# -------------------------
# CRS helpers
# -------------------------
def _is_projected_meters(crs) -> bool:
    if crs is None:
        return False
    try:
        return bool(crs.is_projected)
    except Exception:
        return False


def _auto_utm_epsg_from_lonlat(lon: float, lat: float) -> int:
    # UTM zones: 1..60
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    if lat >= 0:
        return 32600 + zone  # WGS84 / UTM Northern
    return 32700 + zone      # WGS84 / UTM Southern


def ensure_projected_meters(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    If input is geographic or missing CRS, reproject to an auto-chosen UTM zone.
    If already projected, keep as-is.
    """
    if gdf.crs is None:
        # assume WGS84 if missing, then project
        gdf = gdf.set_crs(4326, allow_override=True)

    if _is_projected_meters(gdf.crs):
        return gdf

    # geographic: use centroid to pick UTM
    centroid = gdf.to_crs(4326).unary_union.centroid
    epsg = _auto_utm_epsg_from_lonlat(float(centroid.x), float(centroid.y))
    return gdf.to_crs(epsg)


# -------------------------
# Metrics
# -------------------------
def add_shape_metrics(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Adds (meters):
      area_m2, perim_m, mbg_len_m, mbg_wid_m, lw_ratio, elong, compact, rect_fill
    """
    out = gdf.copy()

    geoms = []
    for g in out.geometry:
        p = _largest_poly(_ensure_valid(g))
        geoms.append(p if p is not None else g)
    out["geometry"] = geoms
    out = out[out.geometry.notna() & ~out.geometry.is_empty].copy()

    out["area_m2"] = out.geometry.area.astype(float)
    out["perim_m"] = out.geometry.length.astype(float)

    mbg_len = []
    mbg_wid = []
    lw_ratio = []
    elong = []
    compact = []
    rect_fill = []

    for geom in out.geometry:
        poly = _largest_poly(geom)
        if poly is None or poly.is_empty:
            mbg_len.append(float("nan"))
            mbg_wid.append(float("nan"))
            lw_ratio.append(float("nan"))
            elong.append(float("nan"))
            compact.append(float("nan"))
            rect_fill.append(float("nan"))
            continue

        mrr = poly.minimum_rotated_rectangle
        if mrr is None or mrr.is_empty:
            mbg_len.append(float("nan"))
            mbg_wid.append(float("nan"))
        else:
            coords = list(mrr.exterior.coords)
            # rectangle edges lengths (first 4 segments)
            edges = []
            for i in range(4):
                x1, y1 = coords[i]
                x2, y2 = coords[i + 1]
                edges.append(math.hypot(x2 - x1, y2 - y1))
            L = float(max(edges))
            W = float(min(edges))
            mbg_len.append(L)
            mbg_wid.append(W)

        L = mbg_len[-1]
        W = mbg_wid[-1]
        if not (math.isfinite(L) and math.isfinite(W)) or W <= 0:
            lw_ratio.append(float("nan"))
            elong.append(float("nan"))
        else:
            lw_ratio.append(L / W)
            elong.append(L / W)

        # compactness: 4πA/P^2 (circle=1, spiky/elongated->0)
        A = float(poly.area)
        P = float(poly.length)
        if P <= 0:
            compact.append(float("nan"))
        else:
            compact.append((4.0 * math.pi * A) / (P * P))

        rect_fill.append(_min_rot_rect_fill(poly))

    out["mbg_len_m"] = mbg_len
    out["mbg_wid_m"] = mbg_wid
    out["lw_ratio"] = lw_ratio
    out["elong"] = elong
    out["compact"] = compact
    out["rect_fill"] = rect_fill
    return out


# -------------------------
# Cleaning stages
# -------------------------
def stage_a_remove_tile_boxes(
    gdfm: gpd.GeoDataFrame,
    rect_fill_min: float = 0.92,
    max_elong_for_box: float = 3.0,
    min_area_for_box: float = 10.0,
) -> gpd.GeoDataFrame:
    """
    Remove square/rectangular tile artifacts:
      - very rectangle-like (rect_fill high)
      - not very elongated (elong low)
      - sufficiently large (area high)
    """
    df = gdfm.copy()
    is_box = (
        (df["rect_fill"] >= rect_fill_min)
        & (df["elong"] <= max_elong_for_box)
        & (df["area_m2"] >= min_area_for_box)
    )
    return df.loc[~is_box].copy()


def stage_b_remove_huge_blobs(
    gdfm: gpd.GeoDataFrame,
    max_area_m2: float = 250.0,
    max_mbg_wid_m: float = 6.0,
    max_mbg_len_m: float = 80.0,
) -> gpd.GeoDataFrame:
    """
    Remove huge patches (usually false positives):
      - extremely large area OR
      - extremely wide OR
      - extremely long (often big connected patch)
    """
    df = gdfm.copy()
    bad = (
        (df["area_m2"] >= max_area_m2)
        | (df["mbg_wid_m"] >= max_mbg_wid_m)
        | (df["mbg_len_m"] >= max_mbg_len_m)
    )
    return df.loc[~bad].copy()


def select_logs_only(
    gdfm: gpd.GeoDataFrame,
    min_area_m2: float = 0.5,
    min_len_m: float = 1.0,
    max_wid_m: float = 2.5,
    min_lw_ratio: float = 6.0,
    min_elong: float = 6.0,
    max_compact: float = 0.30,
) -> gpd.GeoDataFrame:
    """
    Final logs-only selection (shape gate).
    """
    df = gdfm.copy()

    ok = (
        (df["area_m2"] >= float(min_area_m2))
        & (df["mbg_len_m"] >= float(min_len_m))
        & (df["mbg_wid_m"] <= float(max_wid_m))
        & (df["lw_ratio"] >= float(min_lw_ratio))
        & (df["elong"] >= float(min_elong))
    )

    if max_compact is not None and max_compact > 0:
        ok = ok & (df["compact"] <= float(max_compact))

    out = df.loc[ok].copy()
    out = out.reset_index(drop=True)
    out["log_id"] = range(1, len(out) + 1)
    return out


# -------------------------
# IO
# -------------------------
def read_vector(path: Path, layer: str | None = None) -> gpd.GeoDataFrame:
    path = Path(path)
    if path.suffix.lower() == ".gpkg":
        return gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
    return gpd.read_file(path)


def write_shp(gdf: gpd.GeoDataFrame, out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out_path, driver="ESRI Shapefile")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input .shp or .gpkg")
    ap.add_argument("--layer", default=None, help="GPKG layer (if applicable)")
    ap.add_argument("--outdir", required=True, help="Output folder")
    # Stage A
    ap.add_argument("--rect_fill_min", type=float, default=0.92)
    ap.add_argument("--box_max_elong", type=float, default=3.0)
    ap.add_argument("--box_min_area", type=float, default=10.0)
    # Stage B
    ap.add_argument("--max_area", type=float, default=250.0)
    ap.add_argument("--max_wid", type=float, default=6.0)
    ap.add_argument("--max_len", type=float, default=80.0)
    # logs
    ap.add_argument("--min_area", type=float, default=0.5)
    ap.add_argument("--min_len", type=float, default=1.0)
    ap.add_argument("--log_max_wid", type=float, default=2.5)
    ap.add_argument("--min_lw", type=float, default=6.0)
    ap.add_argument("--min_elong", type=float, default=6.0)
    ap.add_argument("--max_compact", type=float, default=0.30)

    args = ap.parse_args()
    in_path = Path(args.inp)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    gdf = read_vector(in_path, layer=args.layer)
    if gdf.empty:
        raise SystemExit("❌ Input has 0 features.")

    gdf = ensure_projected_meters(gdf)
    gdfm = add_shape_metrics(gdf)

    a = stage_a_remove_tile_boxes(
        gdfm,
        rect_fill_min=args.rect_fill_min,
        max_elong_for_box=args.box_max_elong,
        min_area_for_box=args.box_min_area,
    )

    b = stage_b_remove_huge_blobs(
        a,
        max_area_m2=args.max_area,
        max_mbg_wid_m=args.max_wid,
        max_mbg_len_m=args.max_len,
    )

    cleaned_path = outdir / "raw_metrics_cleaned.shp"
    write_shp(b, cleaned_path)
    print(f"✅ wrote: {cleaned_path}  (n={len(b)})")

    logs = select_logs_only(
        b,
        min_area_m2=args.min_area,
        min_len_m=args.min_len,
        max_wid_m=args.log_max_wid,
        min_lw_ratio=args.min_lw,
        min_elong=args.min_elong,
        max_compact=args.max_compact,
    )

    logs_path = outdir / "logs_only.shp"
    write_shp(logs, logs_path)
    print(f"✅ wrote: {logs_path}  (n={len(logs)})")


if __name__ == "__main__":
    main()
