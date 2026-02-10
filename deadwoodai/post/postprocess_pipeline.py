#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
DeadwoodAI - Postprocess pipeline (single entry point).

Produces:
  1) logs_only.shp                  (selected logs, no merge)
  2) logs_merged.shp                (overlaps merged)
  3) logs_merged_straightened.shp   (merged + straightened)
  4) logs_centerlines.shp           (line layer with length_m)

Usage:
  python deadwoodai/post/postprocess_pipeline.py --in raw_metrics.shp --out_dir post_out --straighten
"""

import argparse
from pathlib import Path

import numpy as np
import geopandas as gpd
from shapely.strtree import STRtree
from shapely.geometry import Polygon, MultiPolygon, GeometryCollection
from shapely.ops import unary_union

from clean_select_logs import (
    read_vector,
    write_shp,
    ensure_projected_meters,
    add_shape_metrics,
    stage_a_remove_tile_boxes,
    stage_b_remove_huge_blobs,
    select_logs_only,
)

from straighten_logs_centerline import (
    ensure_valid,
    straighten_logs,
    polygons_to_centerlines,
)


# -----------------------------
# Geometry helpers (robust)
# -----------------------------
def _polygonal_only(geom):
    """
    Return polygonal geometry only:
      - Polygon/MultiPolygon kept
      - GeometryCollection -> union polygon parts
      - LineString/Point/etc -> None
    """
    if geom is None:
        return None
    try:
        if geom.is_empty:
            return None
    except Exception:
        return None

    gt = geom.geom_type
    if gt == "Polygon" or gt == "MultiPolygon":
        return geom

    if gt == "GeometryCollection":
        polys = []
        for g in geom.geoms:
            if g.geom_type in ("Polygon", "MultiPolygon") and (not g.is_empty):
                polys.append(g)
        if not polys:
            return None
        u = unary_union(polys)
        if u.is_empty:
            return None
        if u.geom_type in ("Polygon", "MultiPolygon"):
            return u
        return None

    return None


def _largest_poly(geom):
    """
    Return a single Polygon (largest by area) when possible.
    """
    geom = _polygonal_only(geom)
    if geom is None:
        return None
    if isinstance(geom, Polygon):
        return geom
    if isinstance(geom, MultiPolygon):
        if len(geom.geoms) == 0:
            return None
        return max(list(geom.geoms), key=lambda g: g.area)
    return None


def _make_valid_largest_poly(geom):
    """
    Ensure valid + keep polygonal + keep largest polygon footprint.
    """
    if geom is None:
        return None
    g = ensure_valid(geom)
    return _largest_poly(g)


def _keep_polygons(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.empty:
        return gdf
    out = gdf.copy()
    out["geometry"] = out.geometry.map(_polygonal_only)
    out = out[out.geometry.notna() & ~out.geometry.is_empty].copy()
    out = out[out.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    out = out.reset_index(drop=True)
    return out


def _keep_lines(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.empty:
        return gdf
    out = gdf.copy()
    out = out[out.geometry.notna() & ~out.geometry.is_empty].copy()
    out = out[out.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()
    out = out.reset_index(drop=True)
    return out


# -----------------------------
# Shapely 1.x / 2.x STRtree compatibility
# -----------------------------
def _query_indices(tree: STRtree, geoms: list, geom):
    """
    Returns candidate indices robustly across Shapely versions.

    - Shapely 2: STRtree.query() returns integer indices (np.int64)
    - Shapely 1.x: STRtree.query() returns geometries
    """
    hits = tree.query(geom)

    # Shapely 2: hits are indices
    if isinstance(hits, (list, tuple, np.ndarray)) and len(hits) > 0:
        first = hits[0]
        if isinstance(first, (int, np.integer)):
            return [int(i) for i in hits]

    # Shapely 1.x: hits are geometries -> map by object id
    id_to_idx = {id(g): i for i, g in enumerate(geoms)}
    out = []
    for h in hits:
        j = id_to_idx.get(id(h), None)
        if j is not None:
            out.append(int(j))
    return out


def merge_overlaps_into_largest(
    gdf: gpd.GeoDataFrame,
    overlap_ratio: float = 0.70,
) -> gpd.GeoDataFrame:
    """
    Merge polygons that overlap heavily by union-ing into the larger.
    overlap_ratio refers to: area(intersection) / area(smaller)

    Designed to collapse duplicate detections from tiling.
    """
    if gdf.empty:
        return gdf

    df = gdf.copy().reset_index(drop=True)

    # force polygon-only, valid, largest footprint
    geoms = [_make_valid_largest_poly(g) for g in df.geometry]
    df["geometry"] = geoms
    df = _keep_polygons(df)

    if df.empty:
        return df

    geoms = list(df.geometry)
    tree = STRtree(geoms)

    dropped = set()
    new_geoms = geoms[:]  # mutable copy

    for i, gi0 in enumerate(geoms):
        if i in dropped:
            continue
        gi = new_geoms[i]
        if gi is None or gi.is_empty:
            dropped.add(i)
            continue

        cand_idx = _query_indices(tree, geoms, gi)
        for j in cand_idx:
            if j == i or j in dropped:
                continue

            gj = new_geoms[j]
            if gj is None or gj.is_empty:
                continue

            inter = gi.intersection(gj)
            if inter.is_empty:
                continue

            a_small = min(float(gi.area), float(gj.area))
            if a_small <= 0:
                continue

            ratio = float(inter.area) / a_small
            if ratio >= overlap_ratio:
                # merge into the larger footprint
                if float(gi.area) >= float(gj.area):
                    merged = _make_valid_largest_poly(gi.union(gj))
                    if merged is not None and (not merged.is_empty):
                        new_geoms[i] = merged
                        gi = merged
                        dropped.add(j)
                else:
                    merged = _make_valid_largest_poly(gi.union(gj))
                    if merged is not None and (not merged.is_empty):
                        new_geoms[j] = merged
                        dropped.add(i)
                        break

    keep = [k for k in range(len(df)) if k not in dropped]
    out = df.iloc[keep].copy().reset_index(drop=True)
    out["geometry"] = [new_geoms[k] for k in keep]
    out = _keep_polygons(out)

    # recompute metrics + ids
    out = add_shape_metrics(out)
    out["log_id"] = range(1, len(out) + 1)
    return out


def run_pipeline(
    in_path: Path,
    out_dir: Path,
    # cleaning stage
    rect_fill_min: float,
    box_max_elong: float,
    box_min_area: float,
    max_area: float,
    max_wid: float,
    max_len: float,
    # log selection
    min_area: float,
    min_len: float,
    log_max_wid: float,
    min_lw: float,
    min_elong: float,
    max_compact: float,
    # merging + straightening
    overlap_ratio: float,
    do_straighten: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    gdf = read_vector(in_path)
    if gdf.empty:
        raise ValueError("Input has 0 features.")

    # meters CRS
    gdf = ensure_projected_meters(gdf)
    gdfm = add_shape_metrics(gdf)

    # STEP A + B cleaning
    a = stage_a_remove_tile_boxes(
        gdfm,
        rect_fill_min=rect_fill_min,
        max_elong_for_box=box_max_elong,
        min_area_for_box=box_min_area,
    )
    b = stage_b_remove_huge_blobs(
        a,
        max_area_m2=max_area,
        max_mbg_wid_m=max_wid,
        max_mbg_len_m=max_len,
    )

    # Save cleaned
    b = _keep_polygons(b)
    write_shp(b, out_dir / "raw_metrics_cleaned.shp")

    # STEP-1 logs only
    logs_only = select_logs_only(
        b,
        min_area_m2=min_area,
        min_len_m=min_len,
        max_wid_m=log_max_wid,
        min_lw_ratio=min_lw,
        min_elong=min_elong,
        max_compact=max_compact,
    )
    logs_only = _keep_polygons(logs_only)
    write_shp(logs_only, out_dir / "logs_only.shp")

    # STEP-2 merge overlaps
    merged = merge_overlaps_into_largest(logs_only, overlap_ratio=overlap_ratio)
    merged = _keep_polygons(merged)
    write_shp(merged, out_dir / "logs_merged.shp")

    # STEP-3 straighten merged
    if do_straighten and len(merged) > 0:
        straight = straighten_logs(
            merged,
            min_area_m2=min_area,
            elong_min=max(min_elong, 8.0),
            compact_max=max_compact,
        )
        straight = _keep_polygons(straight)
        write_shp(straight, out_dir / "logs_merged_straightened.shp")

        # STEP-4 centerlines
        lines = polygons_to_centerlines(straight, id_field="log_id")
        lines = _keep_lines(lines)
        write_shp(lines, out_dir / "logs_centerlines.shp")
    else:
        lines = polygons_to_centerlines(merged, id_field="log_id")
        lines = _keep_lines(lines)
        write_shp(lines, out_dir / "logs_centerlines.shp")

    print("\n✅ DONE. Outputs in:", out_dir)
    print("  1) logs_only.shp")
    print("  2) logs_merged.shp")
    print("  3) logs_merged_straightened.shp (if --straighten)")
    print("  4) logs_centerlines.shp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input polygons (raw_metrics.* or .gpkg)")
    ap.add_argument("--out_dir", required=True, help="Output folder")
    ap.add_argument("--straighten", action="store_true")

    # Stage A: tile boxes
    ap.add_argument("--rect_fill_min", type=float, default=0.92)
    ap.add_argument("--box_max_elong", type=float, default=3.0)
    ap.add_argument("--box_min_area", type=float, default=10.0)

    # Stage B: huge blobs
    ap.add_argument("--max_area", type=float, default=250.0)
    ap.add_argument("--max_wid", type=float, default=6.0)
    ap.add_argument("--max_len", type=float, default=80.0)

    # Logs
    ap.add_argument("--min_area", type=float, default=0.5)
    ap.add_argument("--min_len", type=float, default=1.0)
    ap.add_argument("--log_max_wid", type=float, default=2.5)
    ap.add_argument("--min_lw", type=float, default=6.0)
    ap.add_argument("--min_elong", type=float, default=6.0)
    ap.add_argument("--max_compact", type=float, default=0.30)

    # Merge
    ap.add_argument("--overlap_ratio", type=float, default=0.70)

    args = ap.parse_args()

    run_pipeline(
        in_path=Path(args.inp),
        out_dir=Path(args.out_dir),
        rect_fill_min=args.rect_fill_min,
        box_max_elong=args.box_max_elong,
        box_min_area=args.box_min_area,
        max_area=args.max_area,
        max_wid=args.max_wid,
        max_len=args.max_len,
        min_area=args.min_area,
        min_len=args.min_len,
        log_max_wid=args.log_max_wid,
        min_lw=args.min_lw,
        min_elong=args.min_elong,
        max_compact=args.max_compact,
        overlap_ratio=args.overlap_ratio,
        do_straighten=args.straighten,
    )


if __name__ == "__main__":
    main()
