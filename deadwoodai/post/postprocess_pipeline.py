#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
DeadwoodAI - Postprocess pipeline (single entry point).

Produces:
  1) logs_only.shp
  2) logs_merged.shp
  3) logs_merged_straightened.shp
  4) logs_centerlines.shp

Usage:
  python deadwoodai/post/postprocess_pipeline.py --in raw_metrics.shp --out_dir post_out --straighten
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import geopandas as gpd
from shapely.strtree import STRtree
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

from deadwoodai.utils.progress import ProgressManager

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
    if geom is None:
        return None
    try:
        if geom.is_empty:
            return None
    except Exception:
        return None

    gt = geom.geom_type
    if gt in ("Polygon", "MultiPolygon"):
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
    return out.reset_index(drop=True)


def _keep_lines(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.empty:
        return gdf
    out = gdf.copy()
    out = out[out.geometry.notna() & ~out.geometry.is_empty].copy()
    out = out[out.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()
    return out.reset_index(drop=True)


# -----------------------------
# Shapely 1.x / 2.x STRtree compatibility
# -----------------------------
def _query_indices(tree: STRtree, geoms: list, geom):
    hits = tree.query(geom)

    # Shapely 2: indices
    if isinstance(hits, (list, tuple, np.ndarray)) and len(hits) > 0:
        first = hits[0]
        if isinstance(first, (int, np.integer)):
            return [int(i) for i in hits]

    # Shapely 1.x: geometries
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
    show_progress: bool = True,
) -> gpd.GeoDataFrame:
    """
    Merge polygons that overlap heavily by union-ing into the larger.
    overlap_ratio = area(intersection) / area(smaller)
    """
    if gdf.empty:
        return gdf

    df = gdf.copy().reset_index(drop=True)

    geoms = [_make_valid_largest_poly(g) for g in df.geometry]
    df["geometry"] = geoms
    df = _keep_polygons(df)
    if df.empty:
        return df

    geoms = list(df.geometry)
    tree = STRtree(geoms)

    dropped = set()
    new_geoms = geoms[:]

    items = list(enumerate(geoms))
    with ProgressManager(enabled=show_progress) as pm:
        for i, gi0 in pm.track(items, total=len(items), description="Merging overlaps"):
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
                    merged = _make_valid_largest_poly(gi.union(gj))
                    if merged is None or merged.is_empty:
                        continue

                    if float(gi.area) >= float(gj.area):
                        new_geoms[i] = merged
                        gi = merged
                        dropped.add(j)
                    else:
                        new_geoms[j] = merged
                        dropped.add(i)
                        break

    keep = [k for k in range(len(df)) if k not in dropped]
    out = df.iloc[keep].copy().reset_index(drop=True)
    out["geometry"] = [new_geoms[k] for k in keep]
    out = _keep_polygons(out)

    out = add_shape_metrics(out)
    out["log_id"] = range(1, len(out) + 1)
    return out


def run_pipeline(
    in_path: Path,
    out_dir: Path,
    rect_fill_min: float,
    box_max_elong: float,
    box_min_area: float,
    max_area: float,
    max_wid: float,
    max_len: float,
    min_area: float,
    min_len: float,
    log_max_wid: float,
    min_lw: float,
    min_elong: float,
    max_compact: float,
    overlap_ratio: float,
    do_straighten: bool,
    show_progress: bool = True,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with ProgressManager(enabled=show_progress) as _pm:
        pass  # just to keep style consistent (bars are inside substeps)

    print("Reading input:", in_path)
    gdf = read_vector(in_path)
    if gdf.empty:
        raise ValueError("Input has 0 features.")

    print("Ensuring projected meters CRS...")
    gdf = ensure_projected_meters(gdf)

    print("Computing shape metrics...")
    gdfm = add_shape_metrics(gdf)

    print("Stage A: remove tile boxes...")
    a = stage_a_remove_tile_boxes(
        gdfm,
        rect_fill_min=rect_fill_min,
        max_elong_for_box=box_max_elong,
        min_area_for_box=box_min_area,
    )

    print("Stage B: remove huge blobs...")
    b = stage_b_remove_huge_blobs(
        a,
        max_area_m2=max_area,
        max_mbg_wid_m=max_wid,
        max_mbg_len_m=max_len,
    )

    b = _keep_polygons(b)
    write_shp(b, out_dir / "raw_metrics_cleaned.shp")
    print(f"✅ wrote raw_metrics_cleaned.shp (n={len(b)})")

    print("Step 1: select logs only...")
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
    print(f"✅ wrote logs_only.shp (n={len(logs_only)})")

    print("Step 2: merge overlaps...")
    merged = merge_overlaps_into_largest(logs_only, overlap_ratio=overlap_ratio, show_progress=show_progress)
    merged = _keep_polygons(merged)
    write_shp(merged, out_dir / "logs_merged.shp")
    print(f"✅ wrote logs_merged.shp (n={len(merged)})")

    print("Step 3: straighten merged (optional)...")
    if do_straighten and len(merged) > 0:
        straight = straighten_logs(
            merged,
            min_area_m2=min_area,
            elong_min=max(min_elong, 8.0),
            compact_max=max_compact,
            show_progress=show_progress,
        )
        straight = _keep_polygons(straight)
        write_shp(straight, out_dir / "logs_merged_straightened.shp")
        print(f"✅ wrote logs_merged_straightened.shp (n={len(straight)})")

        print("Step 4: centerlines...")
        lines = polygons_to_centerlines(straight, id_field="log_id", show_progress=show_progress)
        lines = _keep_lines(lines)
        write_shp(lines, out_dir / "logs_centerlines.shp")
    else:
        print("Skipping straightening. Building centerlines from merged...")
        lines = polygons_to_centerlines(merged, id_field="log_id", show_progress=show_progress)
        lines = _keep_lines(lines)
        write_shp(lines, out_dir / "logs_centerlines.shp")

    print("\n✅ DONE. Outputs written to:", out_dir)


def main():
    ap = argparse.ArgumentParser(description="DeadwoodAI postprocess pipeline (logs-only + merge + straighten + centerlines).")
    ap.add_argument("--in", dest="inp", required=True, help="Input vector (raw SAM polygons), e.g. raw_metrics.shp")
    ap.add_argument("--out_dir", required=True, help="Output directory")

    # Cleaning stage
    ap.add_argument("--rect_fill_min", type=float, default=0.92)
    ap.add_argument("--box_max_elong", type=float, default=1.6)
    ap.add_argument("--box_min_area", type=float, default=10.0)
    ap.add_argument("--max_area", type=float, default=500.0)
    ap.add_argument("--max_wid", type=float, default=8.0)
    ap.add_argument("--max_len", type=float, default=50.0)

    # Logs selection
    ap.add_argument("--min_area", type=float, default=0.5)
    ap.add_argument("--min_len", type=float, default=1.0)
    ap.add_argument("--log_max_wid", type=float, default=2.5)
    ap.add_argument("--min_lw", type=float, default=6.0)
    ap.add_argument("--min_elong", type=float, default=6.0)
    ap.add_argument("--max_compact", type=float, default=0.30)

    # Merge + straighten
    ap.add_argument("--overlap_ratio", type=float, default=0.70)
    ap.add_argument("--straighten", action="store_true", help="Straighten merged logs")
    ap.add_argument("--no_progress", action="store_true", help="Disable progress bars")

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
        show_progress=(not args.no_progress),
    )


if __name__ == "__main__":
    main()