#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
DeadwoodAI - Postprocess pipeline (single entry point).

Produces:
  1) raw_metrics_cleaned.shp
  2) logs_only.shp
  3) logs_merged.shp
  4) logs_merged_straightened.shp   (if --straighten)
  5) logs_centerlines.shp

Usage:
  python -m deadwoodai.post.postprocess_pipeline --in raw_metrics.shp --out_dir post_out --straighten
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

from deadwoodai.utils.progress import ProgressManager

# ---------------------------------------------------------
# Import support:
#   - package mode: python -m deadwoodai.post.postprocess_pipeline
#   - imported mode: from deadwoodai.post.postprocess_pipeline import ...
#   - direct script fallback
# ---------------------------------------------------------
try:
    from .clean_select_logs import (
        read_vector,
        write_shp,
        ensure_projected_meters,
        add_shape_metrics,
        stage_a_remove_tile_boxes,
        stage_b_remove_huge_blobs,
        select_logs_only,
    )
    from .straighten_logs_centerline import (
        ensure_valid,
        straighten_logs,
        polygons_to_centerlines,
    )
except ImportError:  # pragma: no cover
    from clean_select_logs import (  # type: ignore
        read_vector,
        write_shp,
        ensure_projected_meters,
        add_shape_metrics,
        stage_a_remove_tile_boxes,
        stage_b_remove_huge_blobs,
        select_logs_only,
    )
    from straighten_logs_centerline import (  # type: ignore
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

    gt = getattr(geom, "geom_type", None)
    if gt in ("Polygon", "MultiPolygon"):
        return geom

    if gt == "GeometryCollection":
        polys = []
        for g in getattr(geom, "geoms", []):
            try:
                if (not g.is_empty) and g.geom_type in ("Polygon", "MultiPolygon"):
                    polys.append(g)
            except Exception:
                continue

        if not polys:
            return None

        try:
            u = unary_union(polys)
        except Exception:
            return None

        try:
            if u.is_empty:
                return None
        except Exception:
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
        geoms = list(geom.geoms)
        if not geoms:
            return None
        return max(geoms, key=lambda g: g.area)

    return None


def _make_valid_largest_poly(geom):
    if geom is None:
        return None
    g = ensure_valid(geom)
    return _largest_poly(g)


def _keep_polygons(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.empty:
        return gdf.copy()

    out = gdf.copy()
    out["geometry"] = out.geometry.map(_polygonal_only)
    out = out[out.geometry.notna()].copy()

    if out.empty:
        return out.reset_index(drop=True)

    out = out[~out.geometry.is_empty].copy()
    out = out[out.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    return out.reset_index(drop=True)


def _keep_lines(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.empty:
        return gdf.copy()

    out = gdf.copy()
    out = out[out.geometry.notna()].copy()

    if out.empty:
        return out.reset_index(drop=True)

    out = out[~out.geometry.is_empty].copy()
    out = out[out.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()
    return out.reset_index(drop=True)


# -----------------------------
# Shapely 1.x / 2.x STRtree compatibility
# -----------------------------
def _query_indices(tree: STRtree, geoms: List, geom) -> List[int]:
    hits = tree.query(geom)

    # Shapely 2.x can return integer indices
    if isinstance(hits, (list, tuple, np.ndarray)) and len(hits) > 0:
        first = hits[0]
        if isinstance(first, (int, np.integer)):
            return [int(i) for i in hits]

    # Shapely 1.x returns geometries
    id_to_idx: Dict[int, int] = {id(g): i for i, g in enumerate(geoms)}
    out: List[int] = []
    for h in hits:
        j = id_to_idx.get(id(h), None)
        if j is not None:
            out.append(int(j))
    return out


# -----------------------------
# Merge logic
# -----------------------------
def merge_overlaps_into_largest(
    gdf: gpd.GeoDataFrame,
    overlap_ratio: float = 0.70,
    show_progress: bool = True,
    preserve_split_siblings: bool = False,
) -> gpd.GeoDataFrame:
    """
    Merge polygons that overlap heavily by union-ing into the larger polygon.

    overlap_ratio = area(intersection) / area(smaller_polygon)

    If ratio >= overlap_ratio, the smaller polygon is merged into the larger one.
    """

    if gdf.empty:
        return gdf.copy()

    df = gdf.copy().reset_index(drop=True)
    df["geometry"] = [_make_valid_largest_poly(g) for g in df.geometry]
    df = _keep_polygons(df)

    if df.empty:
        return df

    # Ensure metrics/log_id presence stays stable after merge
    if "log_id" not in df.columns:
        df["log_id"] = np.arange(1, len(df) + 1, dtype=int)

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
            if gi is None:
                dropped.add(i)
                continue

            try:
                if gi.is_empty:
                    dropped.add(i)
                    continue
            except Exception:
                dropped.add(i)
                continue

            cand_idx = _query_indices(tree, geoms, gi)

            for j in cand_idx:
                if j == i or j in dropped:
                    continue
                if (preserve_split_siblings and "split_src" in df.columns and
                        df.at[i, "split_src"] == df.at[j, "split_src"]):
                    # A shared junction core must not undo an intentional split.
                    continue

                gj = new_geoms[j]
                if gj is None:
                    continue
                try:
                    if gj.is_empty:
                        continue
                except Exception:
                    continue

                try:
                    inter = gi.intersection(gj)
                except Exception:
                    continue

                try:
                    if inter.is_empty:
                        continue
                except Exception:
                    continue

                a_small = min(float(gi.area), float(gj.area))
                if a_small <= 0:
                    continue

                ratio = float(inter.area) / a_small
                if ratio < overlap_ratio:
                    continue

                try:
                    merged = _make_valid_largest_poly(gi.union(gj))
                except Exception:
                    continue

                if merged is None:
                    continue
                try:
                    if merged.is_empty:
                        continue
                except Exception:
                    continue

                # Keep the larger polygon's row; drop the smaller
                if float(gi.area) >= float(gj.area):
                    new_geoms[i] = merged
                    gi = merged
                    dropped.add(j)
                else:
                    new_geoms[j] = merged
                    dropped.add(i)
                    break

    keep = [k for k in range(len(df)) if k not in dropped]

    if not keep:
        out = df.iloc[0:0].copy()
        out["geometry"] = []
        return out

    out = df.iloc[keep].copy().reset_index(drop=True)
    out["geometry"] = [new_geoms[k] for k in keep]
    out = _keep_polygons(out)

    if out.empty:
        return out

    out = add_shape_metrics(out)
    out["log_id"] = np.arange(1, len(out) + 1, dtype=int)
    return out


# -----------------------------
# Main pipeline
# -----------------------------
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
    junction_split: dict | None = None,
) -> None:
    in_path = Path(in_path).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading input: {in_path}")
    gdf = read_vector(in_path)
    if gdf is None or gdf.empty:
        crs = gdf.crs if gdf is not None else None
        empty_polygons = gpd.GeoDataFrame(
            {"geometry": gpd.GeoSeries([], crs=crs)}, geometry="geometry", crs=crs
        )
        empty_lines = gpd.GeoDataFrame(
            {"geometry": gpd.GeoSeries([], crs=crs)}, geometry="geometry", crs=crs
        )
        write_shp(empty_polygons, out_dir / "raw_metrics_cleaned.shp")
        write_shp(empty_polygons, out_dir / "logs_only.shp")
        write_shp(empty_polygons, out_dir / "logs_merged.shp")
        write_shp(empty_polygons, out_dir / "logs_merged_straightened.shp")
        write_shp(empty_lines, out_dir / "logs_centerlines.shp")
        print("Input has no polygon candidates. Wrote empty GIS output layers.")
        return

    gdf = _keep_polygons(gdf)
    if gdf.empty:
        raise ValueError("Input contains no polygonal features after geometry filtering.")

    print("Ensuring projected meters CRS...")
    gdf = ensure_projected_meters(gdf)

    split_axes = None
    if junction_split:
        import pandas as pd
        from .junction_split import split_polygons, generalize_parts, chamber_interfaces

        options = dict(junction_split)
        raster = options.pop("raster")
        write_shp(gdf, out_dir / "cnn_original_candidates.shp")
        gdf, split_axes, split_audit = split_polygons(gdf, raster, **options)
        gdf.to_file(out_dir / "junction_parts.gpkg", layer="junction_parts", driver="GPKG")
        write_shp(gdf, out_dir / "junction_parts.shp")
        if len(split_axes):
            split_axes.to_file(out_dir / "junction_axes.gpkg", layer="junction_axes", driver="GPKG")
        cuts = chamber_interfaces(gdf)
        if len(cuts):
            cuts.to_file(out_dir / "junction_cuts.gpkg", layer="junction_cuts", driver="GPKG")
            write_shp(cuts, out_dir / "junction_cuts.shp")
        pd.DataFrame(split_audit).to_csv(out_dir / "junction_audit.csv", index=False)
        # Generalize axes while keeping the chamber partition exact: rebuilding
        # independent buffers here would open gaps along the shared necks.
        generalized_all, candidate_lines = generalize_parts(gdf, split_axes, rebuild=False)
        write_shp(generalized_all, out_dir / "generalized_candidates.shp")
        if len(candidate_lines):
            write_shp(candidate_lines, out_dir / "candidate_centerlines.shp")

    print("Computing shape metrics...")
    gdfm = add_shape_metrics(gdf)
    gdfm = _keep_polygons(gdfm)
    if gdfm.empty:
        raise ValueError("No valid polygon features remain after shape-metric preparation.")

    print("Stage A: remove tile boxes...")
    a = stage_a_remove_tile_boxes(
        gdfm,
        rect_fill_min=float(rect_fill_min),
        max_elong_for_box=float(box_max_elong),
        min_area_for_box=float(box_min_area),
    )
    a = _keep_polygons(a)

    print("Stage B: remove huge blobs...")
    b = stage_b_remove_huge_blobs(
        a,
        max_area_m2=float(max_area),
        max_mbg_wid_m=float(max_wid),
        max_mbg_len_m=float(max_len),
    )
    b = _keep_polygons(b)

    if not b.empty:
        b = add_shape_metrics(b)

    write_shp(b, out_dir / "raw_metrics_cleaned.shp")
    print(f"wrote raw_metrics_cleaned.shp (n={len(b)})")

    print("Step 1: select logs only...")
    logs_only = select_logs_only(
        b,
        min_area_m2=float(min_area),
        min_len_m=float(min_len),
        max_wid_m=float(log_max_wid),
        min_lw_ratio=float(min_lw),
        min_elong=float(min_elong),
        max_compact=float(max_compact),
    )
    logs_only = _keep_polygons(logs_only)

    if not logs_only.empty:
        logs_only = add_shape_metrics(logs_only)
        logs_only["log_id"] = np.arange(1, len(logs_only) + 1, dtype=int)

    write_shp(logs_only, out_dir / "logs_only.shp")
    print(f"wrote logs_only.shp (n={len(logs_only)})")
    if junction_split:
        import pandas as pd
        selected_ids = set(logs_only["part_id"])
        selection = gdfm.drop(columns="geometry").copy()
        selection["selected"] = selection["part_id"].isin(selected_ids)
        selection.to_csv(out_dir / "part_selection.csv", index=False)
        unselected = gdfm.loc[~gdfm["part_id"].isin(selected_ids)]
        if len(unselected):
            unselected.to_file(out_dir / "unselected_parts.gpkg", layer="unselected_parts", driver="GPKG")

    print("Step 2: merge overlaps...")
    merged = merge_overlaps_into_largest(
        logs_only,
        overlap_ratio=float(overlap_ratio),
        show_progress=show_progress,
        preserve_split_siblings=bool(junction_split),
    )
    merged = _keep_polygons(merged)

    if not merged.empty:
        merged = add_shape_metrics(merged)
        if "log_id" not in merged.columns:
            merged["log_id"] = np.arange(1, len(merged) + 1, dtype=int)

    write_shp(merged, out_dir / "logs_merged.shp")
    print(f"wrote logs_merged.shp (n={len(merged)})")

    # Straighten + centerlines
    if junction_split:
        from .junction_split import generalize_parts

        straight, lines = generalize_parts(merged, split_axes, rebuild=False)
        if len(straight):
            straight = add_shape_metrics(straight)
        if do_straighten:
            write_shp(straight, out_dir / "logs_merged_straightened.shp")
        write_shp(lines, out_dir / "logs_centerlines.shp")
        print(f"Junction-aware output: {len(straight)} selected polygons, {len(lines)} medial centerlines")
    elif do_straighten and len(merged) > 0:
        print("Step 3: straighten merged logs...")
        straight = straighten_logs(
            merged,
            min_area_m2=float(min_area),
            elong_min=max(float(min_elong), 8.0),
            compact_max=float(max_compact),
            show_progress=show_progress,
        )
        straight = _keep_polygons(straight)

        if not straight.empty:
            straight = add_shape_metrics(straight)
            if "log_id" not in straight.columns and "log_id" in merged.columns:
                straight["log_id"] = np.arange(1, len(straight) + 1, dtype=int)

        write_shp(straight, out_dir / "logs_merged_straightened.shp")
        print(f"wrote logs_merged_straightened.shp (n={len(straight)})")

        print("Step 4: build centerlines from straightened logs...")
        lines = polygons_to_centerlines(
            straight,
            id_field="log_id",
            show_progress=show_progress,
        )
        lines = _keep_lines(lines)
        write_shp(lines, out_dir / "logs_centerlines.shp")
        print(f"wrote logs_centerlines.shp (n={len(lines)})")

    else:
        print("Skipping straightening. Building centerlines from merged logs...")
        lines = polygons_to_centerlines(
            merged,
            id_field="log_id",
            show_progress=show_progress,
        )
        lines = _keep_lines(lines)
        write_shp(lines, out_dir / "logs_centerlines.shp")
        print(f"wrote logs_centerlines.shp (n={len(lines)})")

    print(f"\nDONE. Outputs written to: {out_dir}")


def main():
    ap = argparse.ArgumentParser(
        description="DeadwoodAI postprocess pipeline (clean + logs-only + merge + straighten + centerlines)."
    )
    ap.add_argument("--in", dest="inp", required=True, help="Input vector (.shp/.gpkg), e.g. raw SAM polygons")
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
    ap.add_argument("--straighten", action="store_true", help="Straighten merged logs before centerline extraction")
    ap.add_argument("--no_progress", action="store_true", help="Disable progress bars")

    args = ap.parse_args()

    run_pipeline(
        in_path=Path(args.inp),
        out_dir=Path(args.out_dir),
        rect_fill_min=float(args.rect_fill_min),
        box_max_elong=float(args.box_max_elong),
        box_min_area=float(args.box_min_area),
        max_area=float(args.max_area),
        max_wid=float(args.max_wid),
        max_len=float(args.max_len),
        min_area=float(args.min_area),
        min_len=float(args.min_len),
        log_max_wid=float(args.log_max_wid),
        min_lw=float(args.min_lw),
        min_elong=float(args.min_elong),
        max_compact=float(args.max_compact),
        overlap_ratio=float(args.overlap_ratio),
        do_straighten=bool(args.straighten),
        show_progress=(not args.no_progress),
    )


if __name__ == "__main__":
    main()
