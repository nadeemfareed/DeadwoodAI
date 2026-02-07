import argparse
import math
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union


def choose_metric_crs(gdf: gpd.GeoDataFrame) -> str:
    """
    Returns a metric CRS for accurate area/perimeter:
    - If CRS is projected (units meters/feet), keep it.
    - If CRS is geographic (lat/lon), auto-pick UTM zone from data centroid.
    """
    if gdf.crs is None:
        raise ValueError("Input shapefile has no CRS. Define CRS before computing metrics.")

    if gdf.crs.is_projected:
        return gdf.crs.to_string()

    # Geographic CRS -> pick UTM based on centroid
    # Use EPSG:326xx (north) or EPSG:327xx (south)
    centroid = gdf.to_crs("EPSG:4326").unary_union.centroid
    lon, lat = centroid.x, centroid.y
    zone = int((lon + 180) // 6) + 1
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return f"EPSG:{epsg}"


def add_shape_metrics(gdf_m: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Adds:
      - area_m2
      - perim_m
      - elong (P^2 / (4*pi*A))
      - compact (4*pi*A / P^2)
      - mbg_len_m, mbg_wid_m, lw_ratio  (from minimum rotated rectangle)
    Assumes gdf is in a metric CRS (meters recommended).
    """
    # Basic geometry
    gdf_m["area_m2"] = gdf_m.geometry.area
    gdf_m["perim_m"] = gdf_m.geometry.length

    # Avoid divide by zero
    eps = 1e-12
    A = gdf_m["area_m2"].clip(lower=eps)
    P = gdf_m["perim_m"].clip(lower=eps)

    # Elongation index (1 = perfect circle; higher = more elongated)
    gdf_m["elong"] = (P * P) / (4.0 * math.pi * A)

    # Compactness index (1 = perfect circle; lower = more elongated)
    gdf_m["compact"] = (4.0 * math.pi * A) / (P * P)

    # Minimum bounding rectangle length/width (good for logs)
    mbg_len = []
    mbg_wid = []
    lw = []

    for geom in gdf_m.geometry:
        if geom is None or geom.is_empty:
            mbg_len.append(float("nan"))
            mbg_wid.append(float("nan"))
            lw.append(float("nan"))
            continue

        rect = geom.minimum_rotated_rectangle
        coords = list(rect.exterior.coords)
        # rectangle has 5 points (closed), take 4 edges
        edges = []
        for i in range(4):
            x1, y1 = coords[i]
            x2, y2 = coords[i + 1]
            edges.append(math.hypot(x2 - x1, y2 - y1))

        # Two unique edge lengths (approx)
        edges_sorted = sorted(edges)
        w = edges_sorted[0]
        L = edges_sorted[-1]
        mbg_len.append(L)
        mbg_wid.append(w)
        lw.append(L / max(w, eps))

    gdf_m["mbg_len_m"] = mbg_len
    gdf_m["mbg_wid_m"] = mbg_wid
    gdf_m["lw_ratio"] = lw

    return gdf_m


def merge_overlapping_logs(
    gdf_m: gpd.GeoDataFrame,
    elong_thresh: float = 8.0,
    buffer_m: float = 0.5,
) -> gpd.GeoDataFrame:
    """
    Fix overlapping / duplicate polygons for elongated logs using:
      1) keep only elongated candidates (elong >= threshold)
      2) buffer by buffer_m (merges overlaps + tiny gaps)
      3) dissolve into one/many polygons (unary_union)
      4) negative buffer back (-buffer_m) to approximate original width

    Returns a NEW GeoDataFrame with merged geometries + recalculated metrics.
    """
    logs = gdf_m[gdf_m["elong"] >= elong_thresh].copy()
    if logs.empty:
        print("[INFO] No features met elong_thresh; nothing to merge.")
        return gdf_m

    # Buffer out -> union -> buffer in
    buffed = logs.geometry.buffer(buffer_m)
    merged = unary_union(buffed)

    # merged can be Polygon or MultiPolygon
    merged_in = merged.buffer(-buffer_m)

    # Explode into individual polygons
    if isinstance(merged_in, Polygon):
        geoms = [merged_in]
    elif isinstance(merged_in, MultiPolygon):
        geoms = list(merged_in.geoms)
    else:
        geoms = [g for g in getattr(merged_in, "geoms", []) if isinstance(g, (Polygon, MultiPolygon))]

    merged_gdf = gpd.GeoDataFrame({"geometry": geoms}, crs=gdf_m.crs)

    # Recompute metrics for merged output
    merged_gdf = add_shape_metrics(merged_gdf)

    # Add a simple id field
    merged_gdf["log_id"] = range(1, len(merged_gdf) + 1)

    return merged_gdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_shp", required=True, help="Input shapefile path (.shp)")
    ap.add_argument("--out_shp", default="", help="Output shapefile path (.shp). If blank, writes *_metrics.shp next to input.")
    ap.add_argument("--merge_overlaps", action="store_true", help="If set, outputs merged log polygons instead of original features.")
    ap.add_argument("--elong_thresh", type=float, default=8.0, help="Elongation threshold to treat as log candidates.")
    ap.add_argument("--buffer_m", type=float, default=0.5, help="Buffer distance in meters for merge-overlaps workflow.")
    args = ap.parse_args()

    in_path = Path(args.in_shp)
    if not in_path.exists():
        raise FileNotFoundError(f"Input not found: {in_path}")

    out_path = Path(args.out_shp) if args.out_shp else in_path.with_name(in_path.stem + "_metrics.shp")

    gdf = gpd.read_file(in_path)

    # Choose/convert to metric CRS for calculations
    metric_crs = choose_metric_crs(gdf)
    gdf_m = gdf.to_crs(metric_crs)

    # Add metrics
    gdf_m = add_shape_metrics(gdf_m)

    if args.merge_overlaps:
        # Create merged log polygons and save those (recommended for overlaps)
        merged_logs = merge_overlapping_logs(
            gdf_m,
            elong_thresh=args.elong_thresh,
            buffer_m=args.buffer_m,
        )
        # Save merged logs in same CRS as metric_crs (or reproject back if you want)
        merged_logs.to_file(out_path)
        print(f"[OK] Wrote merged log polygons to: {out_path}")
        print(f"[OK] Total merged logs: {len(merged_logs)}")
    else:
        # Save original features with new fields
        gdf_m.to_file(out_path)
        print(f"[OK] Wrote features with metrics to: {out_path}")
        print(f"[OK] Features: {len(gdf_m)}")
        print(f"[INFO] Metrics computed in CRS: {metric_crs}")


if __name__ == "__main__":
    main()
