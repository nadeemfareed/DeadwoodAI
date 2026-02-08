# deadwoodai/post/postprocess_pipeline.py
# ------------------------------------------------------------
# DeadwoodAI: Unified post-processing pipeline for SAM gpkg output
#
# Pipeline:
#  1) GPKG -> SHP (choose layer if needed)
#  2) Compute shape metrics (area/perim/elong/compact + min-rot-rect L/W)
#  3) Plot distributions to help pick thresholds
#  4) Filter log candidates
#  5) Merge duplicate/overlapping polygons into single logs (DSU overlap graph)
#  6) Optional: straighten/smooth logs using centerline + RDP + tapered rebuild
#
# Requirements:
#   geopandas shapely numpy matplotlib pyproj rtree pyyaml
# ------------------------------------------------------------

from __future__ import annotations

import argparse
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt

from shapely.ops import unary_union
from shapely.geometry import Polygon, MultiPolygon
from shapely.validation import make_valid

PI = math.pi


# ----------------------------
# IO + CRS helpers (from your interactive metrics script)
# ----------------------------
def guess_utm_epsg(gdf_wgs84: gpd.GeoDataFrame) -> int:
    c = gdf_wgs84.geometry.unary_union.centroid
    lon, lat = float(c.x), float(c.y)
    zone = int((lon + 180) / 6) + 1
    return 32600 + zone if lat >= 0 else 32700 + zone


def ensure_projected_meters(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.crs is None:
        raise ValueError("❌ Input layer has no CRS. Define CRS before running.")
    if getattr(gdf.crs, "is_geographic", False):
        epsg = guess_utm_epsg(gdf.to_crs(4326))
        print(f"🔄 Reprojecting to UTM (EPSG:{epsg}) for meter-based geometry...")
        return gdf.to_crs(epsg)
    return gdf


def read_input_vector(path: Path) -> Tuple[gpd.GeoDataFrame, Optional[str]]:
    ext = path.suffix.lower()

    if ext == ".shp":
        return gpd.read_file(path), None

    if ext == ".gpkg":
        layers = gpd.list_layers(path)
        layer_names = list(layers["name"])
        if len(layer_names) == 0:
            raise ValueError("❌ No layers found in GeoPackage.")

        if len(layer_names) == 1:
            layer = layer_names[0]
            print(f"📦 GeoPackage has one layer: {layer}")
            return gpd.read_file(path, layer=layer), layer

        print("\n📦 GeoPackage layers found:")
        for i, name in enumerate(layer_names, start=1):
            print(f"  {i}. {name}")

        while True:
            choice = input("\nChoose a layer number:\n> ").strip()
            if choice.isdigit():
                idx = int(choice)
                if 1 <= idx <= len(layer_names):
                    layer = layer_names[idx - 1]
                    return gpd.read_file(path, layer=layer), layer
            print("⚠️ Invalid choice. Enter a valid layer number.")

    raise ValueError("❌ Unsupported input type. Provide a .gpkg or .shp file.")


def safe_to_shapefile(gdf: gpd.GeoDataFrame, out_shp: Path) -> None:
    out_shp.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gdf.to_file(out_shp, driver="ESRI Shapefile")


# ----------------------------
# Geometry validity + metrics (combines your scripts)
# ----------------------------
def ensure_valid_geom(geom):
    if geom is None:
        return geom
    try:
        if geom.is_empty:
            return geom
    except Exception:
        return geom

    try:
        if geom.is_valid:
            return geom
        return make_valid(geom)
    except Exception:
        try:
            return geom.buffer(0)
        except Exception:
            return geom


def add_shape_metrics(gdf_m: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Adds:
      area_m2, perim_m, elong, compact,
      mbg_len_m, mbg_wid_m, lw_ratio (minimum rotated rectangle)
    Assumes gdf is projected in meters.
    """
    gdf_m = gdf_m.copy()
    gdf_m["geometry"] = gdf_m["geometry"].apply(ensure_valid_geom)
    gdf_m = gdf_m[gdf_m.geometry.notna() & ~gdf_m.geometry.is_empty].copy()

    gdf_m["area_m2"] = gdf_m.geometry.area.astype(float)
    gdf_m["perim_m"] = gdf_m.geometry.length.astype(float)

    eps = 1e-12
    A = gdf_m["area_m2"].clip(lower=eps).astype(float)
    P = gdf_m["perim_m"].clip(lower=eps).astype(float)

    gdf_m["elong"] = (P * P) / (4.0 * PI * A)
    gdf_m["compact"] = (4.0 * PI * A) / (P * P)

    # Min bounding rectangle length/width
    mbg_len = []
    mbg_wid = []
    lw = []

    for geom in gdf_m.geometry:
        if geom is None or geom.is_empty:
            mbg_len.append(np.nan)
            mbg_wid.append(np.nan)
            lw.append(np.nan)
            continue

        rect = geom.minimum_rotated_rectangle
        coords = list(rect.exterior.coords)
        edges = []
        for i in range(4):
            x1, y1 = coords[i]
            x2, y2 = coords[i + 1]
            edges.append(math.hypot(x2 - x1, y2 - y1))
        edges_sorted = sorted(edges)
        w = float(edges_sorted[0])
        L = float(edges_sorted[-1])
        mbg_len.append(L)
        mbg_wid.append(w)
        lw.append(L / max(w, eps))

    gdf_m["mbg_len_m"] = mbg_len
    gdf_m["mbg_wid_m"] = mbg_wid
    gdf_m["lw_ratio"] = lw

    return gdf_m.reset_index(drop=True)


# ----------------------------
# Distribution plots to guide thresholds
# ----------------------------
def plot_distributions(
    gdf: gpd.GeoDataFrame,
    out_dir: Path,
    fields: List[str],
    bins: int = 80,
    clip_q: float = 0.995,
    show: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    for f in fields:
        if f not in gdf.columns:
            continue

        x = gdf[f].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            continue

        # clip extreme tails so plots are readable
        hi = np.quantile(x, clip_q)
        x2 = x[x <= hi] if np.isfinite(hi) else x

        plt.figure()
        plt.hist(x2, bins=bins)
        plt.title(f"{f} distribution (clipped at q={clip_q})")
        plt.xlabel(f)
        plt.ylabel("count")

        p = out_dir / f"dist_{f}.png"
        plt.savefig(p, dpi=200, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close()

    # also dump basic quantiles for quick threshold selection
    qfile = out_dir / "metric_quantiles.txt"
    with qfile.open("w", encoding="utf-8") as w:
        for f in fields:
            if f not in gdf.columns:
                continue
            x = gdf[f].to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            if x.size == 0:
                continue
            qs = np.quantile(x, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
            w.write(f"{f}:\n")
            w.write("  q0,q10,q25,q50,q75,q90,q95,q99 = " + ", ".join(f"{v:.6g}" for v in qs) + "\n\n")


# ----------------------------
# Candidate filtering
# ----------------------------
@dataclass
class Thresholds:
    min_area_m2: float = 0.5
    min_elong: float = 8.0
    max_compact: Optional[float] = None   # e.g. 0.25
    min_lw_ratio: Optional[float] = None  # e.g. 6.0


def filter_candidates(gdf: gpd.GeoDataFrame, th: Thresholds) -> gpd.GeoDataFrame:
    m = np.ones(len(gdf), dtype=bool)

    if "area_m2" in gdf.columns:
        m &= (gdf["area_m2"].astype(float) >= float(th.min_area_m2))

    if "elong" in gdf.columns:
        m &= (gdf["elong"].astype(float) >= float(th.min_elong))

    if th.max_compact is not None and "compact" in gdf.columns:
        m &= (gdf["compact"].astype(float) <= float(th.max_compact))

    if th.min_lw_ratio is not None and "lw_ratio" in gdf.columns:
        m &= (gdf["lw_ratio"].astype(float) >= float(th.min_lw_ratio))

    return gdf[m].copy().reset_index(drop=True)


# ----------------------------
# Overlap merge (DSU) inspired by your merge_logs_and_add_metrics rules
# ----------------------------
class DSU:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def merge_overlaps_into_largest(
    gdf_m: gpd.GeoDataFrame,
    primary_dup_ratio: float = 0.90,   # intersection / min(area)
    secondary_dup_ratio: float = 0.70,
    use_secondary: bool = True,
    secondary_dn_max: float = 1.5,
) -> gpd.GeoDataFrame:
    """
    Groups overlapping candidates and merges each connected component into 1 polygon:
      - Keep attributes of the largest member
      - Replace its geometry with unary_union of the component
      - Drop others
    """
    gdf = gdf_m.copy().reset_index(drop=True)
    n = len(gdf)
    if n == 0:
        return gdf

    # spatial index required
    try:
        sidx = gdf.sindex
    except Exception as e:
        raise RuntimeError("Spatial index not available. Install rtree: pip install rtree") from e

    def dn(ga, gb, area_min: float) -> float:
        if area_min <= 0:
            return float("inf")
        d = ga.centroid.distance(gb.centroid)
        return float(d / math.sqrt(area_min))

    dsu = DSU(n)

    for i in range(n):
        gi = gdf.at[i, "geometry"]
        if gi is None or gi.is_empty:
            continue
        for j in list(sidx.intersection(gi.bounds)):
            if j <= i:
                continue
            gj = gdf.at[j, "geometry"]
            if gj is None or gj.is_empty:
                continue
            if not gi.intersects(gj):
                continue

            inter = gi.intersection(gj)
            if inter.is_empty:
                continue
            inter_area = float(inter.area)
            if inter_area <= 0:
                continue

            ai = float(gdf.at[i, "area_m2"])
            aj = float(gdf.at[j, "area_m2"])
            area_min = min(ai, aj)
            if area_min <= 0:
                continue

            ratio = inter_area / area_min

            # primary: very strong overlap
            if ratio >= primary_dup_ratio:
                dsu.union(i, j)
                continue

            # secondary: weaker overlap + centroid closeness
            if use_secondary and ratio >= secondary_dup_ratio:
                if dn(gi, gj, area_min) <= secondary_dn_max:
                    dsu.union(i, j)

    # group indices
    groups: Dict[int, List[int]] = {}
    for i in range(n):
        r = dsu.find(i)
        groups.setdefault(r, []).append(i)

    if all(len(v) == 1 for v in groups.values()):
        return gdf

    drop = set()
    for _, idxs in groups.items():
        if len(idxs) == 1:
            continue

        idxs_sorted = sorted(idxs, key=lambda k: float(gdf.at[k, "area_m2"]), reverse=True)
        keep = idxs_sorted[0]
        geoms = [gdf.at[k, "geometry"] for k in idxs_sorted]
        merged = ensure_valid_geom(unary_union(geoms))

        gdf.at[keep, "geometry"] = merged
        for k in idxs_sorted[1:]:
            drop.add(k)

    out = gdf.drop(index=list(drop)).reset_index(drop=True)
    out = add_shape_metrics(out)
    out["log_id"] = range(1, len(out) + 1)
    return out


# ----------------------------
# Optional straightening (calls your centerline/taper method)
# ----------------------------
def straighten_logs(
    gdf_m: gpd.GeoDataFrame,
    elong_min: float = 8.0,
    compact_max: float = 0.25,
    min_area_m2: float = 0.2,
) -> gpd.GeoDataFrame:
    """
    Uses the same 'smooth_log_polygon' logic you already wrote
    (centerline from x-sections + RDP + Chaikin + tapered rebuild).
    """
    # Import from your existing module in-repo
    from deadwoodai.post.straighten_logs_centerline import smooth_log_polygon

    out = gdf_m.copy()
    new_geoms = []

    for _, row in out.iterrows():
        geom = ensure_valid_geom(row.geometry)
        if geom is None or geom.is_empty:
            new_geoms.append(None)
            continue

        if isinstance(geom, MultiPolygon):
            poly = max(list(geom.geoms), key=lambda g: g.area)
        elif isinstance(geom, Polygon):
            poly = geom
        else:
            new_geoms.append(geom)
            continue

        area = float(row.get("area_m2", poly.area))
        elong = float(row.get("elong", 0.0))
        compact = float(row.get("compact", 1.0))

        is_log = (area >= min_area_m2) and (elong >= elong_min) and (compact <= compact_max)
        if not is_log:
            new_geoms.append(poly)
            continue

        sm = smooth_log_polygon(poly)
        new_geoms.append(sm if sm is not None else poly)

    out["geometry"] = new_geoms
    out = out[out.geometry.notna() & ~out.geometry.is_empty].copy()
    out = add_shape_metrics(out)
    return out


# ----------------------------
# Main pipeline
# ----------------------------
def run_pipeline(
    in_path: Path,
    out_dir: Path,
    th: Thresholds,
    primary_dup_ratio: float = 0.90,
    secondary_dup_ratio: float = 0.70,
    secondary_dn_max: float = 1.5,
    do_straighten: bool = False,
    show_plots: bool = False,
) -> None:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    gdf, layer = read_input_vector(in_path)

    if gdf.empty:
        raise ValueError("❌ Input contains 0 features.")

    # Ensure meter CRS
    gdf_m = ensure_projected_meters(gdf)

    # If gpkg -> save a converted shp (for ArcGIS/QGIS convenience)
    converted_shp = None
    if in_path.suffix.lower() == ".gpkg":
        layer_suffix = f"_{layer}" if layer else ""
        converted_shp = out_dir / f"{in_path.stem}{layer_suffix}_converted.shp"
        safe_to_shapefile(gdf_m, converted_shp)
        print(f"✅ Converted SHP: {converted_shp}")

    # Metrics
    gdf_m = add_shape_metrics(gdf_m)
    metrics_shp = out_dir / "raw_metrics.shp"
    safe_to_shapefile(gdf_m, metrics_shp)
    print(f"✅ Raw metrics SHP: {metrics_shp}")

    # Plots to guide thresholds
    plots_dir = out_dir / "plots"
    plot_distributions(
        gdf_m,
        out_dir=plots_dir,
        fields=["area_m2", "perim_m", "elong", "compact", "mbg_len_m", "mbg_wid_m", "lw_ratio"],
        show=show_plots,
    )
    print(f"✅ Distribution plots + quantiles: {plots_dir}")

    # Candidates
    cand = filter_candidates(gdf_m, th)
    cand_shp = out_dir / "log_candidates.shp"
    safe_to_shapefile(cand, cand_shp)
    print(f"✅ Candidates SHP: {cand_shp}  (n={len(cand)})")

    # Merge overlaps
    merged = merge_overlaps_into_largest(
        cand,
        primary_dup_ratio=primary_dup_ratio,
        secondary_dup_ratio=secondary_dup_ratio,
        use_secondary=True,
        secondary_dn_max=secondary_dn_max,
    )
    merged_shp = out_dir / "logs_merged.shp"
    safe_to_shapefile(merged, merged_shp)
    print(f"✅ Merged logs SHP: {merged_shp}  (n={len(merged)})")

    # Optional straightening
    if do_straighten and len(merged) > 0:
        straight = straighten_logs(
            merged,
            elong_min=max(th.min_elong, 8.0),
            compact_max=float(th.max_compact) if th.max_compact is not None else 0.25,
            min_area_m2=float(th.min_area_m2),
        )
        straight_shp = out_dir / "logs_merged_straightened.shp"
        safe_to_shapefile(straight, straight_shp)
        print(f"✅ Straightened logs SHP: {straight_shp}  (n={len(straight)})")

    print("\n✅ Pipeline done.")
    print("Next step: open 'plots/metric_quantiles.txt' + PNGs, adjust thresholds, rerun if needed.")


def main():
    ap = argparse.ArgumentParser(description="DeadwoodAI: post-processing pipeline for SAM polygons")
    ap.add_argument("--in", dest="inp", required=True, help="Input .gpkg or .shp")
    ap.add_argument("--out_dir", required=True, help="Output directory")
    ap.add_argument("--min_area", type=float, default=0.5, help="Min area (m^2)")
    ap.add_argument("--min_elong", type=float, default=8.0, help="Min elongation")
    ap.add_argument("--max_compact", type=float, default=-1.0, help="Max compactness (set -1 to disable)")
    ap.add_argument("--min_lw", type=float, default=-1.0, help="Min length/width ratio (set -1 to disable)")
    ap.add_argument("--primary_dup", type=float, default=0.90, help="Primary overlap ratio to merge")
    ap.add_argument("--secondary_dup", type=float, default=0.70, help="Secondary overlap ratio to merge")
    ap.add_argument("--secondary_dn", type=float, default=1.5, help="Secondary centroid distance norm threshold")
    ap.add_argument("--straighten", action="store_true", help="Apply centerline straightening to merged logs")
    ap.add_argument("--show_plots", action="store_true", help="Show plots interactively (also saves PNGs)")
    args = ap.parse_args()

    th = Thresholds(
        min_area_m2=float(args.min_area),
        min_elong=float(args.min_elong),
        max_compact=None if args.max_compact < 0 else float(args.max_compact),
        min_lw_ratio=None if args.min_lw < 0 else float(args.min_lw),
    )

    run_pipeline(
        in_path=Path(args.inp),
        out_dir=Path(args.out_dir),
        th=th,
        primary_dup_ratio=float(args.primary_dup),
        secondary_dup_ratio=float(args.secondary_dup),
        secondary_dn_max=float(args.secondary_dn),
        do_straighten=bool(args.straighten),
        show_plots=bool(args.show_plots),
    )


if __name__ == "__main__":
    main()
