# deadwoodai/post/eco_metrics.py
# ------------------------------------------------------------
# Ecological deadwood metrics from already-processed outputs:
# - log density per hectare
# - length per hectare
# - length distribution
# - orientation distribution (rose diagram)
# - spatial clustering (Nearest Neighbor Index, NNI)
# - grid-based density maps (counts + length per cell)
#
# Inputs: existing line/polygon shapefiles in --out_dir
# Outputs: PNGs + CSVs written to <out_dir>/eco_metrics/
# ------------------------------------------------------------

from __future__ import annotations

import os
import sys
import math
import glob
import argparse
from dataclasses import dataclass
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd

import geopandas as gpd
from shapely.geometry import box, Polygon
from shapely.ops import unary_union

import matplotlib.pyplot as plt


# -----------------------------
# Utilities
# -----------------------------

def _is_geographic_crs(gdf: gpd.GeoDataFrame) -> bool:
    try:
        return bool(gdf.crs and gdf.crs.is_geographic)
    except Exception:
        return False

def _ensure_projected_meters(gdf: gpd.GeoDataFrame, fallback_epsg: int = 3857) -> Tuple[gpd.GeoDataFrame, str]:
    """
    Ensure a projected CRS in meters for correct length/area.
    If input CRS is geographic (degrees) or missing, reproject to EPSG:3857.
    Returns (gdf_projected, note_string).
    """
    note = ""
    if gdf.crs is None:
        note = f"[WARN] Input CRS missing. Reprojecting to EPSG:{fallback_epsg} for metric computations."
        gdf = gdf.set_crs(epsg=4326, allow_override=True).to_crs(epsg=fallback_epsg)
        return gdf, note

    if _is_geographic_crs(gdf):
        note = f"[WARN] Input CRS is geographic (degrees). Reprojecting to EPSG:{fallback_epsg} for metric computations."
        gdf = gdf.to_crs(epsg=fallback_epsg)
        return gdf, note

    # assume projected
    return gdf, note

def _mkdir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p

def _find_first_match(out_dir: str, patterns: List[str]) -> Optional[str]:
    hits = []
    for pat in patterns:
        hits.extend(glob.glob(os.path.join(out_dir, "**", pat), recursive=True))
    hits = [h for h in hits if h.lower().endswith(".shp")]
    if not hits:
        return None
    # prefer shorter (closer to out_dir), then alphabetical
    hits.sort(key=lambda x: (len(os.path.relpath(x, out_dir)), x.lower()))
    return hits[0]

def _read_layer(path: str) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    # drop empties
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()
    return gdf

def _line_lengths(gdf_lines: gpd.GeoDataFrame) -> np.ndarray:
    return gdf_lines.geometry.length.to_numpy(dtype=float)

def _poly_areas(gdf_poly: gpd.GeoDataFrame) -> np.ndarray:
    return gdf_poly.geometry.area.to_numpy(dtype=float)

def _aoi_from_polygons(gdf_poly: gpd.GeoDataFrame) -> Polygon:
    geom = unary_union(gdf_poly.geometry.values)
    # buffer(0) to fix minor topology
    try:
        geom = geom.buffer(0)
    except Exception:
        pass
    if geom.geom_type == "Polygon":
        return geom
    # MultiPolygon -> dissolve to single polygon-ish by union
    return unary_union([g for g in geom.geoms])

def _aoi_from_lines_bbox(gdf_lines: gpd.GeoDataFrame, pad: float = 0.0) -> Polygon:
    minx, miny, maxx, maxy = gdf_lines.total_bounds
    if pad > 0:
        minx -= pad; miny -= pad; maxx += pad; maxy += pad
    return box(minx, miny, maxx, maxy)

def _compute_bearing_deg_from_line(geom) -> float:
    """
    Returns orientation in degrees in [0, 180) (directionless axis).
    Uses endpoints of the line's longest segment if multipart.
    """
    if geom is None or geom.is_empty:
        return np.nan

    # Handle MultiLineString by taking the longest component
    if geom.geom_type == "MultiLineString":
        parts = list(geom.geoms)
        if not parts:
            return np.nan
        geom = max(parts, key=lambda g: g.length)

    if geom.geom_type != "LineString":
        return np.nan

    coords = list(geom.coords)
    if len(coords) < 2:
        return np.nan

    x1, y1 = coords[0]
    x2, y2 = coords[-1]

    dx = x2 - x1
    dy = y2 - y1
    if dx == 0 and dy == 0:
        return np.nan

    # angle from x-axis
    ang = math.degrees(math.atan2(dy, dx))  # [-180, 180]
    # make directionless: fold into [0, 180)
    ang = ang % 180.0
    return ang

def _nearest_neighbor_index(points_xy: np.ndarray, area_m2: float) -> Tuple[float, float, float]:
    """
    NNI = (observed mean nearest neighbor distance) / (expected under CSR)
    expected = 0.5 / sqrt(lambda), lambda = n / area
    Returns (NNI, observed_mean, expected_mean)
    """
    n = points_xy.shape[0]
    if n < 2 or area_m2 <= 0:
        return np.nan, np.nan, np.nan

    # KDTree (pure numpy approach if scipy not installed)
    # We will do a simple O(n^2) fallback if needed for small n.
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(points_xy)
        dists, _ = tree.query(points_xy, k=2)  # self + nearest
        nn = dists[:, 1]
        obs = float(np.nanmean(nn))
    except Exception:
        # fallback
        obs_list = []
        for i in range(n):
            dx = points_xy[:, 0] - points_xy[i, 0]
            dy = points_xy[:, 1] - points_xy[i, 1]
            d = np.sqrt(dx*dx + dy*dy)
            d[i] = np.inf
            obs_list.append(np.min(d))
        obs = float(np.mean(obs_list))

    lam = n / area_m2
    exp = 0.5 / math.sqrt(lam) if lam > 0 else np.nan
    nni = obs / exp if exp and exp > 0 else np.nan
    return float(nni), float(obs), float(exp)

def _ripley_k(points_xy: np.ndarray, area_m2: float, radii: np.ndarray) -> pd.DataFrame:
    """
    Simple Ripley's K estimator (no edge correction).
    Returns dataframe with r, K(r), L(r) = sqrt(K/pi) - r
    """
    n = points_xy.shape[0]
    if n < 2 or area_m2 <= 0:
        return pd.DataFrame({"r": radii, "K": np.nan, "L": np.nan})

    try:
        from scipy.spatial.distance import cdist
        D = cdist(points_xy, points_xy)
    except Exception:
        # simple compute
        D = np.sqrt(((points_xy[:, None, :] - points_xy[None, :, :]) ** 2).sum(axis=2))

    np.fill_diagonal(D, np.inf)
    lam = n / area_m2
    out = []
    for r in radii:
        count = np.sum(D <= r)
        # K(r) = (1/(lambda*n)) * sum_i sum_{j!=i} I(d_ij <= r)
        K = (count / (lam * n)) if lam > 0 else np.nan
        L = math.sqrt(K / math.pi) - r if np.isfinite(K) else np.nan
        out.append((r, K, L))
    return pd.DataFrame(out, columns=["r", "K", "L"])


# -----------------------------
# Grid
# -----------------------------

def _make_grid(aoi: Polygon, cell: float) -> gpd.GeoDataFrame:
    minx, miny, maxx, maxy = aoi.bounds
    xs = np.arange(minx, maxx + cell, cell)
    ys = np.arange(miny, maxy + cell, cell)

    cells = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            c = box(xs[i], ys[j], xs[i+1], ys[j+1])
            if c.intersects(aoi):
                cells.append(c.intersection(aoi))
    grid = gpd.GeoDataFrame({"cell_id": np.arange(len(cells), dtype=int)}, geometry=cells, crs=None)
    return grid

def _grid_metrics(grid: gpd.GeoDataFrame,
                  lines: gpd.GeoDataFrame,
                  polys: Optional[gpd.GeoDataFrame] = None) -> gpd.GeoDataFrame:
    """
    Per-cell:
      - log_count (using line features)
      - length_m
      - length_m_per_ha
      - (optional) poly_area_m2
    """
    # centroids for counting
    line_cent = lines.copy()
    line_cent["geometry"] = line_cent.geometry.centroid

    join = gpd.sjoin(line_cent[["geometry"]], grid[["cell_id", "geometry"]], how="left", predicate="within")
    counts = join.groupby("cell_id").size().rename("log_count")

    # length per cell: intersect line geometry with grid cell
    # Use overlay approach (works but can be slower; still OK for typical outputs)
    inter = gpd.overlay(lines[["geometry"]].copy(), grid[["cell_id", "geometry"]].copy(), how="intersection")
    inter["seg_len_m"] = inter.geometry.length
    lens = inter.groupby("cell_id")["seg_len_m"].sum().rename("length_m")

    out = grid.copy()
    out = out.merge(counts, on="cell_id", how="left")
    out = out.merge(lens, on="cell_id", how="left")
    out["log_count"] = out["log_count"].fillna(0).astype(int)
    out["length_m"] = out["length_m"].fillna(0.0)

    out["cell_area_m2"] = out.geometry.area
    out["cell_area_ha"] = out["cell_area_m2"] / 10000.0
    out["length_m_per_ha"] = np.where(out["cell_area_ha"] > 0, out["length_m"] / out["cell_area_ha"], np.nan)
    out["count_per_ha"] = np.where(out["cell_area_ha"] > 0, out["log_count"] / out["cell_area_ha"], np.nan)

    if polys is not None and len(polys) > 0:
        p = polys.copy()
        p["poly_area_m2"] = p.geometry.area
        inter_p = gpd.overlay(p[["poly_area_m2", "geometry"]], grid[["cell_id", "geometry"]], how="intersection")
        inter_p["poly_area_m2_clip"] = inter_p.geometry.area
        a = inter_p.groupby("cell_id")["poly_area_m2_clip"].sum().rename("poly_area_m2")
        out = out.merge(a, on="cell_id", how="left")
        out["poly_area_m2"] = out["poly_area_m2"].fillna(0.0)

    return out


# -----------------------------
# Plotting helpers
# -----------------------------

def _save_hist(data: np.ndarray, bins: int, title: str, xlabel: str, out_png: str):
    data = data[np.isfinite(data)]
    plt.figure()
    plt.hist(data, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def _save_rose(angles_deg: np.ndarray, bins: int, title: str, out_png: str):
    ang = angles_deg[np.isfinite(angles_deg)]
    if len(ang) == 0:
        return
    # 0..180 folded; convert to radians for polar plot
    ang_rad = np.deg2rad(ang)
    bin_edges = np.linspace(0, np.pi, bins + 1)
    counts, _ = np.histogram(ang_rad, bins=bin_edges)

    # polar bar plot
    plt.figure()
    ax = plt.subplot(111, polar=True)
    widths = np.diff(bin_edges)
    centers = bin_edges[:-1] + widths / 2
    ax.bar(centers, counts, width=widths, bottom=0.0, align="center")
    ax.set_theta_zero_location("E")   # 0° at east
    ax.set_theta_direction(1)         # CCW
    ax.set_thetalim(0, np.pi)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def _save_grid_map(grid: gpd.GeoDataFrame, col: str, title: str, out_png: str):
    plt.figure()
    ax = plt.gca()
    grid.plot(column=col, ax=ax, legend=True)
    ax.set_title(title)
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def _save_ripley_plot(df_k: pd.DataFrame, title: str, out_png: str):
    plt.figure()
    plt.plot(df_k["r"], df_k["L"])
    plt.axhline(0, linewidth=1)
    plt.title(title)
    plt.xlabel("r (m)")
    plt.ylabel("L(r) = sqrt(K/pi) - r")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


# -----------------------------
# Main analysis
# -----------------------------

@dataclass
class Inputs:
    lines_shp: str
    polys_shp: Optional[str]
    aoi_shp: Optional[str]

def discover_inputs(out_dir: str,
                    lines_shp: Optional[str] = None,
                    polys_shp: Optional[str] = None,
                    aoi_shp: Optional[str] = None) -> Inputs:
    if lines_shp is None:
        lines_shp = _find_first_match(out_dir, patterns=[
            "*centerline*.shp",
            "*center_line*.shp",
            "*lines*.shp",
            "*line*.shp",
            "logs_centerlines*.shp",
            "logs_*centerlines*.shp",
        ])
    if lines_shp is None:
        raise FileNotFoundError(f"Could not find a line/centerline shapefile under: {out_dir}")

    if polys_shp is None:
        polys_shp = _find_first_match(out_dir, patterns=[
            "*polygon*.shp",
            "*polygons*.shp",
            "*footprint*.shp",
            "logs_merged*.shp",
            "logs_only*.shp",
        ])

    if aoi_shp is not None and not os.path.exists(aoi_shp):
        raise FileNotFoundError(f"AOI file not found: {aoi_shp}")

    return Inputs(lines_shp=lines_shp, polys_shp=polys_shp, aoi_shp=aoi_shp)

def run_ecology(out_dir: str,
                bins: int = 50,
                grid_size: float = 30.0,
                aoi_shp: Optional[str] = None,
                lines_shp: Optional[str] = None,
                polys_shp: Optional[str] = None,
                ripley: bool = False,
                ripley_rmax: float = 100.0,
                ripley_steps: int = 25) -> None:

    inputs = discover_inputs(out_dir, lines_shp=lines_shp, polys_shp=polys_shp, aoi_shp=aoi_shp)

    eco_dir = _mkdir(os.path.join(out_dir, "eco_metrics"))

    print("[INFO] Using inputs:")
    print(f"  Lines : {inputs.lines_shp}")
    print(f"  Polys : {inputs.polys_shp if inputs.polys_shp else '(none found)'}")
    print(f"  AOI   : {inputs.aoi_shp if inputs.aoi_shp else '(auto)'}")

    # read
    g_lines = _read_layer(inputs.lines_shp)
    g_poly = _read_layer(inputs.polys_shp) if inputs.polys_shp else None

    # ensure metric CRS
    g_lines, noteL = _ensure_projected_meters(g_lines)
    if noteL:
        print(noteL)
    if g_poly is not None:
        g_poly = g_poly.set_crs(g_lines.crs, allow_override=True) if g_poly.crs is None else g_poly.to_crs(g_lines.crs)

    # AOI
    if inputs.aoi_shp:
        g_aoi = _read_layer(inputs.aoi_shp)
        g_aoi = g_aoi.set_crs(g_lines.crs, allow_override=True) if g_aoi.crs is None else g_aoi.to_crs(g_lines.crs)
        aoi_geom = unary_union(g_aoi.geometry.values)
        if aoi_geom.geom_type != "Polygon":
            aoi_geom = unary_union([g for g in getattr(aoi_geom, "geoms", [])])  # best effort
        aoi = aoi_geom
    else:
        if g_poly is not None and len(g_poly) > 0:
            aoi = _aoi_from_polygons(g_poly)
        else:
            aoi = _aoi_from_lines_bbox(g_lines, pad=0.0)

    area_m2 = float(aoi.area)
    area_ha = area_m2 / 10000.0

    # Global metrics
    lengths_m = _line_lengths(g_lines)
    total_len_m = float(np.nansum(lengths_m))
    n_logs = int(len(g_lines))

    dens_per_ha = (n_logs / area_ha) if area_ha > 0 else np.nan
    len_per_ha = (total_len_m / area_ha) if area_ha > 0 else np.nan

    # Orientation
    angles = np.array([_compute_bearing_deg_from_line(g) for g in g_lines.geometry.values], dtype=float)

    # Spatial points (centroids)
    cent = g_lines.geometry.centroid
    pts_xy = np.column_stack([cent.x.to_numpy(dtype=float), cent.y.to_numpy(dtype=float)])

    nni, nn_obs, nn_exp = _nearest_neighbor_index(pts_xy, area_m2)

    # CV across tiles: use grid metrics for length_m_per_ha (and count_per_ha)
    grid = _make_grid(aoi, grid_size)
    grid.crs = g_lines.crs
    grid_metrics = _grid_metrics(grid, g_lines, g_poly)

    cv_len = float(np.nanstd(grid_metrics["length_m_per_ha"], ddof=1) / np.nanmean(grid_metrics["length_m_per_ha"])) \
        if np.nanmean(grid_metrics["length_m_per_ha"]) > 0 else np.nan
    cv_cnt = float(np.nanstd(grid_metrics["count_per_ha"], ddof=1) / np.nanmean(grid_metrics["count_per_ha"])) \
        if np.nanmean(grid_metrics["count_per_ha"]) > 0 else np.nan

    # Save summary CSV
    summary = {
        "aoi_area_m2": area_m2,
        "aoi_area_ha": area_ha,
        "n_logs": n_logs,
        "total_log_length_m": total_len_m,
        "log_density_per_ha": dens_per_ha,
        "length_m_per_ha": len_per_ha,
        "NNI": nni,
        "NN_mean_observed_m": nn_obs,
        "NN_mean_expected_CSR_m": nn_exp,
        "CV_length_m_per_ha_across_grid": cv_len,
        "CV_count_per_ha_across_grid": cv_cnt,
        "grid_size_m": grid_size,
        "crs": str(g_lines.crs),
    }
    summary_csv = os.path.join(eco_dir, "eco_summary.csv")
    pd.DataFrame([summary]).to_csv(summary_csv, index=False)

    # Save per-log metrics CSV
    per_log = pd.DataFrame({
        "log_id": np.arange(n_logs, dtype=int),
        "length_m": lengths_m,
        "orientation_deg_0_180": angles,
    })
    perlog_csv = os.path.join(eco_dir, "per_log_metrics.csv")
    per_log.to_csv(perlog_csv, index=False)

    # Save grid CSV + shapefile
    grid_csv = os.path.join(eco_dir, "grid_metrics.csv")
    grid_metrics.drop(columns="geometry").to_csv(grid_csv, index=False)

    grid_shp = os.path.join(eco_dir, "grid_metrics.shp")
    try:
        grid_metrics.to_file(grid_shp)
    except Exception as e:
        print(f"[WARN] Could not write grid shapefile: {e}")

    # Plots
    _save_hist(lengths_m, bins=bins,
               title="Log length distribution",
               xlabel="Length (m)",
               out_png=os.path.join(eco_dir, "length_distribution.png"))

    _save_rose(angles, bins=min(36, max(12, bins // 2)),
               title="Log orientation (rose diagram, 0–180°)",
               out_png=os.path.join(eco_dir, "orientation_rose.png"))

    _save_grid_map(grid_metrics, "count_per_ha",
                   title=f"Log density map (count per ha), grid={grid_size} m",
                   out_png=os.path.join(eco_dir, "grid_count_per_ha.png"))

    _save_grid_map(grid_metrics, "length_m_per_ha",
                   title=f"Log length density (m per ha), grid={grid_size} m",
                   out_png=os.path.join(eco_dir, "grid_length_m_per_ha.png"))

    # Optional Ripley's K / L(r)
    if ripley:
        radii = np.linspace(grid_size, ripley_rmax, ripley_steps)
        df_k = _ripley_k(pts_xy, area_m2, radii)
        df_k.to_csv(os.path.join(eco_dir, "ripley_k.csv"), index=False)
        _save_ripley_plot(df_k,
                          title="Ripley's L(r) (no edge correction) — >0 clustered, <0 regular",
                          out_png=os.path.join(eco_dir, "ripley_L.png"))

    # Console summary
    print("\n================ ECO METRICS SUMMARY ================")
    print(f"AOI area (ha)           : {area_ha:,.3f}")
    print(f"N logs                  : {n_logs:,}")
    print(f"Total length (m)        : {total_len_m:,.2f}")
    print(f"Log density (logs/ha)   : {dens_per_ha:,.3f}")
    print(f"Length density (m/ha)   : {len_per_ha:,.3f}")
    print(f"NNI (clustering)        : {nni:,.3f}  ( <1 clustered, ~1 random, >1 regular )")
    print(f"CV length/ha across grid: {cv_len:,.3f}")
    print(f"CV count/ha across grid : {cv_cnt:,.3f}")
    print("Outputs written to      :", eco_dir)
    print("  - eco_summary.csv")
    print("  - per_log_metrics.csv")
    print("  - grid_metrics.csv (+ grid_metrics.shp if supported)")
    print("  - length_distribution.png")
    print("  - orientation_rose.png")
    print("  - grid_count_per_ha.png")
    print("  - grid_length_m_per_ha.png")
    if ripley:
        print("  - ripley_k.csv")
        print("  - ripley_L.png")
    print("=====================================================\n")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Ecological deadwood metrics from existing DeadwoodAI post outputs (lines/polygons)."
    )
    p.add_argument("--out_dir", required=True, help="Folder containing post outputs (lines/polygons).")
    p.add_argument("--bins", type=int, default=50, help="Histogram bins.")
    p.add_argument("--grid_size", type=float, default=30.0, help="Grid cell size in meters for density maps.")
    p.add_argument("--aoi_shp", default=None, help="Optional AOI polygon shapefile to use instead of auto AOI.")
    p.add_argument("--lines_shp", default=None, help="Optional explicit line shapefile path.")
    p.add_argument("--polys_shp", default=None, help="Optional explicit polygon shapefile path.")
    p.add_argument("--ripley", action="store_true", help="Also compute Ripley's K/L(r) (simple, no edge correction).")
    p.add_argument("--ripley_rmax", type=float, default=100.0, help="Max radius (m) for Ripley K.")
    p.add_argument("--ripley_steps", type=int, default=25, help="Number of radii steps for Ripley K.")
    return p

def main():
    ap = build_argparser()
    args = ap.parse_args()

    run_ecology(
        out_dir=args.out_dir,
        bins=args.bins,
        grid_size=args.grid_size,
        aoi_shp=args.aoi_shp,
        lines_shp=args.lines_shp,
        polys_shp=args.polys_shp,
        ripley=args.ripley,
        ripley_rmax=args.ripley_rmax,
        ripley_steps=args.ripley_steps,
    )

if __name__ == "__main__":
    main()
