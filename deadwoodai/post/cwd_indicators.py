#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
DeadwoodAI - CWD Indicators Module (publication-focused, no extra datasets required)

Inputs (typical DeadwoodAI post outputs):
  - logs_merged.shp                    (POLYGON)
  - logs_merged_straightened.shp       (POLYGON)
  - logs_centerlines.shp               (LINESTRING)

Outputs:
  - cwd_summary.csv                    (key indicators per layer)
  - cwd_metrics_<layer>.csv            (per-feature metrics)
  - Figures (PNG):
      * length_hist_<layer>.png
      * width_hist_<layer>.png
      * aspect_hist_<layer>.png
      * volume_hist_<layer>.png
      * orientation_rose_<layer>.png
      * length_density_grid_<layer>.png
      * patch_sizes_<layer>.png
      * ripleyK_<layer>.png  (if computed)
  - Optional: cwd_report.pdf (compact one-page report)

Key indicator families:
  (A) Size/structure: length, width, aspect, area, volume proxy, Shannon size diversity, Gini inequality
  (B) Orientation signature: mean direction, circular variance, Rayleigh test p-value, rose diagram
  (C) Spatial patterning: Nearest Neighbor Index (NNI), optional Ripley's K across radii
  (D) Continuity/patchiness proxies: grid length density stats, occupied fraction, largest patch area, patch size distribution

Notes:
  - Requires projected CRS in meters. If input is geographic, module auto-projects to an estimated UTM CRS.
  - For polygons: length/width estimated from minimum rotated rectangle unless fields already exist.
  - Volume proxy uses cylinder assumption: V = pi*(D/2)^2*L where D ~ width.

Dependencies:
  geopandas, shapely, numpy, pandas, matplotlib
  optional: scipy (for KDTree + Rayleigh p-value refinement; has pure-numpy fallback)
  optional: reportlab (for PDF)
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString, Polygon, Point
from shapely.ops import unary_union

import matplotlib.pyplot as plt

# -----------------------------
# Optional imports
# -----------------------------
try:
    from scipy.spatial import cKDTree  # type: ignore
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

try:
    from reportlab.lib.pagesizes import letter  # type: ignore
    from reportlab.pdfgen import canvas  # type: ignore
    _HAS_REPORTLAB = True
except Exception:
    _HAS_REPORTLAB = False


# ============================================================
# Utilities
# ============================================================

def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def _is_projected_meters(gdf: gpd.GeoDataFrame) -> bool:
    try:
        if gdf.crs is None:
            return False
        # crude but practical: projected CRS usually has axis units in meters
        unit = gdf.crs.axis_info[0].unit_name if gdf.crs.axis_info else ""
        return "metre" in unit.lower() or "meter" in unit.lower()
    except Exception:
        return False

def _ensure_projected_meters(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    If CRS is geographic or missing, estimate a local UTM CRS from centroid and project.
    """
    if gdf.crs is None:
        raise ValueError("Input has no CRS. Please define CRS before running (or write it when exporting).")

    if _is_projected_meters(gdf):
        return gdf

    # Estimate UTM from centroid (GeoPandas helper)
    try:
        utm = gdf.estimate_utm_crs()
        return gdf.to_crs(utm)
    except Exception:
        # fallback to Web Mercator (less ideal, but meters)
        return gdf.to_crs(3857)

def _drop_empty_and_fix(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.copy()
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()]
    # buffer(0) can fix minor ring/self-intersection issues
    def _fix(geom):
        try:
            if geom is None:
                return None
            if geom.is_valid:
                return geom
            return geom.buffer(0)
        except Exception:
            return geom
    gdf["geometry"] = gdf.geometry.apply(_fix)
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()]
    return gdf

def _to_lines(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return gdf[gdf.geometry.type.isin(["LineString", "MultiLineString"])].copy()

def _to_polys(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].copy()

def _line_length_m(line) -> float:
    try:
        return float(line.length)
    except Exception:
        return float("nan")

def _line_azimuth_deg(line: LineString) -> float:
    """
    Undirected azimuth [0, 180). Uses endpoints of the longest segment.
    """
    if line is None or line.is_empty:
        return float("nan")

    # Use first and last coordinate for simplicity (centerlines are usually straight-ish)
    coords = list(line.coords)
    if len(coords) < 2:
        return float("nan")
    x0, y0 = coords[0]
    x1, y1 = coords[-1]
    dx = x1 - x0
    dy = y1 - y0
    ang = math.degrees(math.atan2(dy, dx))  # [-180, 180]
    ang = (ang + 360.0) % 360.0
    # undirected: fold to [0, 180)
    if ang >= 180.0:
        ang -= 180.0
    return float(ang)

def _min_rot_rect_dims(poly: Polygon) -> Tuple[float, float, float]:
    """
    Returns (L, W, angle_deg) for polygon using minimum rotated rectangle.
    L >= W.
    angle_deg is undirected [0, 180).
    """
    if poly is None or poly.is_empty:
        return (float("nan"), float("nan"), float("nan"))

    try:
        r = poly.minimum_rotated_rectangle
        coords = list(r.exterior.coords)
        # rectangle has 5 points (closed)
        # compute edge lengths between consecutive coords
        edges = []
        for i in range(4):
            x0, y0 = coords[i]
            x1, y1 = coords[i+1]
            edges.append(((x1-x0), (y1-y0), math.hypot(x1-x0, y1-y0)))
        # two unique lengths (L and W)
        lengths = sorted([e[2] for e in edges], reverse=True)
        L = lengths[0]
        W = lengths[2]  # the shorter one (since [L,L,W,W])
        # angle from the longest edge
        longest = max(edges, key=lambda t: t[2])
        dx, dy, _ = longest
        ang = math.degrees(math.atan2(dy, dx))
        ang = (ang + 360.0) % 360.0
        if ang >= 180.0:
            ang -= 180.0
        # ensure L>=W
        if W > L:
            L, W = W, L
        return (float(L), float(W), float(ang))
    except Exception:
        return (float("nan"), float("nan"), float("nan"))

def _gini(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    if np.all(x == 0):
        return 0.0
    x = np.sort(x)
    n = x.size
    cumx = np.cumsum(x)
    g = (n + 1 - 2 * np.sum(cumx) / cumx[-1]) / n
    return float(g)

def _shannon_diversity(values: np.ndarray, bins: int = 10) -> float:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    hist, _ = np.histogram(v, bins=bins)
    p = hist.astype(float)
    p = p[p > 0]
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())

def _circular_stats_undirected_deg(angles_deg: np.ndarray) -> Dict[str, float]:
    """
    Undirected angles in degrees [0, 180).
    We do circular stats on doubled angles (0..360) then halve back.
    Returns: mean_dir_deg, circ_var, R (mean resultant length), rayleigh_p (approx).
    """
    a = np.asarray(angles_deg, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"mean_dir_deg": float("nan"), "circ_var": float("nan"), "R": float("nan"), "rayleigh_p": float("nan")}

    # double angles for undirected
    theta = np.deg2rad(2.0 * a)
    C = np.mean(np.cos(theta))
    S = np.mean(np.sin(theta))
    R = math.hypot(C, S)  # mean resultant length in doubled space
    mean_theta = math.atan2(S, C)
    mean_deg = (math.degrees(mean_theta) / 2.0) % 180.0
    circ_var = 1.0 - R

    # Rayleigh test (approx). For n>10 works well.
    n = a.size
    z = n * (R ** 2)
    # p approx (Mardia & Jupp): p ≈ exp(-z) * [1 + (2z - z^2)/(4n) - ...]
    p = math.exp(-z)
    p *= (1.0 + (2.0*z - z*z) / (4.0*n) - (24.0*z - 132.0*z*z + 76.0*z**3 - 9.0*z**4) / (288.0 * n*n))
    p = max(0.0, min(1.0, p))

    return {"mean_dir_deg": float(mean_deg), "circ_var": float(circ_var), "R": float(R), "rayleigh_p": float(p)}

def _nearest_neighbor_index(points_xy: np.ndarray, area_m2: float) -> Dict[str, float]:
    """
    NNI = observed mean NN distance / expected mean NN distance for CSR (Poisson).
    Expected distance ~ 0.5 / sqrt(lambda), lambda = n/area.
    """
    pts = np.asarray(points_xy, dtype=float)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    n = pts.shape[0]
    if n < 3 or not np.isfinite(area_m2) or area_m2 <= 0:
        return {"nni": float("nan"), "nn_mean_m": float("nan"), "nn_expected_m": float("nan")}

    if _HAS_SCIPY:
        tree = cKDTree(pts)
        d, _ = tree.query(pts, k=2)  # k=1 is itself
        nn = d[:, 1]
        nn_mean = float(np.mean(nn))
    else:
        # O(n^2) fallback (ok for a few thousand)
        dmin = []
        for i in range(n):
            di = np.sqrt(((pts - pts[i])**2).sum(axis=1))
            di[i] = np.inf
            dmin.append(np.min(di))
        nn_mean = float(np.mean(dmin))

    lam = n / area_m2
    nn_expected = 0.5 / math.sqrt(lam)
    nni = nn_mean / nn_expected
    return {"nni": float(nni), "nn_mean_m": float(nn_mean), "nn_expected_m": float(nn_expected)}

def _ripley_k(points_xy: np.ndarray, area_m2: float, radii: np.ndarray) -> Optional[pd.DataFrame]:
    """
    Ripley's K(r) (edge-correction not applied). Uses KDTree if SciPy available.
    Returns DataFrame with r, K, L = sqrt(K/pi)-r (L-function deviation).
    """
    pts = np.asarray(points_xy, dtype=float)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    n = pts.shape[0]
    if n < 20 or not np.isfinite(area_m2) or area_m2 <= 0:
        return None

    # keep it safe: skip huge n to avoid heavy compute
    if n > 8000:
        return None

    if not _HAS_SCIPY:
        return None

    tree = cKDTree(pts)
    Kvals = []
    for r in radii:
        # count neighbors within r for each point (includes itself)
        counts = tree.query_ball_point(pts, r=r, return_length=True) - 1
        # K(r) = (area / n^2) * sum_i sum_j I(d_ij <= r)
        K = (area_m2 / (n * n)) * float(np.sum(counts))
        Kvals.append(K)
    Kvals = np.array(Kvals, dtype=float)
    L = np.sqrt(Kvals / math.pi) - radii
    return pd.DataFrame({"r_m": radii, "K": Kvals, "L_minus_r": L})

def _sample_line_points(line: LineString, step_m: float) -> np.ndarray:
    """
    Sample points along a line at spacing ~step_m. Returns Nx2 array.
    """
    if line is None or line.is_empty:
        return np.zeros((0, 2), dtype=float)
    L = line.length
    if not np.isfinite(L) or L <= 0:
        return np.zeros((0, 2), dtype=float)
    n = max(2, int(math.ceil(L / step_m)) + 1)
    dists = np.linspace(0, L, n)
    pts = [line.interpolate(float(d)) for d in dists]
    arr = np.array([[p.x, p.y] for p in pts], dtype=float)
    return arr

def _grid_index(x: float, y: float, x0: float, y0: float, cs: float) -> Tuple[int, int]:
    return (int(math.floor((x - x0) / cs)), int(math.floor((y - y0) / cs)))

def _connected_patches(mask: np.ndarray) -> List[int]:
    """
    4-neighborhood connected component sizes (in cells) from boolean mask.
    Returns list of component sizes.
    """
    H, W = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    sizes = []
    for r in range(H):
        for c in range(W):
            if not mask[r, c] or visited[r, c]:
                continue
            # BFS
            q = [(r, c)]
            visited[r, c] = True
            cnt = 0
            while q:
                rr, cc = q.pop()
                cnt += 1
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    r2, c2 = rr+dr, cc+dc
                    if 0 <= r2 < H and 0 <= c2 < W and mask[r2, c2] and not visited[r2, c2]:
                        visited[r2, c2] = True
                        q.append((r2, c2))
            sizes.append(cnt)
    return sizes


# ============================================================
# Metrics computation
# ============================================================

@dataclass
class LayerOutputs:
    name: str
    per_feature_csv: Path
    figs: Dict[str, Path]


def _empty_layer_outputs(layer_name: str, out_dir: Path, is_lines: bool) -> Tuple[LayerOutputs, Dict[str, float]]:
    """Write an empty per-feature table and an explicit zero-feature summary."""
    columns = ["length_m", "azimuth_deg_0_180"] if is_lines else [
        "area_m2", "perimeter_m", "length_m", "width_m", "aspect_L_over_W",
        "azimuth_deg_0_180", "volume_proxy_m3",
    ]
    per_feature_csv = Path(out_dir) / f"cwd_metrics_{layer_name}.csv"
    pd.DataFrame(columns=columns).to_csv(per_feature_csv, index=False)
    return LayerOutputs(layer_name, per_feature_csv, {}), {"layer": layer_name, "n_features": 0}

def compute_metrics_for_centerlines(
    gdf_lines: gpd.GeoDataFrame,
    layer_name: str,
    out_dir: Path,
    grid_cell_m: float = 10.0,
    rose_bins: int = 18,
    ripley: bool = True,
) -> LayerOutputs:
    out_dir = Path(out_dir)
    _safe_mkdir(out_dir)

    gdf = _drop_empty_and_fix(_to_lines(gdf_lines))
    if gdf.empty:
        raise ValueError(f"[{layer_name}] No line features found.")

    gdf = _ensure_projected_meters(gdf)

    # area for spatial stats (convex hull of all features)
    hull = unary_union(gdf.geometry).convex_hull
    area_m2 = float(hull.area) if hull is not None else float("nan")

    # per-feature basics
    lengths = gdf.geometry.apply(_line_length_m).to_numpy(dtype=float)
    az = gdf.geometry.apply(_line_azimuth_deg).to_numpy(dtype=float)

    df = pd.DataFrame({
        "length_m": lengths,
        "azimuth_deg_0_180": az,
    })

    # Orientation stats
    circ = _circular_stats_undirected_deg(df["azimuth_deg_0_180"].to_numpy())

    # NNI (using centroids)
    cent = gdf.geometry.centroid
    pts = np.vstack([cent.x.to_numpy(), cent.y.to_numpy()]).T
    nni = _nearest_neighbor_index(pts, area_m2=area_m2)

    # Ripley K
    rip_df = None
    if ripley:
        radii = np.linspace(grid_cell_m, grid_cell_m * 15.0, 15)  # 1..15 cells
        rip_df = _ripley_k(pts, area_m2=area_m2, radii=radii)

    # Grid-based continuity proxies using sampled points
    minx, miny, maxx, maxy = hull.bounds
    cs = float(grid_cell_m)
    W = int(math.ceil((maxx - minx) / cs))
    H = int(math.ceil((maxy - miny) / cs))
    grid_len = np.zeros((H, W), dtype=float)

    step = max(0.5, cs / 2.0)
    for geom, L in zip(gdf.geometry, lengths):
        if not np.isfinite(L) or L <= 0:
            continue
        samp = _sample_line_points(geom, step_m=step)
        if samp.shape[0] < 2:
            continue
        # approximate length contribution per segment ~ step (works well for density surfaces)
        seg_len = float(L / max(1, (samp.shape[0] - 1)))
        for x, y in samp:
            ci, ri = _grid_index(x, y, minx, miny, cs)  # col, row
            if 0 <= ri < H and 0 <= ci < W:
                grid_len[ri, ci] += seg_len

    cell_area_m2 = cs * cs
    # normalize to length density (m per m^2) and also report per ha (m/ha) by *10000
    grid_len_density_m_per_m2 = grid_len / cell_area_m2
    grid_len_density_m_per_ha = grid_len_density_m_per_m2 * 10000.0

    flat = grid_len_density_m_per_ha.ravel()
    flat = flat[np.isfinite(flat)]
    occupied = flat > 0

    occupied_fraction = float(np.mean(occupied)) if flat.size else float("nan")
    cv = float(np.std(flat) / np.mean(flat)) if flat.size and np.mean(flat) > 0 else float("nan")
    gini = _gini(flat)
    shannon = _shannon_diversity(flat, bins=12)

    # patch sizes (occupied cells)
    mask = (grid_len_density_m_per_ha > 0)
    patch_sizes = _connected_patches(mask)
    largest_patch_cells = int(max(patch_sizes)) if patch_sizes else 0
    largest_patch_area_m2 = float(largest_patch_cells * cell_area_m2)

    # ------------------------
    # Save per-feature metrics
    # ------------------------
    per_feature_csv = out_dir / f"cwd_metrics_{layer_name}.csv"
    df.to_csv(per_feature_csv, index=False)

    # ------------------------
    # Figures
    # ------------------------
    figs: Dict[str, Path] = {}

    def _save_hist(series: np.ndarray, fname: str, xlabel: str):
        p = out_dir / fname
        plt.figure()
        v = series[np.isfinite(series)]
        plt.hist(v, bins=60)
        plt.xlabel(xlabel)
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(p, dpi=200)
        plt.close()
        figs[fname] = p

    _save_hist(lengths, f"length_hist_{layer_name}.png", "Centerline length (m)")

    # Rose diagram
    p_rose = out_dir / f"orientation_rose_{layer_name}.png"
    plt.figure()
    a = az[np.isfinite(az)]
    # undirected: 0..180
    bins = np.linspace(0, 180, rose_bins + 1)
    counts, edges = np.histogram(a, bins=bins)
    # polar plot uses radians; map 0..180 to 0..pi
    theta = np.deg2rad((edges[:-1] + edges[1:]) / 2.0)
    widths = np.deg2rad(np.diff(edges))
    ax = plt.subplot(111, polar=True)
    ax.bar(theta, counts, width=widths, align="center")
    ax.set_theta_zero_location("E")
    # Azimuths are atan2(dy, dx), measured counterclockwise from projected east.
    # Matplotlib's default direction (+1) therefore preserves their map orientation.
    ax.set_theta_direction(1)
    ax.set_title("Axis direction (counterclockwise from east, 0–180°)")
    plt.tight_layout()
    plt.savefig(p_rose, dpi=200)
    plt.close()
    figs[p_rose.name] = p_rose

    # Grid density map
    p_grid = out_dir / f"length_density_grid_{layer_name}.png"
    plt.figure()
    plt.imshow(grid_len_density_m_per_ha, origin="lower")
    plt.colorbar(label="Line-length density (m ha⁻¹)")
    plt.title(f"Length density grid (cell={cs:.1f} m)")
    plt.tight_layout()
    plt.savefig(p_grid, dpi=200)
    plt.close()
    figs[p_grid.name] = p_grid

    # Patch sizes
    p_patch = out_dir / f"patch_sizes_{layer_name}.png"
    plt.figure()
    if patch_sizes:
        plt.hist(np.array(patch_sizes) * cell_area_m2, bins=50)
    plt.xlabel("Patch area (m²) (occupied grid cells)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(p_patch, dpi=200)
    plt.close()
    figs[p_patch.name] = p_patch

    # Ripley K plot (optional)
    if rip_df is not None and not rip_df.empty:
        p_rip = out_dir / f"ripleyK_{layer_name}.png"
        plt.figure()
        plt.plot(rip_df["r_m"], rip_df["L_minus_r"])
        plt.axhline(0, linewidth=1)
        plt.xlabel("r (m)")
        plt.ylabel("L(r) - r")
        plt.title("Ripley L deviation (positive = clustered)")
        plt.tight_layout()
        plt.savefig(p_rip, dpi=200)
        plt.close()
        figs[p_rip.name] = p_rip

    # ------------------------
    # Summary row for this layer
    # ------------------------
    summary = {
        "layer": layer_name,
        "n_features": int(len(df)),
        "length_m_sum": float(np.nansum(lengths)),
        "length_m_median": float(np.nanmedian(lengths)),
        "length_m_p90": float(np.nanpercentile(lengths[np.isfinite(lengths)], 90)) if np.isfinite(lengths).any() else float("nan"),

        # Orientation signature
        "orient_mean_deg_0_180": circ["mean_dir_deg"],
        "orient_circ_var": circ["circ_var"],
        "orient_R": circ["R"],
        "orient_rayleigh_p": circ["rayleigh_p"],

        # Spatial patterning
        "area_hull_m2": float(area_m2),
        "nni": nni["nni"],
        "nn_mean_m": nni["nn_mean_m"],

        # Continuity / patchiness proxies
        "grid_cell_m": float(cs),
        "grid_occupied_fraction": float(occupied_fraction),
        "grid_length_density_cv": float(cv),
        "grid_length_density_gini": float(gini),
        "grid_length_density_shannon": float(shannon),
        "largest_patch_area_m2": float(largest_patch_area_m2),
    }

    # save summary json for layer (handy for debugging)
    (out_dir / f"cwd_summary_{layer_name}.json").write_text(json.dumps(summary, indent=2))

    return LayerOutputs(
        name=layer_name,
        per_feature_csv=per_feature_csv,
        figs=figs,
    ), summary


def compute_metrics_for_polygons(
    gdf_poly: gpd.GeoDataFrame,
    layer_name: str,
    out_dir: Path,
    grid_cell_m: float = 10.0,
    ripley: bool = True,
) -> Tuple[LayerOutputs, Dict[str, float]]:
    out_dir = Path(out_dir)
    _safe_mkdir(out_dir)

    gdf = _drop_empty_and_fix(_to_polys(gdf_poly))
    if gdf.empty:
        raise ValueError(f"[{layer_name}] No polygon features found.")

    gdf = _ensure_projected_meters(gdf)

    # area for spatial stats (convex hull of all features)
    hull = unary_union(gdf.geometry).convex_hull
    area_m2 = float(hull.area) if hull is not None else float("nan")

    # compute length/width from MRR (unless existing columns are present)
    has_len = "mbg_len_m" in gdf.columns
    has_wid = "mbg_wid_m" in gdf.columns

    Ls = []
    Ws = []
    Ang = []
    Areas = gdf.geometry.area.to_numpy(dtype=float)

    if has_len and has_wid:
        Ls = gdf["mbg_len_m"].to_numpy(dtype=float)
        Ws = gdf["mbg_wid_m"].to_numpy(dtype=float)
        # try to infer angle if present
        if "mbg_ang" in gdf.columns:
            Ang = gdf["mbg_ang"].to_numpy(dtype=float)
        else:
            Ang = np.array([_min_rot_rect_dims(p)[2] for p in gdf.geometry], dtype=float)
    else:
        dims = [ _min_rot_rect_dims(p) for p in gdf.geometry ]
        Ls = np.array([d[0] for d in dims], dtype=float)
        Ws = np.array([d[1] for d in dims], dtype=float)
        Ang = np.array([d[2] for d in dims], dtype=float)

    aspect = Ls / np.maximum(Ws, 1e-6)

    # Volume proxy: cylinder using width as diameter
    # V = pi*(D/2)^2 * L
    D = Ws
    volume_m3 = math.pi * (D/2.0)**2 * Ls

    # Per-feature table
    df = pd.DataFrame({
        "area_m2": Areas,
        "length_m": Ls,
        "width_m": Ws,
        "aspect_L_over_W": aspect,
        "azimuth_deg_0_180": Ang,
        "volume_proxy_m3": volume_m3
    })

    # Orientation stats (undirected)
    circ = _circular_stats_undirected_deg(df["azimuth_deg_0_180"].to_numpy())

    # NNI using centroids
    cent = gdf.geometry.centroid
    pts = np.vstack([cent.x.to_numpy(), cent.y.to_numpy()]).T
    nni = _nearest_neighbor_index(pts, area_m2=area_m2)

    # Ripley
    rip_df = None
    if ripley:
        radii = np.linspace(grid_cell_m, grid_cell_m * 15.0, 15)
        rip_df = _ripley_k(pts, area_m2=area_m2, radii=radii)

    # Continuity / patchiness proxies using centroids weighted by length
    # (Polys represent footprints; using length proxy is still meaningful for fuels continuity)
    minx, miny, maxx, maxy = hull.bounds
    cs = float(grid_cell_m)
    W = int(math.ceil((maxx - minx) / cs))
    H = int(math.ceil((maxy - miny) / cs))
    grid_len = np.zeros((H, W), dtype=float)

    for (x, y), L in zip(pts, Ls):
        if not np.isfinite(x) or not np.isfinite(y) or not np.isfinite(L):
            continue
        ci, ri = _grid_index(float(x), float(y), minx, miny, cs)
        if 0 <= ri < H and 0 <= ci < W:
            grid_len[ri, ci] += float(L)

    cell_area_m2 = cs * cs
    grid_len_density_m_per_ha = (grid_len / cell_area_m2) * 10000.0

    flat = grid_len_density_m_per_ha.ravel()
    flat = flat[np.isfinite(flat)]
    occupied = flat > 0

    occupied_fraction = float(np.mean(occupied)) if flat.size else float("nan")
    cv = float(np.std(flat) / np.mean(flat)) if flat.size and np.mean(flat) > 0 else float("nan")
    gini = _gini(flat)
    shannon = _shannon_diversity(flat, bins=12)

    mask = (grid_len_density_m_per_ha > 0)
    patch_sizes = _connected_patches(mask)
    largest_patch_cells = int(max(patch_sizes)) if patch_sizes else 0
    largest_patch_area_m2 = float(largest_patch_cells * cell_area_m2)

    # save per-feature
    per_feature_csv = out_dir / f"cwd_metrics_{layer_name}.csv"
    df.to_csv(per_feature_csv, index=False)

    # figures
    figs: Dict[str, Path] = {}

    def _save_hist(series: np.ndarray, fname: str, xlabel: str):
        p = out_dir / fname
        plt.figure()
        v = series[np.isfinite(series)]
        plt.hist(v, bins=60)
        plt.xlabel(xlabel)
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(p, dpi=200)
        plt.close()
        figs[p.name] = p

    _save_hist(df["length_m"].to_numpy(), f"length_hist_{layer_name}.png", "Minimum rotated rectangle length (m)")
    _save_hist(df["width_m"].to_numpy(), f"width_hist_{layer_name}.png", "Minimum rotated rectangle width (m)")
    _save_hist(df["aspect_L_over_W"].to_numpy(), f"aspect_hist_{layer_name}.png", "Aspect ratio (L/W)")
    _save_hist(df["volume_proxy_m3"].to_numpy(), f"volume_hist_{layer_name}.png", "Volume proxy (m³)")

    # rose plot
    p_rose = out_dir / f"orientation_rose_{layer_name}.png"
    plt.figure()
    a = df["azimuth_deg_0_180"].to_numpy()
    a = a[np.isfinite(a)]
    bins = np.linspace(0, 180, 19)  # 10° bins
    counts, edges = np.histogram(a, bins=bins)
    theta = np.deg2rad((edges[:-1] + edges[1:]) / 2.0)
    widths = np.deg2rad(np.diff(edges))
    ax = plt.subplot(111, polar=True)
    ax.bar(theta, counts, width=widths, align="center")
    ax.set_theta_zero_location("E")
    # Azimuths are atan2(dy, dx), measured counterclockwise from projected east.
    # Matplotlib's default direction (+1) therefore preserves their map orientation.
    ax.set_theta_direction(1)
    ax.set_title("Axis direction (counterclockwise from east, 0–180°)")
    plt.tight_layout()
    plt.savefig(p_rose, dpi=200)
    plt.close()
    figs[p_rose.name] = p_rose

    # grid density map
    p_grid = out_dir / f"length_density_grid_{layer_name}.png"
    plt.figure()
    plt.imshow(grid_len_density_m_per_ha, origin="lower")
    plt.colorbar(label="Line-length density (m ha⁻¹)")
    plt.title(f"Length density grid (cell={cs:.1f} m)")
    plt.tight_layout()
    plt.savefig(p_grid, dpi=200)
    plt.close()
    figs[p_grid.name] = p_grid

    # patch sizes
    p_patch = out_dir / f"patch_sizes_{layer_name}.png"
    plt.figure()
    if patch_sizes:
        plt.hist(np.array(patch_sizes) * cell_area_m2, bins=50)
    plt.xlabel("Patch area (m²) (occupied grid cells)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(p_patch, dpi=200)
    plt.close()
    figs[p_patch.name] = p_patch

    # ripley
    if rip_df is not None and not rip_df.empty:
        p_rip = out_dir / f"ripleyK_{layer_name}.png"
        plt.figure()
        plt.plot(rip_df["r_m"], rip_df["L_minus_r"])
        plt.axhline(0, linewidth=1)
        plt.xlabel("r (m)")
        plt.ylabel("L(r) - r")
        plt.title("Ripley L deviation (positive = clustered)")
        plt.tight_layout()
        plt.savefig(p_rip, dpi=200)
        plt.close()
        figs[p_rip.name] = p_rip

    # interesting size diversity + inequality (publication friendly)
    size_div = _shannon_diversity(df["length_m"].to_numpy(), bins=12)
    size_gini = _gini(df["volume_proxy_m3"].to_numpy())

    summary = {
        "layer": layer_name,
        "n_features": int(len(df)),

        # Size-structure
        "length_m_median": float(np.nanmedian(df["length_m"])),
        "length_m_p90": float(np.nanpercentile(df["length_m"][np.isfinite(df["length_m"])], 90)) if np.isfinite(df["length_m"]).any() else float("nan"),
        "width_m_median": float(np.nanmedian(df["width_m"])),
        "aspect_median": float(np.nanmedian(df["aspect_L_over_W"])),
        "volume_proxy_m3_sum": float(np.nansum(df["volume_proxy_m3"])),
        "length_shannon_diversity": float(size_div),
        "volume_gini_inequality": float(size_gini),

        # Orientation signature
        "orient_mean_deg_0_180": circ["mean_dir_deg"],
        "orient_circ_var": circ["circ_var"],
        "orient_R": circ["R"],
        "orient_rayleigh_p": circ["rayleigh_p"],

        # Spatial patterning
        "area_hull_m2": float(area_m2),
        "nni": nni["nni"],
        "nn_mean_m": nni["nn_mean_m"],

        # Continuity / patchiness proxies
        "grid_cell_m": float(cs),
        "grid_occupied_fraction": float(occupied_fraction),
        "grid_length_density_cv": float(cv),
        "grid_length_density_gini": float(gini),
        "grid_length_density_shannon": float(shannon),
        "largest_patch_area_m2": float(largest_patch_area_m2),
    }

    (out_dir / f"cwd_summary_{layer_name}.json").write_text(json.dumps(summary, indent=2))

    return LayerOutputs(layer_name, per_feature_csv, figs), summary


# ============================================================
# Report (optional PDF)
# ============================================================

def _make_pdf_report(out_dir: Path, summary_rows: List[Dict[str, float]], figure_paths: List[Path], pdf_name: str = "cwd_report.pdf") -> Optional[Path]:
    if not _HAS_REPORTLAB:
        return None

    out_dir = Path(out_dir)
    pdf_path = out_dir / pdf_name
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    w, h = letter

    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, h - 50, "DeadwoodAI: CWD Indicators (UAV-derived fallen logs)")

    c.setFont("Helvetica", 9)
    y = h - 70
    c.drawString(50, y, "Key indicators (publication-focused): size/structure, orientation signature, spatial patterning, continuity proxies.")
    y -= 18

    # Table-like text block
    c.setFont("Helvetica-Bold", 10)
    c.drawString(50, y, "Summary by layer")
    y -= 14
    c.setFont("Helvetica", 8)

    # Print selected columns only (keep it “single publication” clean)
    cols = [
        "layer",
        "length_m_median",
        "length_m_p90",
        "aspect_median",
        "volume_proxy_m3_sum",
        "length_shannon_diversity",
        "volume_gini_inequality",
        "orient_mean_deg_0_180",
        "orient_rayleigh_p",
        "nni",
        "grid_length_density_cv",
        "largest_patch_area_m2",
    ]

    header = " | ".join(cols)
    c.drawString(50, y, header[:120])
    y -= 10

    for row in summary_rows:
        vals = []
        for k in cols:
            v = row.get(k, "")
            if isinstance(v, (int, float)) and np.isfinite(v):
                vals.append(f"{v:.3f}" if k != "layer" else str(v))
            else:
                vals.append(str(v))
        line = " | ".join([str(row.get("layer",""))] + vals[1:])
        c.drawString(50, y, line[:120])
        y -= 10
        if y < 240:
            break  # keep it 1 page

    # Add up to 4 figures (small)
    y_fig = 220
    x = 50
    max_per_row = 2
    shown = 0
    for fp in figure_paths:
        if shown >= 4:
            break
        try:
            c.drawImage(str(fp), x, y_fig, width=250, height=170, preserveAspectRatio=True, anchor='c')
            x += 270
            shown += 1
            if shown % max_per_row == 0:
                x = 50
                y_fig -= 180
        except Exception:
            continue

    c.showPage()
    c.save()
    return pdf_path


# ============================================================
# CLI Runner
# ============================================================

def run(
    merged_poly: Path,
    merged_straight_poly: Path,
    centerlines: Path,
    out_dir: Path,
    grid_cell_m: float = 10.0,
    ripley: bool = True,
    pdf: bool = True,
) -> None:
    out_dir = Path(out_dir)
    _safe_mkdir(out_dir)

    # Read layers
    gdf_merged = gpd.read_file(str(merged_poly))
    gdf_straight = gpd.read_file(str(merged_straight_poly))
    gdf_lines = gpd.read_file(str(centerlines))

    # Compute
    outputs = []
    summaries = []

    if gdf_merged.empty:
        out1, sum1 = _empty_layer_outputs("logs_merged", out_dir, is_lines=False)
    else:
        out1, sum1 = compute_metrics_for_polygons(gdf_merged, "logs_merged", out_dir, grid_cell_m=grid_cell_m, ripley=ripley)
    outputs.append(out1)
    summaries.append(sum1)

    if gdf_straight.empty:
        out2, sum2 = _empty_layer_outputs("logs_merged_straightened", out_dir, is_lines=False)
    else:
        out2, sum2 = compute_metrics_for_polygons(gdf_straight, "logs_merged_straightened", out_dir, grid_cell_m=grid_cell_m, ripley=ripley)
    outputs.append(out2)
    summaries.append(sum2)

    if gdf_lines.empty:
        out3, sum3 = _empty_layer_outputs("logs_centerlines", out_dir, is_lines=True)
    else:
        out3, sum3 = compute_metrics_for_centerlines(gdf_lines, "logs_centerlines", out_dir, grid_cell_m=grid_cell_m, ripley=ripley)
    outputs.append(out3)
    summaries.append(sum3)

    # Summary CSV
    summary_df = pd.DataFrame(summaries)
    summary_csv = out_dir / "cwd_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    # Make PDF (optional)
    if pdf and _HAS_REPORTLAB:
        # pick a few figures that are most “publication” useful
        fig_candidates = []
        for out in outputs:
            for key in out.figs:
                if ("orientation_rose" in key) or ("length_hist" in key) or ("length_density_grid" in key) or ("ripleyK" in key):
                    fig_candidates.append(out.figs[key])
        fig_candidates = [p for p in fig_candidates if p.exists()]
        _make_pdf_report(out_dir, summaries, fig_candidates[:4])

    # Write a tiny README snippet
    (out_dir / "cwd_outputs_readme.txt").write_text(
        "DeadwoodAI CWD Indicators outputs:\n"
        " - cwd_summary.csv: key indicators per layer\n"
        " - cwd_metrics_<layer>.csv: per-feature metrics\n"
        " - PNG figures: size, orientation, continuity, spatial patterning\n"
        " - cwd_report.pdf (optional): compact one-page report\n"
    )


def main():
    ap = argparse.ArgumentParser(description="DeadwoodAI: CWD Indicators (publication-focused).")
    ap.add_argument("--logs_merged", required=True, help="Path to logs_merged.shp (polygons).")
    ap.add_argument("--logs_merged_straightened", required=True, help="Path to logs_merged_straightened.shp (polygons).")
    ap.add_argument("--logs_centerlines", required=True, help="Path to logs_centerlines.shp (lines).")
    ap.add_argument("--out_dir", required=True, help="Output directory for metrics + plots.")
    ap.add_argument("--grid_cell_m", type=float, default=10.0, help="Grid cell size (m) for continuity/patch metrics.")
    ap.add_argument("--no_ripley", action="store_true", help="Disable Ripley K computation (faster).")
    ap.add_argument("--no_pdf", action="store_true", help="Disable PDF one-page report.")
    args = ap.parse_args()

    run(
        merged_poly=Path(args.logs_merged),
        merged_straight_poly=Path(args.logs_merged_straightened),
        centerlines=Path(args.logs_centerlines),
        out_dir=Path(args.out_dir),
        grid_cell_m=float(args.grid_cell_m),
        ripley=not args.no_ripley,
        pdf=not args.no_pdf,
    )


if __name__ == "__main__":
    main()
