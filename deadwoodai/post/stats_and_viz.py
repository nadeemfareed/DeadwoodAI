#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
DeadwoodAI - Stats & Visualization for postprocessed layers.

Inputs (expected in --out_dir):
  - logs_merged.shp
  - logs_merged_straightened.shp (optional)
  - logs_centerlines.shp

Outputs (written to --report_dir or --out_dir/reports):
  - summary_stats.csv
  - freq_tables_{metric}.csv
  - hist_{layer}_{metric}.png
  - compare_{metric}.png  (optional overlay comparison)

Notes:
- Works with projected CRS in meters. If data is geographic, it will attempt to reproject
  using each file's CRS + warn if missing.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt


# -------------------------
# IO helpers
# -------------------------
def read_layer(path: Path) -> gpd.GeoDataFrame:
    if not path.exists():
        return gpd.GeoDataFrame(geometry=[], crs=None)
    gdf = gpd.read_file(path)
    if gdf.empty:
        return gdf
    # drop empty geometries
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf = gdf.reset_index(drop=True)
    return gdf


def ensure_meters(gdf: gpd.GeoDataFrame, name: str) -> gpd.GeoDataFrame:
    """
    Ensure projected CRS (meters) for correct length/area.
    If CRS missing, we proceed but metrics may be wrong.
    """
    if gdf.empty:
        return gdf

    if gdf.crs is None:
        warnings.warn(f"[{name}] CRS is missing. Length/area may be incorrect.", RuntimeWarning)
        return gdf

    # If geographic, reproject to a local UTM zone based on centroid
    if gdf.crs.is_geographic:
        # Estimate UTM from centroid lon/lat
        c = gdf.geometry.unary_union.centroid
        lon, lat = float(c.x), float(c.y)
        zone = int((lon + 180) // 6) + 1
        epsg = 32600 + zone if lat >= 0 else 32700 + zone
        gdf = gdf.to_crs(epsg=epsg)
        warnings.warn(f"[{name}] Reprojected from geographic to EPSG:{epsg} for meters.", RuntimeWarning)

    return gdf


# -------------------------
# Metric extraction
# -------------------------
def _safe_num(s):
    s = pd.to_numeric(s, errors="coerce")
    return s.replace([np.inf, -np.inf], np.nan)


def polygon_metrics(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame with polygon metrics; uses existing columns if present,
    otherwise computes basic ones.
    """
    if gdf.empty:
        return pd.DataFrame()

    geom = gdf.geometry
    area = geom.area
    perim = geom.length

    # minimum rotated rectangle dimensions (approx length/width)
    # This is more stable than bounds-based for rotated logs.
    lengths = []
    widths = []
    for p in geom:
        r = p.minimum_rotated_rectangle
        xs, ys = r.exterior.coords.xy
        # edges lengths (4 edges)
        edges = []
        for i in range(4):
            dx = xs[i+1] - xs[i]
            dy = ys[i+1] - ys[i]
            edges.append((dx*dx + dy*dy) ** 0.5)
        e = sorted(edges, reverse=True)
        L = e[0]  # long edge
        W = e[2]  # short edge (avoid duplicate long edge)
        lengths.append(L)
        widths.append(W)

    lengths = np.array(lengths, dtype=float)
    widths = np.array(widths, dtype=float)

    lw = np.where(widths > 0, lengths / widths, np.nan)
    compact = np.where(perim > 0, 4 * np.pi * area / (perim * perim), np.nan)  # 1=perfect circle
    elong = lw  # treat as elong proxy

    df = pd.DataFrame({
        "area_m2": area.astype(float).values,
        "perimeter_m": perim.astype(float).values,
        "mbr_len_m": lengths,
        "mbr_wid_m": widths,
        "lw_ratio": lw,
        "compactness": compact,
        "elongation": elong,
    })

    # if your pipeline already wrote metrics, prefer those when available
    # (we keep both; but you can choose to override here)
    for col in ["len_m", "wid_m", "mbg_len_m", "mbg_wid_m", "rect_fill", "area", "perim"]:
        if col in gdf.columns:
            df[col] = _safe_num(gdf[col]).values

    return df


def line_metrics(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    if gdf.empty:
        return pd.DataFrame()

    geom = gdf.geometry
    length = geom.length.astype(float)

    df = pd.DataFrame({
        "length_m": length.values
    })

    # prefer existing length field if present
    for col in ["length_m", "len_m", "log_len_m"]:
        if col in gdf.columns:
            df["length_m"] = _safe_num(gdf[col]).values
            break

    return df


# -------------------------
# Stats + frequency tables
# -------------------------
def summary_table(df: pd.DataFrame, layer_name: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame([{
            "layer": layer_name,
            "n": 0
        }])

    out = {"layer": layer_name, "n": int(len(df))}
    for col in df.columns:
        s = _safe_num(df[col])
        if s.notna().sum() == 0:
            continue
        out[f"{col}_min"] = float(np.nanmin(s))
        out[f"{col}_p25"] = float(np.nanpercentile(s, 25))
        out[f"{col}_median"] = float(np.nanmedian(s))
        out[f"{col}_p75"] = float(np.nanpercentile(s, 75))
        out[f"{col}_mean"] = float(np.nanmean(s))
        out[f"{col}_max"] = float(np.nanmax(s))
    return pd.DataFrame([out])


def freq_table(series: pd.Series, bins: int | list[float], label: str) -> pd.DataFrame:
    s = _safe_num(series).dropna()
    if len(s) == 0:
        return pd.DataFrame(columns=["metric", "bin_left", "bin_right", "count", "fraction"])

    counts, edges = np.histogram(s.values, bins=bins)
    frac = counts / counts.sum() if counts.sum() > 0 else counts

    df = pd.DataFrame({
        "metric": label,
        "bin_left": edges[:-1],
        "bin_right": edges[1:],
        "count": counts,
        "fraction": frac
    })
    return df


# -------------------------
# Plotting
# -------------------------
def save_hist(series: pd.Series, title: str, out_png: Path, bins=40, xlabel: str = ""):
    s = _safe_num(series).dropna()
    if len(s) == 0:
        return

    plt.figure()
    plt.hist(s.values, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel if xlabel else title)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_png, dpi=250)
    plt.close()


def save_compare_hists(layer_to_series: dict, title: str, out_png: Path, bins=40, xlabel: str = ""):
    plt.figure()
    any_data = False
    for layer, series in layer_to_series.items():
        s = _safe_num(series).dropna()
        if len(s) == 0:
            continue
        any_data = True
        plt.hist(s.values, bins=bins, histtype="step", linewidth=2, label=layer)

    if not any_data:
        plt.close()
        return

    plt.title(title)
    plt.xlabel(xlabel if xlabel else title)
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=250)
    plt.close()


# -------------------------
# Main
# -------------------------
def run_stats(out_dir: Path, report_dir: Path | None = None, bins: int = 40, compare: bool = False) -> Path:
    out_dir = Path(out_dir)
    report_dir = Path(report_dir) if report_dir else (out_dir / "reports")
    report_dir.mkdir(parents=True, exist_ok=True)

    p_merged = out_dir / "logs_merged.shp"
    p_straight = out_dir / "logs_merged_straightened.shp"
    p_lines = out_dir / "logs_centerlines.shp"

    g_merged = ensure_meters(read_layer(p_merged), "logs_merged")
    g_straight = read_layer(p_straight)
    if not g_straight.empty:
        g_straight = ensure_meters(g_straight, "logs_merged_straightened")
    else:
        # fallback: use merged if straightened doesn't exist
        g_straight = g_merged.copy()

    g_lines = ensure_meters(read_layer(p_lines), "logs_centerlines")

    df_merged = polygon_metrics(g_merged)
    df_straight = polygon_metrics(g_straight)
    df_lines = line_metrics(g_lines)

    # Summary stats
    summ = pd.concat([
        summary_table(df_merged, "logs_merged"),
        summary_table(df_straight, "logs_merged_straightened"),
        summary_table(df_lines, "logs_centerlines"),
    ], ignore_index=True)

    summ.to_csv(report_dir / "summary_stats.csv", index=False)

    # Frequency tables + histograms
    freq_all = []

    # Polygons: choose core metrics to show users
    poly_metrics_to_plot = [
        ("mbr_len_m", "Length (MBR) [m]"),
        ("mbr_wid_m", "Width (MBR) [m]"),
        ("area_m2", "Area [m²]"),
        ("lw_ratio", "L/W ratio"),
        ("compactness", "Compactness (4πA/P²)"),
    ]

    for metric, label in poly_metrics_to_plot:
        if metric in df_merged.columns:
            freq_all.append(freq_table(df_merged[metric], bins, f"logs_merged::{metric}"))
            save_hist(df_merged[metric], f"logs_merged - {label}", report_dir / f"hist_logs_merged_{metric}.png",
                      bins=bins, xlabel=label)

        if metric in df_straight.columns:
            freq_all.append(freq_table(df_straight[metric], bins, f"logs_merged_straightened::{metric}"))
            save_hist(df_straight[metric], f"logs_merged_straightened - {label}",
                      report_dir / f"hist_logs_merged_straightened_{metric}.png",
                      bins=bins, xlabel=label)

        if compare and (metric in df_merged.columns) and (metric in df_straight.columns):
            save_compare_hists(
                {
                    "merged": df_merged[metric],
                    "merged_straightened": df_straight[metric],
                },
                f"Compare - {label}",
                report_dir / f"compare_{metric}.png",
                bins=bins,
                xlabel=label
            )

    # Lines
    if "length_m" in df_lines.columns:
        freq_all.append(freq_table(df_lines["length_m"], bins, "logs_centerlines::length_m"))
        save_hist(df_lines["length_m"], "logs_centerlines - Length [m]",
                  report_dir / "hist_logs_centerlines_length_m.png",
                  bins=bins, xlabel="Length [m]")

        if compare:
            # compare centerline length vs polygon MBR length (merged_straightened is closest)
            if "mbr_len_m" in df_straight.columns:
                save_compare_hists(
                    {
                        "centerlines": df_lines["length_m"],
                        "poly_len_mbr": df_straight["mbr_len_m"],
                    },
                    "Compare - Centerline length vs Polygon MBR length",
                    report_dir / "compare_centerline_vs_polygon_len.png",
                    bins=bins,
                    xlabel="Length [m]"
                )

    if len(freq_all) > 0:
        pd.concat(freq_all, ignore_index=True).to_csv(report_dir / "freq_tables_all_metrics.csv", index=False)

    print("\n✅ Reports written to:", report_dir)
    print("  - summary_stats.csv")
    print("  - freq_tables_all_metrics.csv")
    print("  - hist_*.png (+ compare_*.png if --compare)")
    return report_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True, help="Folder with logs_merged.shp etc.")
    ap.add_argument("--report_dir", default=None, help="Where to write reports (default: out_dir/reports)")
    ap.add_argument("--bins", type=int, default=40, help="Histogram bins")
    ap.add_argument("--compare", action="store_true", help="Also make comparison overlay plots")
    args = ap.parse_args()
    run_stats(Path(args.out_dir), Path(args.report_dir) if args.report_dir else None, args.bins, args.compare)


if __name__ == "__main__":
    main()
