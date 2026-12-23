"""Select and export log-density-stratified review plots from existing products.

Counts are mapped candidate centroids, not independently verified log counts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window, bounds as window_bounds
from scipy.spatial import cKDTree

from .clips import _write, clip_lines, clip_polygons

LEVELS = ("low", "medium", "high")


def aligned_extent(score, sam):
    if score.crs is None or not score.crs.is_projected:
        raise ValueError("A projected metre score grid is required")
    if not math.isclose(score.crs.linear_units_factor[1], 1.0):
        raise ValueError("A projected metre score grid is required")
    if score.crs != sam.crs or not np.allclose(score.res, sam.res):
        raise ValueError("SAM input and score grids must share CRS and resolution")
    if any(
        abs(v) > 1e-10
        for v in (score.transform.b, score.transform.d, sam.transform.b, sam.transform.d)
    ):
        raise ValueError("North-up grids are required")
    col, row = (~score.transform) * (sam.transform.c, sam.transform.f)
    if max(abs(col - round(col)), abs(row - round(row))) > 0.01:
        raise ValueError("SAM input must align with the score grid")
    col, row = round(col), round(row)
    extent = Window(col, row, sam.width, sam.height).intersection(
        Window(0, 0, score.width, score.height)
    )
    return extent, col, row


def sam_window(win, col, row):
    return Window(win.col_off - col, win.row_off - row, win.width, win.height)


def coverage(score, sam, win, col, row):
    values = score.read(1, window=win, masked=True)
    image = sam.read([1, 2, 3], window=sam_window(win, col, row), masked=True)
    valid = (
        ~np.ma.getmaskarray(values)
        & np.isfinite(np.ma.filled(values, np.nan))
        & ~np.ma.getmaskarray(image).any(axis=0)
        & np.any(np.ma.filled(image, 0) > 0, axis=0)
    )
    return float(valid.mean())


def candidate_groups(score, sam, logs, size=50.0, stride=25.0, seed=0):
    """Rank grid windows by centroid count, breaking ties by mapped area and seed."""
    if min(size, stride) <= 0:
        raise ValueError("Size and stride must be positive")
    extent, sc, sr = aligned_extent(score, sam)
    if logs.crs != score.crs:
        logs = logs.to_crs(score.crs)
    logs = logs.loc[logs.geometry.notna() & ~logs.geometry.is_empty].copy()
    centers = logs.geometry.centroid
    areas = logs.geometry.area.to_numpy()
    if len(centers):
        xy = np.array([(~score.transform) * (p.x, p.y) for p in centers])
    else:
        xy = np.empty((0, 2))
    rx, ry = score.res
    w, h = max(1, round(size / rx)), max(1, round(size / ry))
    dx, dy = max(1, round(stride / rx)), max(1, round(stride / ry))
    # An overview screens coverage cheaply. Selected plots are checked at native resolution.
    oh = max(1, math.ceil(extent.height * ry / 2.0))
    ow = max(1, math.ceil(extent.width * rx / 2.0))
    overview = score.read(
        1, window=extent, out_shape=(oh, ow), masked=True, resampling=Resampling.nearest
    )
    image = sam.read(
        [1, 2, 3],
        window=sam_window(extent, sc, sr),
        out_shape=(3, oh, ow),
        masked=True,
        resampling=Resampling.nearest,
    )
    valid = (
        ~np.ma.getmaskarray(overview)
        & np.isfinite(np.ma.filled(overview, np.nan))
        & ~np.ma.getmaskarray(image).any(axis=0)
        & np.any(np.ma.filled(image, 0) > 0, axis=0)
    )
    integral = np.pad(valid.astype("int64"), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    windows = []
    for r in range(int(extent.row_off), int(extent.row_off + extent.height) - h + 1, dy):
        r0 = max(0, math.floor((r - extent.row_off) * oh / extent.height))
        r1 = min(oh, math.ceil((r + h - extent.row_off) * oh / extent.height))
        for c in range(int(extent.col_off), int(extent.col_off + extent.width) - w + 1, dx):
            c0 = max(0, math.floor((c - extent.col_off) * ow / extent.width))
            c1 = min(ow, math.ceil((c + w - extent.col_off) * ow / extent.width))
            n = integral[r1, c1] - integral[r0, c1] - integral[r1, c0] + integral[r0, c0]
            if n >= 0.98 * (r1 - r0) * (c1 - c0):
                windows.append((c, r))
    if len(windows) < 3:
        raise ValueError("Fewer than three coverage-screened windows")
    if len(xy):
        tree = cKDTree(xy / np.array([w, h]))
        hits = tree.query_ball_point(
            (np.array(windows) + np.array([w / 2, h / 2])) / np.array([w, h]), r=0.5, p=np.inf
        )
    else:
        hits = [[] for _ in windows]
    rng = np.random.default_rng(seed)
    ranked = [
        (Window(c, r, w, h), len(hit), float(areas[hit].sum()), float(rng.random()))
        for (c, r), hit in zip(windows, hits)
    ]
    ranked.sort(key=lambda x: (x[1], x[2], x[3]))
    # Divide distinct counts so a large collection of zero-count windows cannot
    # be labelled both low and medium. Sites with fewer than three distinct
    # counts cannot support three distinct density strata.
    counts = sorted({item[1] for item in ranked})
    if len(counts) < 3:
        raise ValueError("Fewer than three distinct candidate counts")
    groups = {}
    for level, group in zip(LEVELS, np.array_split(counts, 3)):
        allowed = set(group)
        groups[level] = [item for item in ranked if item[1] in allowed]
    return groups, sc, sr


def overlaps(a, b):
    return (
        a.col_off < b.col_off + b.width
        and b.col_off < a.col_off + a.width
        and a.row_off < b.row_off + b.height
        and b.row_off < a.row_off + a.height
    )


def select_plots(score, sam, groups, sc, sr, seed, minimum=0.99):
    rng = np.random.default_rng(seed)
    choices = {k: [groups[k][int(i)] for i in rng.permutation(len(groups[k]))] for k in LEVELS}
    cache = {}

    def search(i, selected):
        if i == len(LEVELS):
            return selected
        level = LEVELS[i]
        for win, count, area, _ in choices[level]:
            if any(overlaps(win, item[0]) for item in selected.values()):
                continue
            key = (win.col_off, win.row_off)
            if key not in cache:
                cache[key] = coverage(score, sam, win, sc, sr)
            if cache[key] < minimum:
                continue
            found = search(i + 1, {**selected, level: (win, count, area, cache[key])})
            if found is not None:
                return found
        return None

    result = search(0, {})
    if result is None:
        raise ValueError("No three nonoverlapping plots meet native coverage requirements")
    return result


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_site(site, output, seed):
    """Export one site's three plots; source files are never changed."""
    name = site["site"]
    dest = output / name
    if dest.exists():
        raise FileExistsError(dest)
    logs = gpd.read_file(site["combined_logs"])
    with (
        rasterio.open(site["score"]) as score,
        rasterio.open(site["sam_input"]) as sam,
        rasterio.open(site["rgb"]) as rgb,
        rasterio.open(site["classes"]) as classes,
    ):
        for raster in (rgb, classes):
            if (raster.crs, raster.transform, raster.shape) != (
                score.crs,
                score.transform,
                score.shape,
            ):
                raise ValueError(f"{name}: RGB, score and class grids must match")
        groups, sc, sr = candidate_groups(score, sam, logs, seed=seed)
        selected = select_plots(score, sam, groups, sc, sr, seed)
        rows = []
        for level in LEVELS:
            win, count, area, fraction = selected[level]
            folder = dest / level
            folder.mkdir(parents=True, exist_ok=False)
            transform = score.window_transform(win)
            bounds = window_bounds(win, score.transform)
            data = score.read(1, window=win, masked=True)
            valid = ~np.ma.getmaskarray(data) & np.isfinite(np.ma.filled(data, np.nan))
            _write(
                folder / "rgb.tif",
                rgb.read([1, 2, 3], window=win),
                score.crs,
                transform,
                mask=valid,
            )
            _write(
                folder / "wood_score.tif",
                np.ma.filled(data, np.nan).astype("float32"),
                score.crs,
                transform,
                nodata=np.nan,
                description="Uncalibrated U-Net wood score",
            )
            cls = classes.read(1, window=win)
            _write(
                folder / "wood_probability_classes_jenks.tif",
                cls,
                score.crs,
                transform,
                nodata=classes.nodata,
                description="Site-specific Jenks score classes",
            )
            with rasterio.open(folder / "wood_probability_classes_jenks.tif", "r+") as class_dst:
                class_dst.update_tags(
                    classification="Site-specific Fisher–Jenks score classes",
                    codes="0=omitted lowest group/nodata; 1=low; 2=medium; 3=high",
                )
                try:
                    class_dst.write_colormap(1, classes.colormap(1))
                except ValueError:
                    pass
            for key, filename in (
                ("sam_logs", "sam_logs.shp"),
                ("unet_logs", "logs_Unet.shp"),
                ("pools", "deadwood_pools_UNet.shp"),
                ("combined_logs", "combined_logs.shp"),
            ):
                clip_polygons(site[key], bounds, score.crs, folder / filename)
            for key, filename in (
                ("sam_lines", "sam_centerlines.shp"),
                ("unet_lines", "logs_Unet_centerlines.shp"),
                ("combined_lines", "combined_centerlines.shp"),
            ):
                clip_lines(site[key], bounds, score.crs, folder / filename)
            hectares = win.width * win.height * abs(transform.a * transform.e) / 10000
            row = dict(
                site=name,
                region=level,
                seed=seed,
                candidate_count=count,
                candidate_density_per_ha=count / hectares,
                centroid_area_m2=area,
                common_valid_fraction=fraction,
                plot_area_ha=hectares,
                folder=f"{name}/{level}",
            )
            meta = dict(
                **row,
                bounds=list(bounds),
                crs=str(score.crs),
                score_window=[int(win.col_off), int(win.row_off), int(win.width), int(win.height)],
                selection="Thirds of distinct within-site combined SAM–U-Net candidate centroid counts. "
                "Seeded selection among eligible windows; native coverage ≥99%.",
                note="Candidate density is a sampling proxy. Review clipped objects against RGB.",
            )
            (folder / "metadata.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            rows.append(row)
        if site.get("class_report"):
            report = json.loads(Path(site["class_report"]).read_text(encoding="utf-8-sig"))
            public_report = {
                key: report[key]
                for key in (
                    "method",
                    "histogram_bins",
                    "natural_break_thresholds",
                    "thresholds",
                    "class_codes",
                    "classes",
                    "valid_pixel_count",
                    "pixel_area_m2",
                )
                if key in report
            }
            public_report["raster_nodata"] = classes.nodata
            (dest / "class_breaks.json").write_text(
                json.dumps(public_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="JSON object with a sites list")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--resume", action="store_true", help="Reuse completed site folders")
    args = parser.parse_args()
    spec = json.loads(args.config.read_text(encoding="utf-8-sig"))["sites"]
    path_keys = (
        "rgb",
        "score",
        "classes",
        "sam_input",
        "sam_logs",
        "sam_lines",
        "unet_logs",
        "unet_lines",
        "pools",
        "combined_logs",
        "combined_lines",
        "class_report",
    )
    for site in spec:
        if Path(site["site"]).name != site["site"] or site["site"] in (".", ".."):
            raise ValueError("Site names must be single folder names")
        for key in path_keys:
            if site.get(key):
                site[key] = str((args.config.resolve().parent / site[key]).resolve())
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError("Output directory must be empty")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, site in enumerate(spec):
        folder = args.output / site["site"]
        if args.resume and folder.exists():
            for level in LEVELS:
                metadata = folder / level / "metadata.json"
                if not metadata.exists():
                    raise RuntimeError(f"Incomplete site; inspect {folder} before resuming")
                info = json.loads(metadata.read_text(encoding="utf-8"))
                if info["seed"] != args.seed + i:
                    raise ValueError(f"Seed differs for {folder}")
                rows.append(
                    {
                        k: info[k]
                        for k in (
                            "site",
                            "region",
                            "seed",
                            "candidate_count",
                            "candidate_density_per_ha",
                            "centroid_area_m2",
                            "common_valid_fraction",
                            "plot_area_ha",
                            "folder",
                        )
                    }
                )
            print("Reused", site["site"], flush=True)
            continue
        rows.extend(run_site(site, args.output, args.seed + i))
        print("Prepared", site["site"], flush=True)
    write_csv(args.output / "index.csv", rows)
    write_csv(
        args.output / "object_review.csv",
        [
            dict(
                site=r["site"],
                region=r["region"],
                reference_visible_fallen_stems="",
                sam_tp="",
                sam_fp="",
                sam_fn="",
                unet_tp="",
                unet_fp="",
                unet_fn="",
                notes="",
            )
            for r in rows
        ],
    )


if __name__ == "__main__":
    main()
