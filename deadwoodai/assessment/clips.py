"""Prepare reproducible, spatially distinct RGB/score/vector clips for manual review."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import tempfile
from pathlib import Path

import fiona
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, box, mapping
try:
    from .shapefile_io import write_shapefile
except ImportError:
    from shapefile_io import write_shapefile

LEVELS = ("low", "medium", "high")


def level(score):
    """Classify an upper-tail score using the documented fixed thresholds."""
    return "low" if score < 0.20 else "medium" if score < 0.75 else "high"


def _offsets(length, size, stride):
    return range(0, length - size + 1, stride)


def _overlaps(a, b):
    return not (a.col_off + a.width <= b.col_off or b.col_off + b.width <= a.col_off
                or a.row_off + a.height <= b.row_off or b.row_off + b.height <= a.row_off)


def candidates(src, size_m=50.0, stride_m=25.0, overview_m=0.25):
    """Rank candidate windows into within-site thirds using mean overview scores."""
    if (src.crs is None or not src.crs.is_projected
            or not math.isclose(src.crs.linear_units_factor[1], 1.0)
            or src.transform.b or src.transform.d):
        raise ValueError("Scores require a north-up projected metre grid")
    if min(size_m, stride_m, overview_m) <= 0:
        raise ValueError("Size, stride and overview resolution must be positive")
    rx, ry = src.res
    w, h = max(1, round(size_m/rx)), max(1, round(size_m/ry))
    sx, sy = max(1, round(stride_m/rx)), max(1, round(stride_m/ry))
    ow = min(src.width, max(1, math.ceil(src.width*rx/overview_m)))
    oh = min(src.height, max(1, math.ceil(src.height*ry/overview_m)))
    overview = src.read(1, out_shape=(oh, ow), masked=True,
                        resampling=Resampling.average).filled(np.nan)
    scored = []
    for row in _offsets(src.height, h, sy):
        for col in _offsets(src.width, w, sx):
            r0, r1 = int(row*oh/src.height), math.ceil((row+h)*oh/src.height)
            c0, c1 = int(col*ow/src.width), math.ceil((col+w)*ow/src.width)
            values = overview[r0:r1, c0:c1]
            finite = np.isfinite(values)
            if finite.mean() < 0.999:
                continue
            if np.any((values[finite] < 0) | (values[finite] > 1)):
                raise ValueError("Score values must lie in [0, 1]")
            mean = float(values[finite].mean(dtype=np.float64))
            scored.append((Window(col, row, w, h), mean))
    if len(scored) < 3:
        raise ValueError("Fewer than three eligible candidate windows")
    scored.sort(key=lambda item: (item[1], item[0].row_off, item[0].col_off))
    result = {}
    for name, indices in zip(LEVELS, np.array_split(np.arange(len(scored)), 3)):
        result[name] = [scored[int(i)] for i in indices]
    return result


def select_windows(src, groups, seed):
    """Choose a seeded shuffled, non-overlapping set with native coverage checks."""
    if any(not groups[key] for key in LEVELS):
        raise ValueError(f"Missing score strata: { {key: len(groups[key]) for key in LEVELS} }")
    rng = np.random.default_rng(seed)
    choices = {key: [groups[key][int(i)] for i in rng.permutation(len(groups[key]))]
               for key in LEVELS}
    cache = {}

    def valid(win):
        key = (win.col_off, win.row_off)
        if key not in cache:
            a = src.read(1, window=win, masked=True).filled(np.nan)
            cache[key] = float(np.isfinite(a).mean())
        return cache[key] >= 0.999

    def search(i, picked):
        if i == len(LEVELS):
            return picked
        name = LEVELS[i]
        for win, mean in choices[name]:
            if all(not _overlaps(win, other[0]) for other in picked.values()) and valid(win):
                found = search(i+1, {**picked, name: (win, mean, cache[(win.col_off, win.row_off)])})
                if found:
                    return found
        return None

    picked = search(0, {})
    if picked is None:
        raise ValueError("No three non-overlapping, sufficiently covered windows in the requested levels")
    return picked


def _write(path, data, crs, transform, nodata=None, mask=None, description=None):
    if data.ndim == 2:
        data = data[np.newaxis]
    profile = dict(driver="GTiff", height=data.shape[1], width=data.shape[2],
                   count=data.shape[0], dtype=data.dtype, crs=crs, transform=transform,
                   compress="deflate", tiled=True, blockxsize=256, blockysize=256,
                   BIGTIFF="IF_SAFER")
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(data)
            if mask is not None:
                dst.write_mask(mask.astype("uint8") * 255)
            if description:
                dst.set_band_description(1, description)


def _polygon_parts(geom):
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if hasattr(geom, "geoms"):
        return [p for g in geom.geoms for p in _polygon_parts(g)]
    return []


def clip_polygons(source, bounds, crs, output):
    """Clip polygon features to the exact raster window and preserve source attributes."""
    if source is None:
        return
    output = Path(output)
    if output.suffix.lower() == ".shp":
        with tempfile.TemporaryDirectory() as tmp:
            intermediate = Path(tmp) / "polygons.gpkg"
            clip_polygons(source, bounds, crs, intermediate)
            write_shapefile(intermediate, output)
        return
    with fiona.open(source) as src:
        if not src.crs:
            raise ValueError(f"Missing vector CRS: {source}")
        src_crs = src.crs
    from pyproj import CRS
    if CRS.from_user_input(src_crs) == CRS.from_user_input(crs):
        bbox = bounds
    else:
        bbox = transform_bounds(crs, src_crs, *bounds, densify_pts=21)
    frame = gpd.read_file(source, bbox=bbox).to_crs(crs)
    area = box(*bounds)
    records = []
    for _, row in frame.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        if not geom.is_valid:
            from shapely.validation import make_valid
            geom = make_valid(geom)
        parts = _polygon_parts(geom.intersection(area))
        if parts:
            attrs = row.drop(labels=[frame.geometry.name]).to_dict()
            attrs["geometry"] = MultiPolygon(parts)
            records.append(attrs)
    if records:
        gpd.GeoDataFrame(records, geometry="geometry", crs=crs).to_file(
            output, layer="polygons", driver="GPKG", index=False)
    else:
        schema = {"geometry": "MultiPolygon", "properties": {"clip_id": "int"}}
        with fiona.open(output, "w", driver="GPKG", layer="polygons",
                        crs_wkt=crs.to_wkt(), schema=schema):
            pass


def _line_parts(geom):
    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom] if geom.length > 0 else []
    if hasattr(geom, "geoms"):
        return [part for item in geom.geoms for part in _line_parts(item)]
    return []


def clip_lines(source, bounds, crs, output):
    """Clip centerlines to the raster window and preserve source attributes."""
    output = Path(output)
    if output.suffix.lower() == ".shp":
        with tempfile.TemporaryDirectory() as tmp:
            intermediate = Path(tmp) / "lines.gpkg"
            clip_lines(source, bounds, crs, intermediate)
            write_shapefile(intermediate, output)
        return
    with fiona.open(source) as src:
        if not src.crs:
            raise ValueError(f"Missing vector CRS: {source}")
        src_crs = src.crs
    from pyproj import CRS
    bbox = bounds if CRS.from_user_input(src_crs) == CRS.from_user_input(crs) else transform_bounds(
        crs, src_crs, *bounds, densify_pts=21)
    frame = gpd.read_file(source, bbox=bbox).to_crs(crs)
    area, records = box(*bounds), []
    for _, row in frame.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        parts = _line_parts(geom.intersection(area))
        if parts:
            attrs = row.drop(labels=[frame.geometry.name]).to_dict()
            attrs["geometry"] = MultiLineString(parts)
            records.append(attrs)
    if records:
        gpd.GeoDataFrame(records, geometry="geometry", crs=crs).to_file(
            output, layer="lines", driver="GPKG", index=False)
    else:
        with fiona.open(output, "w", driver="GPKG", layer="lines",
                        crs_wkt=crs.to_wkt(),
                        schema={"geometry": "MultiLineString", "properties": {"clip_id": "int"}}):
            pass


def clip_raster(source, score, win, valid, output):
    """Copy a categorical stage raster on the exact score grid."""
    with rasterio.open(source) as src:
        if (src.shape, src.transform, src.crs) != (score.shape, score.transform, score.crs):
            raise ValueError(f"Stage raster is not on the score grid: {source}")
        if src.count != 1:
            raise ValueError(f"Expected a single-band stage raster: {source}")
        data = src.read(1, window=win)
        mask = valid & (src.read_masks(1, window=win) > 0)
        _write(output, data, score.crs, score.window_transform(win), nodata=src.nodata, mask=mask)


POLYGON_STAGES = (
    ("sam", "sam_polygons.shp"), ("unet", "unet_polygons.shp"),
    ("unet_raw", "unet_raw_t035.shp"), ("sam_candidates", "sam_candidates.shp"),
    ("sam_selected", "sam_selected_parts.shp"), ("sam_straightened", "sam_straightened.shp"),
    ("unet_straightened", "unet_straightened.shp"), ("unet_raw020", "unet_raw_t020.shp"),
)
LINE_STAGES = (("sam_centerlines", "sam_centerlines.shp"),
               ("unet_centerlines", "unet_centerlines.shp"))
RASTER_STAGES = (("classes", "unet_classes_jenks.tif"),
                 ("mask020", "unet_mask_t020.tif"), ("mask035", "unet_mask_t035.tif"))


def prepare(manifest, output, *, size_m=50.0, stride_m=25.0, seed=20261216):
    manifest = Path(manifest).resolve()
    spec = json.loads(manifest.read_text(encoding="utf-8-sig"))
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, site in enumerate(spec["sites"]):
        name = site["site"]
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
            raise ValueError("Site names may contain only letters, numbers, hyphens and underscores")
        path = lambda key: (manifest.parent / Path(site[key])).resolve()
        with rasterio.Env(GDAL_CACHEMAX=256 * 1024**2), rasterio.open(path("score")) as score, rasterio.open(path("rgb")) as rgb:
            if (score.shape, score.transform, score.crs) != (rgb.shape, rgb.transform, rgb.crs):
                raise ValueError(f"{name}: RGB and score grids must match exactly")
            if rgb.count < 3 or any(t != "uint8" for t in rgb.dtypes[:3]):
                raise ValueError(f"{name}: expected three uint8 RGB bands")
            groups = candidates(score, size_m, stride_m)
            picked = select_windows(score, groups, seed+index)
            for stratum in LEVELS:
                win, mean, coverage = picked[stratum]
                dest = output/name/stratum
                dest.mkdir(parents=True, exist_ok=False)
                transform = score.window_transform(win)
                bounds = rasterio.windows.bounds(win, score.transform)
                values = score.read(1, window=win, masked=True).filled(np.nan).astype("float32")
                valid = np.isfinite(values)
                image = rgb.read([1, 2, 3], window=win)
                _write(dest/"rgb.tif", image, score.crs, transform, mask=valid,
                       description="Red")
                _write(dest/"wood_score.tif", values, score.crs, transform, nodata=np.nan,
                       description="Uncalibrated U-Net wood score")
                classes = np.full(values.shape, 255, dtype="uint8")
                classes[valid & (values < .20)] = 0
                classes[valid & (values >= .20) & (values < .75)] = 1
                classes[valid & (values >= .75)] = 2
                _write(dest/"score_levels.tif", classes, score.crs, transform, nodata=255,
                       description="0 low, 1 medium, 2 high")
                for key, filename in POLYGON_STAGES:
                    if key in site:
                        clip_polygons(path(key), bounds, score.crs, dest/filename)
                for key, filename in LINE_STAGES:
                    if key in site:
                        clip_lines(path(key), bounds, score.crs, dest/filename)
                for key, filename in RASTER_STAGES:
                    if key in site:
                        clip_raster(path(key), score, win, valid, dest/filename)
                if "class_report" in site:
                    shutil.copyfile(path("class_report"), dest/"unet_classes_jenks.json")
                row = dict(site=name, region=stratum, seed=seed+index, overview_mean_score=mean,
                           native_valid_fraction=coverage, candidate_count=len(groups[stratum]),
                           width_m=win.width*score.res[0], height_m=win.height*score.res[1],
                           left=bounds[0], bottom=bounds[1], right=bounds[2], top=bounds[3],
                           crs=str(score.crs), col=int(win.col_off), row=int(win.row_off),
                           width_px=int(win.width), height_px=int(win.height))
                rows.append(row)
                (dest/"metadata.json").write_text(json.dumps(row, indent=2)+"\n", encoding="utf-8")
        print(f"Prepared {name}", flush=True)
    if rows:
        with (output/"clip_index.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output/"selection_method.json").write_text(json.dumps(dict(
        size_m=size_m, stride_m=stride_m, overview_m=.25, seed=seed,
        pixel_display_thresholds=[.20, .75], coverage_minimum=.999,
        selection="Seeded shuffled candidate windows, one per level, no overlap within a site.",
        stratum="Within-site thirds ranked by mean score on an approximately 0.25 m average-resampled overview; ties ordered by row and column.",
        note="The clips are score-stratified illustrations for manual assessment, not an unbiased site-wide accuracy sample."
    ), indent=2)+"\n", encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size-m", type=float, default=50)
    parser.add_argument("--stride-m", type=float, default=25)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()
    prepare(args.manifest, args.output, size_m=args.size_m, stride_m=args.stride_m, seed=args.seed)


if __name__ == "__main__":
    main()

