"""Prepare the three study pseudo-label schemes from selected SAM polygons."""
from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.errors import WindowError
from rasterio.features import geometry_mask, geometry_window, shapes
from rasterio.windows import Window
from scipy import ndimage as ndi
from shapely.geometry import LineString, box, mapping, shape
from shapely.ops import unary_union
from skimage.morphology import medial_axis

from .labels import rgb_bands
from .refinement import FEATURES, RULES, medial_path, rgb_features, shape_metrics, shape_pass

SCHEMES = ("rgb_distribution_refined", "initial", "strict_shape_pass")
LABEL_FILES = {
    "initial": "base_train.tif",
    "rgb_distribution_refined": "labels_train.tif",
    "strict_shape_pass": "labels_shape_pass_train.tif",
}


def merge_selected(frame, pixel_size):
    """Merge overlapping polygons and shared edges, leaving point contacts separate."""
    frame = frame.reset_index(drop=True)
    parent = list(range(len(frame)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = frame.sindex.query(frame.geometry, predicate="intersects")
    merged_pairs = 0
    for a, b in pairs.T:
        if a >= b:
            continue
        intersection = frame.geometry.iloc[a].intersection(frame.geometry.iloc[b])
        if intersection.area > 1e-10 or intersection.length >= pixel_size * .25:
            parent[root(int(b))] = root(int(a))
            merged_pairs += 1
    groups = {}
    for i in range(len(frame)):
        groups.setdefault(root(i), []).append(i)
    rows = []
    for index, members in enumerate(sorted(groups.values(), key=min), 1):
        geom = unary_union([frame.geometry.iloc[i] for i in members])
        rows.append(dict(shape_id=index, source_n=len(members), geometry=geom))
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=frame.crs), merged_pairs


def grow_initial(rgb, inside):
    """Grow connected RGB-similar pixels from the polygon's medial axis."""
    seed = ndi.binary_dilation(medial_axis(inside, rng=np.random.default_rng(42)),
                               structure=np.ones((3, 3), bool)) & inside
    if not seed.any():
        return seed
    # The study used chromaticity, brightness, ExG and NGBDI for initial growth.
    features = rgb_features(rgb)[..., [3, 4, 8, 5, 7]]
    sample = features[seed]
    median = np.median(sample, axis=0)
    scale = np.maximum(np.median(np.abs(sample-median), axis=0)*1.4826,
                       np.array([.025, .025, .10, .06, .06], dtype="float32"))
    distance = np.sqrt(np.mean(((features-median)/scale)**2, axis=-1))
    allowed = (distance <= 2.5) & inside
    components, _ = ndi.label(allowed, structure=np.ones((3, 3), bool))
    touching = np.unique(components[seed & allowed])
    touching = touching[touching != 0]
    return ((np.isin(components, touching) & allowed) | seed) & inside


def prepare_initial(image_path, selected_path, output_dir, *, background_ring_m=.4,
                    boundary_guard_m=.03):
    """Generate screened sections, centerlines and initial full/train labels."""
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {out}")
    if not 0 <= boundary_guard_m <= background_ring_m or background_ring_m <= 0:
        raise ValueError("Use 0 <= boundary guard <= positive background ring")
    selected = gpd.read_file(selected_path)
    selected = selected[selected.geometry.notna() & ~selected.geometry.is_empty].copy()
    selected = selected[selected.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    if selected.empty or selected.crs is None:
        raise ValueError("Selected SAM polygons with a CRS are required")
    with rasterio.open(image_path) as src:
        tr = src.transform
        if (not src.crs or not src.crs.is_projected
                or abs(src.crs.linear_units_factor[1]-1) > 1e-6
                or tr.b or tr.d or tr.a <= 0 or tr.e >= 0
                or abs(tr.a+tr.e)/tr.a > 1e-3):
            raise ValueError("Use a north-up square-pixel projected grid in metres")
        bands = rgb_bands(src)
        if any(src.dtypes[b-1] != "uint8" for b in bands):
            raise ValueError("Study label preparation requires uint8 RGB bands")
        selected = selected.to_crs(src.crs)
        merged, pair_count = merge_selected(selected, tr.a)
        out.mkdir(parents=True, exist_ok=True)
        merged.to_file(out/"merged_sam.gpkg", layer="merged_sam", index=False)
        interior = box(*src.bounds).buffer(-.5)
        extent = Window(0, 0, src.width, src.height)
        sections, lines = [], []
        boundary_count = grown_count = 0
        for i, row in enumerate(merged.itertuples()):
            if not interior.covers(row.geometry):
                boundary_count += 1
                continue
            try:
                win = geometry_window(src, [mapping(row.geometry)], pad_x=2, pad_y=2).intersection(extent)
            except WindowError:
                continue
            wt = src.window_transform(win)
            size = (int(win.height), int(win.width))
            inside = geometry_mask([mapping(row.geometry)], size, wt, invert=True)
            if not inside.any():
                continue
            valid = np.all(src.read_masks(bands, window=win) > 0, axis=0)
            grown = grow_initial(src.read(bands, window=win), inside & valid)
            for obj, value in shapes(grown.astype("uint8"), mask=grown, transform=wt, connectivity=4):
                if value != 1:
                    continue
                geom = shape(obj)
                if geom.is_empty or geom.area <= 0:
                    continue
                grown_count += 1
                piece = geometry_mask([obj], size, wt, invert=True)
                path, coverage = medial_path(piece)
                xy = [wt * (float(c)+.5, float(r)+.5) for r, c in path]
                if len(xy) < 2:
                    continue
                line = LineString(xy)
                metrics = shape_metrics(geom, line.length, coverage)
                if not shape_pass(metrics):
                    continue
                sid = len(sections)+1
                sections.append(dict(section_id=sid, source_id=i+1, **metrics, geometry=geom))
                lines.append(dict(section_id=sid, geometry=line))
        if not sections:
            raise ValueError("No SAM sections passed the study geometry screen")
        sections = gpd.GeoDataFrame(sections, geometry="geometry", crs=src.crs)
        lines = gpd.GeoDataFrame(lines, geometry="geometry", crs=src.crs)
        sections.to_file(out/"retained_sections.gpkg", layer="retained_sections", index=False)
        lines.to_file(out/"retained_centerlines.gpkg", layer="retained_centerlines", index=False)

        # Rasterize in blocks with a halo. Nearby background is provisional.
        pad = max(1, math.ceil(background_ring_m/tr.a))
        guard = max(1, math.ceil(boundary_guard_m/tr.a))
        split = int(src.width*.8)
        profile = dict(driver="GTiff", width=src.width, height=src.height, count=1,
                       dtype="uint8", crs=src.crs, transform=tr, nodata=255, tiled=True,
                       blockxsize=256, blockysize=256, compress="deflate", BIGTIFF="IF_SAFER")
        counts = np.zeros(3, dtype=np.int64)
        source_index, section_index = selected.sindex, sections.sindex
        with rasterio.open(out/"base_full.tif", "w", **profile) as full, \
                rasterio.open(out/"base_train.tif", "w", **profile) as train:
            for _, win in full.block_windows(1):
                x, y, w, h = map(int, (win.col_off, win.row_off, win.width, win.height))
                x0, y0 = max(0, x-pad), max(0, y-pad)
                x1, y1 = min(src.width, x+w+pad), min(src.height, y+h+pad)
                halo = Window(x0, y0, x1-x0, y1-y0)
                ht = src.window_transform(halo)
                bounds = rasterio.windows.bounds(halo, tr)
                size = (y1-y0, x1-x0)
                def mask_for(frame, index):
                    ids = index.query(box(*bounds), predicate="intersects")
                    return (geometry_mask([mapping(g) for g in frame.geometry.iloc[ids]], size, ht,
                                          invert=True) if len(ids) else np.zeros(size, bool))
                source_mask = mask_for(selected, source_index)
                positives = mask_for(sections, section_index)
                a = np.full(size, 255, dtype="uint8")
                if source_mask.any():
                    dist = ndi.distance_transform_edt(~source_mask)
                    a[(dist >= guard) & (dist <= pad)] = 0
                a[positives] = 1
                a[~np.all(src.read_masks(bands, window=halo) > 0, axis=0)] = 255
                a = a[y-y0:y-y0+h, x-x0:x-x0+w].copy()
                full.write(a, 1, window=win)
                a[:, max(0, split-x):] = 255
                train.write(a, 1, window=win)
                counts += [np.count_nonzero(a == v) for v in (0, 1, 255)]
        if not counts[0] or not counts[1]:
            raise ValueError("Initial training labels need both background and wood before the holdout")
        report = dict(source=str(selected_path), source_polygons=len(selected),
                      merged_shapes=len(merged), merged_pairs=pair_count,
                      boundary_excluded=boundary_count, grown_parts=grown_count,
                      retained_sections=len(sections), training_counts=dict(zip(("0", "1", "255"),
                      map(int, counts))), geometry_rules=RULES, background_ring_m=background_ring_m,
                      boundary_guard_m=boundary_guard_m, holdout="eastern 20% of image width",
                      initial_growth="robust RGB/index distance <= 2.5")
        (out/"preparation.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return report
