"""Streaming native-pixel coverage with an optional coarse neighborhood analysis."""
from __future__ import annotations

import math
import numpy as np
import rasterio
from rasterio.enums import Resampling

from .pixel_neighborhoods import neighborhood_summary


def summarize_raster(path, analysis_grid_m=0.25, threshold=0.35, max_gap_m=2.0,
                     max_angle_deg=30.0, max_analysis_cells=4_000_000):
    """Summarize an aligned, north-up wood-score raster in a metre-based CRS.

    Coverage is computed at native resolution. Neighborhood statistics use an
    averaged grid and are exploratory, with no inferred gaps added to coverage.
    """
    if analysis_grid_m <= 0 or not 0 < threshold <= 1 or max_gap_m <= 0 or not 0 < max_angle_deg < 90:
        raise ValueError("Invalid analysis grid, threshold, gap or angle")
    with rasterio.open(path) as src:
        tr = src.transform
        if (not src.crs or not src.crs.is_projected or
                abs(src.crs.linear_units_factor[1] - 1) > 1e-6 or
                abs(tr.b) + abs(tr.d) > 1e-10 or tr.a <= 0 or tr.e >= 0):
            raise ValueError("A north-up projected raster with metre units is required")
        rx, ry = tr.a, -tr.e
        pixel_area = rx * ry
        n = above = 0
        area_counts = {t: 0 for t in (0.35, 0.5, 0.7)}
        total = 0.0
        for _, window in src.block_windows(1):
            block = src.read(1, window=window, masked=True).astype("float64").filled(np.nan)
            values = block[np.isfinite(block)]
            if np.any((values < 0) | (values > 1)):
                raise ValueError("Finite scores must lie in [0, 1]")
            n += values.size
            total += float(values.sum())
            above += int(np.count_nonzero(values >= threshold))
            for t in area_counts:
                area_counts[t] += int(np.count_nonzero(values >= t))
        h = max(1, round(src.height * ry / analysis_grid_m))
        w = max(1, round(src.width * rx / analysis_grid_m))
        if h * w > max_analysis_cells:
            raise ValueError("Neighborhood grid too large. Crop the raster or increase --analysis-grid-m")
        gx, gy = src.width * rx / w, src.height * ry / h
        if abs(gx - gy) > 0.001 * max(gx, gy):
            raise ValueError("Neighborhood analysis requires approximately square cells")
        coarse = src.read(1, out_shape=(h, w), masked=True,
                          resampling=Resampling.average).astype("float32").filled(np.nan)
    local = neighborhood_summary(coarse, (gx + gy) / 2, threshold=threshold,
                                 max_gap_m=max_gap_m, max_angle_deg=max_angle_deg)
    return dict(valid_area_m2=n * pixel_area, score_weighted_area_m2=total * pixel_area,
                threshold=threshold, threshold_area_m2=above * pixel_area,
                area_by_threshold_m2={str(t): count * pixel_area for t, count in area_counts.items()},
                analysis_cell_m=(gx + gy) / 2, neighborhood=local,
                interpretation="Scores are uncalibrated. Links are hypotheses and do not add observed wood area.")


def compare_rasters(named_paths, analysis_grid_m=.25, max_gap_m=2., max_angle_deg=30.):
    """Compare aligned cropped rasters. The first entry is the baseline.

    The selection rule is exploratory and uses no reference annotations.
    All rasters must have the same valid pixels.
    """
    from contextlib import ExitStack
    if len(named_paths) < 2 or len({name for name, _ in named_paths}) != len(named_paths):
        raise ValueError("Supply at least two uniquely named rasters")
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(path)) for _, path in named_paths]
        ref = sources[0]
        key = lambda src: (src.width, src.height, src.transform, src.crs)
        if any(key(src) != key(ref) for src in sources):
            raise ValueError("Rasters must share a grid and CRS")
        for _, window in ref.block_windows(1):
            masks = [np.isfinite(src.read(1, window=window, masked=True).astype(float).filled(np.nan))
                     for src in sources]
            if any(not np.array_equal(mask, masks[0]) for mask in masks[1:]):
                raise ValueError("Rasters must share valid pixels before comparison")
    rows = []
    for name, path in named_paths:
        s = summarize_raster(path, analysis_grid_m=analysis_grid_m, max_gap_m=max_gap_m,
                             max_angle_deg=max_angle_deg)
        a = s["area_by_threshold_m2"]
        rows.append(dict(name=name, **s, threshold_relative_change=(a["0.35"]-a["0.7"])/a["0.35"]
                         if a["0.35"] else None))
    baseline = rows[0]
    base_area = baseline["area_by_threshold_m2"]["0.35"]
    base_support = baseline["neighborhood"]["neighbor_support"]
    for row in rows:
        row["eligible_for_selection"] = bool(base_area > 0 and
            row["area_by_threshold_m2"]["0.35"] >= .5 * base_area and
            row["neighborhood"]["neighbor_support"] >= .9 * base_support)
    eligible = [i for i, row in enumerate(rows) if row["eligible_for_selection"]]
    chosen = min(eligible, key=lambda i: (rows[i]["threshold_relative_change"],
                 -rows[i]["neighborhood"]["neighbor_support"], -i)) if eligible else None
    return dict(baseline=baseline["name"], selected=rows[chosen]["name"] if chosen is not None else None,
                rule="Lowest relative threshold change among models with at least 50% of baseline area "
                     "and 90% of baseline neighbor support. Exploratory, unvalidated.", results=rows)
