"""Remove only very low wood scores and isolated low-score speckles.

All retained scores are copied unchanged. No RGB, smoothing or gap filling is used.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import os

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import maximum_filter, uniform_filter


@dataclass(frozen=True)
class ConservativeRefinement:
    zero_below: float = .03
    support_score: float = .10
    radius_m: float = .12
    min_support_pixels: int = 4

    def validate(self):
        if not (0 <= self.zero_below < self.support_score <= 1 and self.radius_m > 0
                and self.min_support_pixels >= 1):
            raise ValueError("Require 0 <= zero_below < support_score <= 1 and radius_m > 0")


def _radius(config, pixel_size_y, pixel_size_x):
    return (math.ceil(config.radius_m / pixel_size_y), math.ceil(config.radius_m / pixel_size_x))


def refine_array(scores, pixel_size_y, pixel_size_x, config=ConservativeRefinement()):
    """Zero low scores without modifying any score at or above support_score."""
    config.validate()
    p = np.asarray(scores, dtype=np.float32)
    if p.ndim != 2 or min(pixel_size_y, pixel_size_x) <= 0:
        raise ValueError("Expected a 2D raster and positive pixel sizes")
    valid = np.isfinite(p)
    if np.any((p[valid] < 0) | (p[valid] > 1)):
        raise ValueError("Finite scores must lie in [0, 1]")
    ry, rx = _radius(config, pixel_size_y, pixel_size_x)
    anchors = valid & (p >= config.support_score)
    nearby = maximum_filter(anchors.astype(np.uint8), size=(2*ry+1, 2*rx+1), mode="constant", cval=0) > 0
    size = (2*ry+1, 2*rx+1)
    low_support = valid & (p > config.zero_below)
    count = np.rint(uniform_filter(low_support.astype(np.float32), size=size,
                                  mode="constant", cval=0) * (size[0]*size[1]))
    # Keep coherent low-score sections and any low scores near a stronger pixel.
    remove = valid & ((p <= config.zero_below) |
                      ((p < config.support_score) & ~nearby & (count < config.min_support_pixels)))
    result = p.copy()
    result[remove] = 0
    result[~valid] = np.nan
    return result


def refine_raster(probability, output, config=ConservativeRefinement(), report=None):
    """Write a new, tiled GeoTIFF without changing the source raster."""
    config.validate()
    source, output = (Path(p).resolve() for p in (probability, output))
    report = Path(report).resolve() if report else None
    if output.exists() or output == source or (report and (report.exists() or report in (source, output))):
        raise FileExistsError("Output and report must be new paths distinct from the source")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.stem + ".partial.tif")
    if partial.exists():
        raise FileExistsError(partial)
    counts = dict(valid_pixels=0, zeroed_positive_pixels=0, retained_positive_pixels=0,
                  protected_pixels=0, protected_changed=0, changed_to_nonzero=0)
    thresholds = (.03, .1, .35, .5, .7, .8)
    areas = {str(t): [0, 0] for t in thresholds}
    try:
        with rasterio.open(source) as src:
            tr = src.transform
            if (not src.crs or not src.crs.is_projected or abs(src.crs.linear_units_factor[1]-1) > 1e-6
                    or abs(tr.b)+abs(tr.d) > 1e-10 or tr.a <= 0 or tr.e >= 0):
                raise ValueError("A north-up projected raster in metres is required")
            if src.dtypes[0] != "float32":
                raise ValueError("Expected a float32 score raster")
            px, py = tr.a, -tr.e
            ry, rx = _radius(config, py, px)
            profile = dict(driver="GTiff", width=src.width, height=src.height, count=1, dtype="float32",
                           crs=src.crs, transform=tr, nodata=float("nan"), tiled=True,
                           compress="deflate", predictor=3, BIGTIFF="IF_SAFER")
            with rasterio.open(partial, "w", **profile) as dst:
                dst.set_band_description(1, "Conservative wood score")
                for row in range(0, src.height, 512):
                    for col in range(0, src.width, 512):
                        h, w = min(512, src.height-row), min(512, src.width-col)
                        r0, c0 = max(0, row-ry), max(0, col-rx)
                        r1, c1 = min(src.height, row+h+ry), min(src.width, col+w+rx)
                        p = src.read(1, window=Window(c0, r0, c1-c0, r1-r0), masked=True).filled(np.nan)
                        q = refine_array(p, py, px, config)
                        sl = np.s_[row-r0:row-r0+h, col-c0:col-c0+w]
                        p, q = p[sl], q[sl]
                        dst.write(q, 1, window=Window(col, row, w, h))
                        valid = np.isfinite(p)
                        a, b = p[valid], q[valid]
                        protected = a >= config.support_score
                        counts["valid_pixels"] += int(a.size)
                        counts["zeroed_positive_pixels"] += int(np.count_nonzero((a > 0) & (b == 0)))
                        counts["retained_positive_pixels"] += int(np.count_nonzero(b > 0))
                        counts["protected_pixels"] += int(protected.sum())
                        counts["protected_changed"] += int(np.count_nonzero(a[protected] != b[protected]))
                        counts["changed_to_nonzero"] += int(np.count_nonzero((a != b) & (b != 0)))
                        for t in thresholds:
                            areas[str(t)][0] += int(np.count_nonzero(a >= t))
                            areas[str(t)][1] += int(np.count_nonzero(b >= t))
        os.replace(partial, output)
    except Exception:
        if partial.exists():
            partial.unlink()
        raise
    result = dict(source=str(source), output=str(output), config=asdict(config), **counts,
                  pixel_area_m2=px*py, neighborhood_half_width_pixels=[ry, rx],
                  threshold_area_m2={t: [a*px*py, b*px*py] for t,(a,b) in areas.items()},
                  interpretation="Retained scores are unchanged. Zeroed low scores are a heuristic, not verified background.")
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return result
