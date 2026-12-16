"""Explore per-site wood-score valleys and export provisional score classes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.shutil import copy as raster_copy
from scipy.ndimage import gaussian_filter1d


def score_histogram(path: Path, bins: int = 512) -> dict:
    """Count all valid native-grid pixels in equal-width bins on [0, 1]."""
    counts = np.zeros(bins, dtype=np.int64)
    with rasterio.open(path) as src:
        for _, window in src.block_windows(1):
            a = src.read(1, window=window, masked=True).compressed()
            a = a[np.isfinite(a)]
            if a.size and (a.min() < 0 or a.max() > 1):
                raise ValueError("Expected scores in [0, 1]")
            indices = np.minimum((a * bins).astype(np.int32), bins - 1)
            counts += np.bincount(indices, minlength=bins)
        return dict(source=str(Path(path).resolve()), bins=bins, range=[0, 1],
                    width=src.width, height=src.height, crs=str(src.crs),
                    valid_pixels=int(counts.sum()), counts=counts.tolist())


def choose_thresholds(counts) -> dict:
    """Find a valley between low and high modes, or flag an Otsu fallback."""
    c = np.asarray(counts, dtype=np.float64)
    if c.ndim != 1 or len(c) < 32 or np.any(c < 0) or c.sum() == 0:
        raise ValueError("Expected a nonempty nonnegative histogram with at least 32 bins")
    n = len(c)
    # Smooth the histogram only. The source raster and its scores remain unchanged.
    s = gaussian_filter1d(c, sigma=n / 128, mode="reflect")
    left = int(np.argmax(s[:n//2]))
    right = int(n//2 + np.argmax(s[n//2:]))
    valley = left + int(np.argmin(s[left:right+1]))
    low_peak, high_peak, floor = float(s[left]), float(s[right]), float(s[valley])
    depth = min(low_peak, high_peak) / max(floor, 1e-12)
    left_mass = float(c[:valley+1].sum() / c.sum())
    right_mass = 1 - left_mass
    clear = (right-left >= n//4 and left < valley < right and depth >= 2
             and min(left_mass, right_mass) >= .001)
    if clear:
        # The contiguous portion of the valley up to 1.5 times its floor
        # defines an exploratory uncertainty band.
        lo = hi = valley
        while lo > left+1 and s[lo-1] <= 1.5 * floor:
            lo -= 1
        while hi < right-1 and s[hi+1] <= 1.5 * floor:
            hi += 1
        lower, upper = lo/n, (hi+1)/n
        center = (valley + .5)/n
        method = "smoothed_histogram_valley"
    else:
        # Otsu is a fallback split, with an explicitly provisional fixed-width band.
        centers = (np.arange(n) + .5)/n
        weight = np.cumsum(c)
        moment = np.cumsum(c * centers)
        other = c.sum() - weight
        valid = (weight > 0) & (other > 0)
        if not valid.any():
            raise ValueError("Cannot split a histogram with only one occupied bin")
        between = np.full(n, -np.inf)
        between[valid] = (moment[-1]*weight[valid] - moment[valid]*c.sum())**2 / (
            weight[valid]*other[valid])
        center = (int(np.argmax(between))+1)/n
        lower, upper = max(0., center-.05), min(1., center+.05)
        method = "otsu_fallback_no_clear_valley"
    return dict(method=method, lower=float(lower), binary=float(center), upper=float(upper),
                low_peak=float((left+.5)/n), high_peak=float((right+.5)/n),
                valley_depth_ratio=float(depth), histogram_sigma_bins=n/128,
                valley_band_floor_multiplier=1.5, clear_valley=bool(clear))


def classify_array(a: np.ndarray, thresholds: dict):
    """Return 0/1/2 score classes and a 0/1 candidate split, with 255 for nodata."""
    valid = np.isfinite(a)
    if np.any((a[valid] < 0) | (a[valid] > 1)):
        raise ValueError("Expected scores in [0, 1]")
    three = np.full(a.shape, 255, dtype="uint8")
    binary = np.full(a.shape, 255, dtype="uint8")
    p = a[valid]
    three[valid] = np.where(p < thresholds["lower"], 0,
                            np.where(p < thresholds["upper"], 1, 2))
    binary[valid] = (p >= thresholds["binary"]).astype("uint8")
    return three, binary


def export_classes(path: Path, output: Path, histogram: dict | None = None) -> dict:
    """Export class rasters and a VRT view of the complete, unchanged source."""
    path, output = Path(path).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    targets = [output / n for n in ("wood_score_classes.tif", "wood_binary_candidate.tif",
                                     "wood_probability_complete.vrt", "classification.json")]
    if any(p.exists() for p in targets):
        raise FileExistsError("Classification outputs already exist")
    hist = histogram if histogram is not None else score_histogram(path)
    if Path(hist["source"]).resolve() != path or sum(hist["counts"]) != hist["valid_pixels"]:
        raise ValueError("Histogram must describe the input raster")
    thresholds = choose_thresholds(hist["counts"])
    counts3 = np.zeros(3, dtype=np.int64)
    counts2 = np.zeros(2, dtype=np.int64)
    with rasterio.open(path) as src:
        if (src.width, src.height) != (hist["width"], hist["height"]):
            raise ValueError("Histogram dimensions do not match raster")
        profile = dict(driver="GTiff", width=src.width, height=src.height, count=1,
                       dtype="uint8", crs=src.crs, transform=src.transform, nodata=255,
                       tiled=True, blockxsize=512, blockysize=512, compress="deflate",
                       BIGTIFF="IF_SAFER")
        with rasterio.open(targets[0], "w", **profile) as three_dst, \
                rasterio.open(targets[1], "w", **profile) as binary_dst:
            three_dst.set_band_description(1, "0 low, 1 medium, 2 high wood score")
            binary_dst.set_band_description(1, "0 lower score, 1 wood candidate")
            three_dst.write_colormap(1, {0: (110, 110, 110, 255), 1: (245, 174, 44, 255),
                                         2: (36, 150, 75, 255)})
            binary_dst.write_colormap(1, {0: (110, 110, 110, 255), 1: (36, 150, 75, 255)})
            for _, window in src.block_windows(1):
                a = src.read(1, window=window, masked=True).astype("float32").filled(np.nan)
                three, binary = classify_array(a, thresholds)
                three_dst.write(three, 1, window=window)
                binary_dst.write(binary, 1, window=window)
                counts3 += np.bincount(three[three != 255], minlength=3)
                counts2 += np.bincount(binary[binary != 255], minlength=2)
        if int(counts3.sum()) != hist["valid_pixels"]:
            raise ValueError("Valid pixel count differs from histogram")
        pixel_area = None
        if src.crs and src.crs.is_projected:
            unit_factor = src.crs.linear_units_factor[1]
            pixel_area = abs(src.transform.a*src.transform.e-src.transform.b*src.transform.d)*unit_factor**2
        raster_copy(src, str(targets[2]), driver="VRT")
    result = dict(source=str(path), complete_view=str(targets[2]), thresholds=thresholds,
                  valid_pixels=int(counts3.sum()), class_counts=counts3.tolist(),
                  binary_counts=counts2.tolist(), pixel_area_m2=pixel_area,
                  class_area_m2=(counts3*pixel_area).tolist() if pixel_area is not None else None,
                  class_codes={"0": "low", "1": "medium", "2": "high", "255": "nodata"},
                  binary_codes={"0": "lower score", "1": "wood candidate", "255": "nodata"},
                  interpretation="Uncalibrated score classes. Independent reference data are needed to confirm wood.")
    targets[3].write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


def fisher_jenks_breaks(counts, groups=4):
    """Find weighted natural breaks on occupied histogram bins."""
    counts = np.asarray(counts, dtype=np.float64)
    occupied = np.flatnonzero(counts)
    if len(occupied) < groups:
        return None
    x = (occupied.astype(np.float64) + .5) / len(counts)
    weights = counts[occupied]
    sw, sx, sx2 = (np.r_[0., np.cumsum(a)] for a in (weights, weights*x, weights*x*x))

    def cost(i, j):
        w, v, v2 = sw[j+1]-sw[i], sx[j+1]-sx[i], sx2[j+1]-sx2[i]
        return np.maximum(0., v2-v*v/w)

    n = len(x)
    dp = np.full((groups+1, n), np.inf)
    prev = np.full((groups+1, n), -1, dtype=np.int32)
    dp[1] = cost(0, np.arange(n))
    for k in range(2, groups+1):
        for end in range(k-1, n):
            starts = np.arange(k-1, end+1)
            options = dp[k-1, starts-1] + cost(starts, end)
            best = int(np.argmin(options))
            dp[k, end], prev[k, end] = options[best], starts[best]
    ends = []
    end = n-1
    for k in range(groups, 1, -1):
        start = int(prev[k, end])
        ends.append(start-1)
        end = start-1
    return [float((occupied[i]+1)/len(counts)) for i in reversed(ends)]


def export_study_classes(path: Path, output: Path) -> dict:
    """Export the study's four Fisher–Jenks groups as three visible wood classes."""
    path, output = Path(path).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    names = ("wood_score_classes.tif", "wood_binary_candidate.tif", "classification.json",
             "wood_probability_complete.vrt")
    targets = [output / name for name in names]
    if any(p.exists() for p in targets):
        raise FileExistsError("Classification outputs already exist")
    hist = score_histogram(path, bins=2048)
    if not hist["valid_pixels"]:
        raise ValueError("No valid wood scores to classify")
    breaks = fisher_jenks_breaks(hist["counts"])
    method = "weighted_fisher_jenks_4" if breaks is not None else "fixed_fallback_fewer_than_4_bins"
    if breaks is None:
        breaks = [.20, .50, .75]
    t0, t1, t2 = breaks
    counts = np.zeros(4, dtype=np.int64)
    with rasterio.open(path) as src:
        profile = dict(driver="GTiff", width=src.width, height=src.height, count=1,
                       dtype="uint8", crs=src.crs, transform=src.transform, nodata=255,
                       tiled=True, blockxsize=512, blockysize=512, compress="deflate",
                       BIGTIFF="IF_SAFER")
        with rasterio.open(targets[0], "w", **profile) as classes, \
                rasterio.open(targets[1], "w", **profile) as binary:
            classes.set_band_description(1, "0 lowest score, 1 low, 2 medium, 3 high; 255 nodata")
            classes.update_tags(method=method, breaks=json.dumps(breaks),
                                note="Class 0 is an unverified background/noise candidate")
            classes.write_colormap(1, {0: (110, 110, 110, 255), 1: (255, 220, 45, 255),
                                       2: (245, 135, 25, 255), 3: (180, 25, 35, 255)})
            binary.set_band_description(1, "0 lowest score, 1 wood-score candidate; 255 nodata")
            for _, window in src.block_windows(1):
                a = src.read(1, window=window, masked=True).astype("float32").filled(np.nan)
                valid = np.isfinite(a)
                c = np.full(a.shape, 255, dtype="uint8")
                b = np.full(a.shape, 255, dtype="uint8")
                p = a[valid]
                c[valid] = np.searchsorted(breaks, p, side="right").astype("uint8")
                b[valid] = (p >= t0).astype("uint8")
                counts += np.bincount(c[valid], minlength=4)
                classes.write(c, 1, window=window)
                binary.write(b, 1, window=window)
        raster_copy(src, str(targets[3]), driver="VRT")
        area = abs(src.transform.a*src.transform.e-src.transform.b*src.transform.d)
        if src.crs and src.crs.is_projected:
            area *= src.crs.linear_units_factor[1]**2
        else:
            area = None
    result = dict(source=str(path), method=method, histogram_bins=2048,
                  thresholds=dict(method=method, lower=t0, binary=t0, middle=t1, upper=t2),
                  class_codes={"0": "lowest score/background or noise candidate", "1": "low",
                               "2": "medium", "3": "high", "255": "nodata"},
                  class_counts=counts.tolist(),
                  class_area_m2=(counts*area).tolist() if area is not None else None,
                  interpretation="Uncalibrated scores. Class 0 is an unverified background/noise candidate.")
    targets[2].write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result
