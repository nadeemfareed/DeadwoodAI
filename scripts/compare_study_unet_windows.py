"""Compare three existing U-Net maps on matched 250 m windows.

Selection uses all three maps and favors areas with visible predicted wood.
It is exploratory and cannot establish accuracy or necessity of refinement.
No scores are altered. Fragment links are diagnostic hypotheses only.
"""
from pathlib import Path
from contextlib import ExitStack
import argparse
import csv
import json
import math
import shutil
import sys

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from scipy.ndimage import uniform_filter

ROOT = OUT = PILOT = None
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deadwoodai.assessment.pixel_neighborhoods import neighborhood_summary

SITES = ("Lubrecht_RGB", "Sycan_Grass", "TH_A", "5cd", "6b3")
FOLDERS = {
    "section": "07_section_refinement_blended_20261214",
    "distribution": "12_distribution_unet_full_20261214",
    "strict": "11_strict_shape_unet_20261214",
}
MODELS = tuple(FOLDERS)


def paths(site):
    return {m: ROOT / folder / site / "wood_probability_blended.tif"
            for m, folder in FOLDERS.items()}


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def grid_key(src):
    return src.width, src.height, src.transform, src.crs


def integral(a):
    return np.pad(np.cumsum(np.cumsum(a, axis=0, dtype=np.float64), axis=1),
                  ((1, 0), (1, 0)))


def rect_sum(ii, r0, c0, r1, c1):
    return ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]


def positions(n, size, step):
    if size >= n:
        return [0]
    a = list(range(0, n - size + 1, step))
    if a[-1] != n - size:
        a.append(n - size)
    return a


def select_window(sources):
    ref = sources[0]
    if any(grid_key(s) != grid_key(ref) for s in sources):
        raise ValueError("Model grids differ")
    if not ref.crs or not ref.crs.is_projected or abs(ref.crs.linear_units_factor[1] - 1) > 1e-6:
        raise ValueError("A projected CRS in metres is required")
    rx, ry = abs(ref.transform.a), abs(ref.transform.e)
    if abs(ref.transform.b) + abs(ref.transform.d) > 1e-10:
        raise ValueError("Rotated grids are unsupported")
    # Preview only. Averaged cells are used solely for window selection.
    width = max(1, math.ceil(ref.width * rx))
    height = max(1, math.ceil(ref.height * ry))
    previews = [s.read(1, out_shape=(height, width), resampling=Resampling.average)
                for s in sources]
    valid = np.logical_and.reduce([np.isfinite(a) for a in previews])
    consensus = np.where(valid, sum(np.nan_to_num(a, nan=0) for a in previews) / len(previews), 0)
    # Prefer areas with a spatially supported prediction, across all models.
    supported = consensus * np.minimum(1, uniform_filter(consensus, size=3) / 0.05)
    iv, iw = integral(valid), integral(supported)
    win_h, win_w = min(250, height), min(250, width)
    candidates = []
    for r in positions(height, win_h, 25):
        for c in positions(width, win_w, 25):
            n = rect_sum(iv, r, c, r + win_h, c + win_w)
            w = rect_sum(iw, r, c, r + win_h, c + win_w)
            candidates.append((n, w, r, c))
    max_valid = max(v[0] for v in candidates)
    if max_valid <= 0:
        raise ValueError("No common valid predictions")
    eligible = [v for v in candidates if v[0] >= .9 * max_valid]
    n, w, r, c = max(eligible, key=lambda v: (v[1] / v[0], v[0]))
    # Center a 250 m window on the preview selection when the image is narrower.
    x = ref.bounds.left + (c + win_w / 2) * (ref.bounds.right - ref.bounds.left) / width
    y = ref.bounds.top - (r + win_h / 2) * (ref.bounds.top - ref.bounds.bottom) / height
    pw, ph = round(250 / rx), round(250 / ry)
    col = round((x - ref.bounds.left) / rx - pw / 2)
    row = round((ref.bounds.top - y) / ry - ph / 2)
    return Window(col, row, pw, ph), dict(preview_valid_cells=int(n),
        preview_supported_score=float(w / n), selection_candidates=len(candidates),
        rule="Highest supported mean ensemble score among windows with at least 90% of maximum preview valid coverage")


def read_padded(src, win):
    """Read a possibly out-of-bounds integer window, with NaN padding."""
    r, c, h, w = map(int, (win.row_off, win.col_off, win.height, win.width))
    out = np.full((h, w), np.nan, dtype=np.float32)
    r0, c0 = max(0, r), max(0, c)
    r1, c1 = min(src.height, r+h), min(src.width, c+w)
    if r1 > r0 and c1 > c0:
        out[r0-r:r1-r, c0-c:c1-c] = src.read(1, window=Window(c0, r0, c1-c0, r1-r0))
    return out


def compare_site(site):
    site_dir = OUT / "windows" / site
    site_dir.mkdir(parents=True, exist_ok=True)
    src_paths = paths(site)
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(p)) for p in src_paths.values()]
        ref = sources[0]
        win, selection = select_window(sources)
        transform = ref.window_transform(win)
        rx, ry = abs(transform.a), abs(transform.e)
        area = rx * ry
        h, w = int(win.height), int(win.width)
        profile = dict(driver="GTiff", width=w, height=h, count=1, dtype="float32",
            crs=ref.crs, transform=transform, nodata=float("nan"), tiled=True,
            compress="deflate", BIGTIFF="IF_SAFER")
        outputs = [stack.enter_context(rasterio.open(site_dir / (m + "_probability.tif"), "w", **profile))
                   for m in MODELS]
        sums = np.zeros(3, dtype=np.float64)
        counts = np.zeros((3, 3), dtype=np.int64)
        common_n = 0
        for row in range(0, h, 256):
            size = min(256, h-row)
            strip = Window(0, row, w, size)
            arrays = [read_padded(s, Window(win.col_off, win.row_off+row, w, size)) for s in sources]
            common = np.logical_and.reduce([np.isfinite(a) for a in arrays])
            common_n += int(common.sum())
            for i, a in enumerate(arrays):
                outputs[i].write(a, 1, window=strip)
                values = a[common]
                if np.any((values < 0) | (values > 1)):
                    raise ValueError("Scores outside [0,1]")
                sums[i] += values.sum(dtype=np.float64)
                for j, t in enumerate((.35, .5, .7)):
                    counts[i, j] += np.count_nonzero(values >= t)
        if common_n == 0:
            raise ValueError("Empty selected window")
        bounds = rasterio.windows.bounds(win, ref.transform)
        pilot_path = PILOT / site / "input_rgb_pilot.tif"
        with rasterio.open(pilot_path) as p:
            if p.crs != ref.crs:
                overlap = None
            else:
                l, b, r, t = bounds
                pl, pb, pr, pt = p.bounds
                overlap = max(0, min(r, pr)-max(l, pl)) * max(0, min(t, pt)-max(b, pb)) / ((r-l)*(t-b))
        meta = dict(site=site, crs=ref.crs.to_string(), bounds=list(bounds),
            nominal_size_m=[w*rx, h*ry], valid_common_area_m2=common_n*area,
            pilot_overlap_fraction_of_window=overlap, selection=selection,
            sources={k:str(v) for k,v in src_paths.items()},
            note="Window selected using predictions. Pilot overlap may include training pixels.")
        dump(site_dir / "window.json", meta)
    rows = []
    for i, m in enumerate(MODELS):
        path = site_dir / (m + "_probability.tif")
        with rasterio.open(path) as src:
            # Approximate 0.25 m grid for neighborhood diagnostics only.
            oh = max(1, round(h*ry/.25))
            ow = max(1, round(w*rx/.25))
            coarse = src.read(1, out_shape=(oh, ow), resampling=Resampling.average)
        if abs(w*rx/ow - h*ry/oh) > .001:
            raise ValueError("Non-square analysis grid")
        local = neighborhood_summary(coarse, (w*rx/ow + h*ry/oh)/2)
        c35, c50, c70 = counts[i] * area
        rows.append(dict(site=site, model=m, valid_area_m2=common_n*area,
            score_weighted_area_m2=sums[i]*area, mean_score=sums[i]/common_n,
            area_ge_035_m2=c35, area_ge_050_m2=c50, area_ge_070_m2=c70,
            threshold_relative_change=(c35-c70)/c35 if c35 else None,
            neighborhood_grid_m=(w*rx/ow + h*ry/oh)/2,
            **local))
        print(f"  {site} {m} {local}", flush=True)
    return rows


def rank(rows):
    # Exploratory selection. Suppressing nearly all mapped wood can appear stable.
    # Compare support and coverage with the section baseline before ranking drift.
    for site in SITES:
        group = [r for r in rows if r["site"] == site]
        if not group:
            continue
        base = next(r for r in group if r["model"] == "section")
        for r in group:
            r["eligible_for_selection"] = bool(r["area_ge_035_m2"] > 0 and
                r["area_ge_035_m2"] >= .5 * base["area_ge_035_m2"] and
                r["neighbor_support"] >= .9 * base["neighbor_support"])
        eligible = [r for r in group if r["eligible_for_selection"]]
        chosen = min(eligible, key=lambda r: (r["threshold_relative_change"],
                     -r["neighbor_support"], -MODELS.index(r["model"]))) if eligible else None
        for r in group:
            r["selected"] = bool(chosen is r)
    return rows


def main():
    global ROOT, OUT, PILOT
    p = argparse.ArgumentParser()
    p.add_argument("--study-root", type=Path, required=True, help="Study folder with 07, 11 and 12 outputs")
    p.add_argument("--output-dir", type=Path, help="Defaults to the study's 24 comparison folder")
    p.add_argument("--sites", nargs="+", choices=SITES, default=SITES)
    p.add_argument("--final", action="store_true", help="Copy the selected raw full-site raster to final/")
    args = p.parse_args()
    ROOT = args.study_root.resolve()
    OUT = args.output_dir.resolve() if args.output_dir else ROOT / "24_matched_pixel_comparison_20261215"
    PILOT = ROOT / "02_pipeline/RGB_Label_Refinement_Pilot_20261213_v3"
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for site in args.sites:
        result = OUT / "windows" / site / "metrics.json"
        if result.exists():
            rows = json.loads(result.read_text(encoding="utf-8"))
        else:
            print(f"Comparing {site}", flush=True)
            rows = compare_site(site)
            dump(result, rows)
        all_rows.extend(rows)
    rank(all_rows)
    with (OUT / "pixel_neighborhood_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    if args.final:
        for row in all_rows:
            if not row["selected"]:
                continue
            site, model = row["site"], row["model"]
            dest = OUT / "final_probability_rasters" / site / "wood_probability_blended.tif"
            dest.parent.mkdir(parents=True, exist_ok=True)
            source = paths(site)[model]
            manifest = dest.parent / "source.json"
            if dest.exists():
                if (not manifest.exists() or json.loads(manifest.read_text(encoding="utf-8")).get("source") != str(source)
                        or dest.stat().st_size != source.stat().st_size):
                    raise FileExistsError(f"Existing output does not match the selected source: {dest}")
            else:
                print(f"Copying {site} {model} raw full-site raster", flush=True)
                partial = dest.with_name(dest.stem + ".partial.tif")
                if partial.exists():
                    raise FileExistsError(f"Incomplete copy exists: {partial}")
                shutil.copy2(source, partial)
                partial.replace(dest)
            dump(manifest, dict(model=model, source=str(source),
                selection="Exploratory threshold stability among models retaining >=50% of baseline area and >=90% of baseline neighborhood support. No independent accuracy validation."))
    print("Comparison saved", flush=True)


if __name__ == "__main__":
    main()
