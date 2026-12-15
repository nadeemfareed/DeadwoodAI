"""Flag bright, green-context wood candidates for review without changing scores."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds, bounds as window_bounds
from scipy.ndimage import uniform_filter


def rgb_indices(rgb):
    """Compute indices from RGB digital numbers, with zero for undefined ratios."""
    r, g, b = rgb.astype("float32")
    total = r+g+b
    numerator = 2*g-r-b
    gli = np.divide(numerator, 2*g+r+b, out=np.zeros_like(r), where=(2*g+r+b) > 0)
    ngrdi = np.divide(g-r, g+r, out=np.zeros_like(r), where=(g+r) > 0)
    exg = np.divide(numerator, total, out=np.zeros_like(r), where=total > 0)
    return gli, ngrdi, exg, total


def read_inputs(prob, rgb, win):
    p = prob.read(1, window=win, masked=True).astype("float32").filled(np.nan)
    image = rgb.read([1, 2, 3], window=win, masked=True)
    valid = np.isfinite(p) & ~np.ma.getmaskarray(image).any(axis=0)
    image = image.filled(0)
    valid &= image.sum(axis=0, dtype="uint16") > 0
    return p, image, valid


def assess(probability, rgb_path, classification, output, labels=None):
    output.mkdir(parents=True, exist_ok=True)
    names = ("bright_green_flags.tif", "greenness_report.json", "greenness_example.png")
    if any((output / n).exists() for n in names):
        raise FileExistsError("Use a new output directory")
    threshold = json.loads(classification.read_text(encoding="utf-8"))["thresholds"]["binary"]
    with rasterio.open(probability) as prob, rasterio.open(rgb_path) as rgb:
        if (prob.crs != rgb.crs or prob.transform != rgb.transform or
                (prob.width, prob.height) != (rgb.width, rgb.height) or rgb.count < 3):
            raise ValueError("RGB and probability must share the same grid")
        if any(dtype != "uint8" for dtype in rgb.dtypes[:3]):
            raise ValueError("Expected 8-bit RGB digital numbers")
        tr = prob.transform
        if (not prob.crs or not prob.crs.is_projected or
                abs(prob.crs.linear_units_factor[1]-1) > 1e-6 or
                abs(tr.b)+abs(tr.d) > 1e-10 or tr.a <= 0 or tr.e >= 0):
            raise ValueError("Expected a north-up projected metre grid")
        radius_x, radius_y = math.ceil(.35/tr.a), math.ceil(.35/-tr.e)
        brightness_hist = np.zeros(766, dtype=np.int64)
        for _, win in prob.block_windows(1):
            _, image, valid = read_inputs(prob, rgb, win)
            sums = image.sum(axis=0, dtype="uint16")
            brightness_hist += np.bincount(sums[valid], minlength=766)
        if not brightness_hist.sum():
            raise ValueError("No valid RGB and score pixels")
        bright_cut = int(np.searchsorted(np.cumsum(brightness_hist), .9*brightness_hist.sum()))
        profile = dict(driver="GTiff", width=prob.width, height=prob.height, count=1,
                       dtype="uint8", crs=prob.crs, transform=tr, nodata=255, tiled=True,
                       blockxsize=512, blockysize=512, compress="deflate", BIGTIFF="IF_SAFER")
        totals = np.zeros(4, dtype=np.int64)
        high_pixels = valid_pixels = clipped_high = 0
        proxy = {str(k): dict(high=0, direct=0, context=0, gli=0, ngrdi=0, exg=0)
                 for k in (0, 1)}
        label_vrt = None
        label_extent = None
        if labels:
            with rasterio.open(labels) as label_src:
                label_vrt = WarpedVRT(label_src, crs=prob.crs, transform=tr, width=prob.width,
                                      height=prob.height, nodata=255)
                # Keep the VRT open while the source is open.
                bounds = transform_bounds(label_src.crs, prob.crs, *label_src.bounds, densify_pts=21)
                label_extent = from_bounds(*bounds, transform=tr)
                with rasterio.open(output / names[0], "w", **profile) as dst:
                    result, best = process_tiles(prob, rgb, dst, label_vrt, label_extent, threshold,
                                                 bright_cut, radius_x, radius_y, totals, proxy)
                label_vrt.close()
        else:
            with rasterio.open(output / names[0], "w", **profile) as dst:
                result, best = process_tiles(prob, rgb, dst, None, None, threshold, bright_cut,
                                             radius_x, radius_y, totals, proxy)
        valid_pixels, high_pixels, clipped_high = result
        report = dict(probability=str(probability.resolve()), rgb=str(rgb_path.resolve()),
                      labels=str(labels.resolve()) if labels else None, binary_score=threshold,
                      brightness_sum_cutoff=bright_cut, brightness_percentile=90,
                      green_index_cutoff=.05, context_radius_m=.35, context_fraction_cutoff=.5,
                      valid_pixels=valid_pixels, high_score_pixels=high_pixels,
                      high_score_definition="Score at or above the per-site binary valley split",
                      high_score_near_white_pixels=clipped_high, flag_counts=totals.tolist(),
                      proxy_high_score_counts=proxy,
                      flag_codes={"0": "no flag", "1": "direct bright green only",
                                  "2": "bright with green neighborhood only", "3": "both",
                                  "255": "no-data"},
                      example_window=list(best.flatten()) if best else None,
                      interpretation="Exploratory vegetation flags. Pseudo-labels are not crown truth. "
                                     "No probability scores were modified.")
        (output / names[1]).write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        if best:
            plot_example(prob, rgb, output / names[0], best, output / names[2])
    return report


def process_tiles(prob, rgb, dst, labels, label_extent, threshold, bright_cut, rx, ry, totals, proxy):
    dst.set_band_description(1, "Bright green review flags: 0 none, 1 direct, 2 context, 3 both")
    dst.write_colormap(1, {0: (80, 80, 80, 255), 1: (30, 180, 75, 255),
                           2: (245, 165, 30, 255), 3: (180, 65, 210, 255)})
    valid_total = high_total = clipped_total = 0
    best, best_count = None, 0
    for _, win in prob.block_windows(1):
        row, col, h, w = map(int, (win.row_off, win.col_off, win.height, win.width))
        r0, c0 = max(0, row-ry), max(0, col-rx)
        r1, c1 = min(prob.height, row+h+ry), min(prob.width, col+w+rx)
        expanded = Window(c0, r0, c1-c0, r1-r0)
        p, image, valid = read_inputs(prob, rgb, expanded)
        gli, ngrdi, exg, total = rgb_indices(image)
        green = valid & (gli >= .05) & (ngrdi >= .05)
        size = (2*ry+1, 2*rx+1)
        green_fraction = uniform_filter(green.astype("float32"), size=size, mode="constant")
        valid_fraction = uniform_filter(valid.astype("float32"), size=size, mode="constant")
        context = green_fraction >= .5 * valid_fraction
        sl = np.s_[row-r0:row-r0+h, col-c0:col-c0+w]
        v, scores = valid[sl], p[sl]
        high = v & (scores >= threshold)
        bright = image.sum(axis=0, dtype="uint16")[sl] >= bright_cut
        direct_flag = high & bright & green[sl]
        context_flag = high & bright & context[sl]
        flags = direct_flag.astype("uint8") + 2*context_flag.astype("uint8")
        totals[:] += np.bincount(flags[v], minlength=4)
        valid_total += int(v.sum())
        high_total += int(high.sum())
        clipped_total += int(np.count_nonzero(high & (image.min(axis=0)[sl] >= 250)))
        flags[~v] = 255
        dst.write(flags, 1, window=win)
        count = int(context_flag.sum())
        if count > best_count:
            best, best_count = win, count
        if labels is not None and (col < label_extent.col_off+label_extent.width
                and col+w > label_extent.col_off and row < label_extent.row_off+label_extent.height
                and row+h > label_extent.row_off):
            lab = labels.read(1, window=win)
            for code in (0, 1):
                selected = high & (lab == code)
                entry = proxy[str(code)]
                entry["high"] += int(selected.sum())
                for key, flag in (("direct", direct_flag), ("context", context_flag),
                                  ("gli", bright & (gli[sl] >= .05)),
                                  ("ngrdi", bright & (ngrdi[sl] >= .05)),
                                  ("exg", bright & (exg[sl] >= .05))):
                    entry[key] += int(np.count_nonzero(selected & flag))
    return (valid_total, high_total, clipped_total), best


def plot_example(prob, rgb, mask_path, win, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    image = np.moveaxis(rgb.read([1, 2, 3], window=win), 0, -1)
    scores = prob.read(1, window=win, masked=True).filled(np.nan)
    with rasterio.open(mask_path) as mask:
        flags = mask.read(1, window=win)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
    axes[0].imshow(image)
    axes[0].set_title("RGB")
    im = axes[1].imshow(scores, vmin=0, vmax=1, cmap="magma")
    axes[1].set_title("Complete score")
    fig.colorbar(im, ax=axes[1], shrink=.7)
    for ax, flag, color, title in ((axes[2], (flags == 1) | (flags == 3), (0, 1, 0), "Direct flag"),
                                   (axes[3], (flags == 2) | (flags == 3), (1, .5, 0), "Context flag")):
        ax.imshow(image)
        overlay = np.zeros((*flag.shape, 4), dtype=float)
        overlay[flag, :3], overlay[flag, 3] = color, .75
        ax.imshow(overlay)
        ax.set_title(title)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Illustrative tile selected for most context flags")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probability", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--classification", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Optional pseudo-label raster, 0 background and 1 wood")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(assess(args.probability, args.rgb, args.classification, args.output, args.labels),
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
