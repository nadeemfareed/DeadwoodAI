"""Smoothed class-conditional RGB feature plots for provisional label review."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata

from .refinement import FEATURES, rgb_features

NAMES = ("R", "G", "B", "ExG", "ExR", "GLI", "VARI", "NGRDI", "MGRVI",
         "RGBVI", "NGBDI", "brightness", "r_chroma", "g_chroma")
BOUNDS = {"R": (0, 1), "G": (0, 1), "B": (0, 1), "brightness": (0, 1),
          "r_chroma": (0, 1), "g_chroma": (0, 1), "ExG": (-1, 2),
          "ExR": (-1, 1.4), "GLI": (-1, 1), "VARI": (-1, 1),
          "NGRDI": (-1, 1), "MGRVI": (-1, 1), "RGBVI": (-1, 1), "NGBDI": (-1, 1)}


def all_features(pixels):
    """Compute the same RGB definitions used in the study's histogram plots."""
    rgb = np.asarray(pixels, dtype=np.uint8).reshape(3, 1, -1)
    primary = rgb_features(rgb).reshape(-1, len(FEATURES))
    values = {name: primary[:, i] for i, name in enumerate(FEATURES)}
    r, g, b = rgb.astype("float32").reshape(3, -1) / 255
    total = np.maximum(r+g+b, 1e-6)

    def ratio(a, d):
        return np.divide(a, d, out=np.zeros_like(a), where=d > 1e-6)

    values.update(ExR=(1.4*r-g)/total, GLI=ratio(2*g-r-b, 2*g+r+b),
                  NGRDI=ratio(g-r, g+r), MGRVI=ratio(g*g-r*r, g*g+r*r),
                  RGBVI=ratio(g*g-r*b, g*g+r*b))
    return values


def smooth_density(values, bounds, bins=512, bandwidth=None):
    """Gaussian-smoothed histogram with reflection at the feature bounds."""
    lo, hi = bounds
    dx = (hi-lo)/bins
    if bandwidth is None:
        bandwidth = max(2*dx, .12*float(np.std(values)))
    hist, edges = np.histogram(np.clip(values, lo, hi), bins=bins, range=(lo, hi))
    density = gaussian_filter1d(hist.astype("float64"), bandwidth/dx, mode="reflect")
    density /= max(1, hist.sum())*dx
    return (edges[:-1]+edges[1:])/2, density, bandwidth


def sample_pixels(image_path, label_path, per_block=128, seed=32):
    """Sample each class per raster block using the study plotting protocol."""
    rng = np.random.default_rng(seed)
    samples = {0: [], 1: []}
    with rasterio.open(image_path) as image, rasterio.open(label_path) as labels:
        if (image.shape, image.transform, image.crs) != (labels.shape, labels.transform, labels.crs):
            raise ValueError("Image and labels must share a grid")
        if image.count < 3 or any(d != "uint8" for d in image.dtypes[:3]):
            raise ValueError("Expected uint8 RGB in bands 1–3")
        for _, win in labels.block_windows(1):
            target = labels.read(1, window=win)
            rgb = image.read((1, 2, 3), window=win)
            for cls in (0, 1):
                yy, xx = np.where(target == cls)
                if len(yy):
                    pick = rng.choice(len(yy), min(per_block, len(yy)), replace=False)
                    samples[cls].append(rgb[:, yy[pick], xx[pick]])
    if not all(samples.values()):
        raise ValueError("Both background and wood samples are required")
    return {c: np.concatenate(parts, axis=1) for c, parts in samples.items()}


def plot_distributions(image_path, label_path, output_dir, site):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pixels = sample_pixels(image_path, label_path)
    features = {c: all_features(p) for c, p in pixels.items()}
    fig, axes = plt.subplots(4, 4, figsize=(15, 12), constrained_layout=True)
    used_fig, used_axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
    used_index = {n: i for i, n in enumerate(FEATURES)}
    summary, curves = [], []
    for i, name in enumerate(NAMES):
        wood, bg = features[1][name], features[0][name]
        pooled = np.concatenate((wood, bg))
        lo, hi = np.percentile(pooled, [.2, 99.8])
        if hi <= lo:
            lo, hi = BOUNDS[name]
        margin = .05*(hi-lo)
        limits = (max(BOUNDS[name][0], lo-margin), min(BOUNDS[name][1], hi+margin))
        bandwidth = max(2*(BOUNDS[name][1]-BOUNDS[name][0])/512, .12*float(pooled.std()))
        grid, d0, _ = smooth_density(bg, BOUNDS[name], bandwidth=bandwidth)
        _, d1, _ = smooth_density(wood, BOUNDS[name], bandwidth=bandwidth)
        overlap = float(np.minimum(d0, d1).sum()*(grid[1]-grid[0]))
        ranks = rankdata(np.concatenate((wood, bg)))
        auc = float((ranks[:len(wood)].sum()-len(wood)*(len(wood)+1)/2)/(len(wood)*len(bg)))
        summary.append(dict(site=site, feature=name, used_in_refinement=name in FEATURES,
                            wood_n=len(wood), background_n=len(bg), auc_wood_high=auc,
                            separation_auc=max(auc, 1-auc), density_overlap=overlap,
                            bandwidth=bandwidth, wood_median=float(np.median(wood)),
                            background_median=float(np.median(bg))))
        curves.extend(dict(feature=name, value=float(x), background_density=float(a),
                           wood_density=float(b)) for x, a, b in zip(grid, d0, d1))
        targets = [axes.flat[i]]
        if name in used_index:
            targets.append(used_axes.flat[used_index[name]])
        for ax in targets:
            ax.plot(grid, d0, color="#377eb8", label="Background")
            ax.plot(grid, d1, color="#e6550d", label="Retained wood")
            ax.set_xlim(*limits)
            ax.set_ylim(bottom=0)
            ax.set_title(name + (" *" if name in FEATURES else ""))
            ax.set_ylabel("Density")
            ax.grid(alpha=.15)
    for ax in list(axes.flat)[len(NAMES):]:
        ax.set_axis_off()
    axes.flat[len(NAMES)].text(0, .8, "* Used in RGB label refinement\nOther features shown for review",
                              transform=axes.flat[len(NAMES)].transAxes, va="top")
    axes.flat[0].legend()
    used_axes.flat[0].legend()
    fig.suptitle(f"{site} · Smoothed training pseudo-label distributions")
    used_fig.suptitle(f"{site} · Features used for RGB label refinement")
    for figure, suffix in ((fig, "all_features"), (used_fig, "refinement_features")):
        for extension in ("png", "pdf"):
            figure.savefig(output/f"{site}_{suffix}.{extension}", dpi=300)
        plt.close(figure)
    for rows, name in ((summary, "feature_summary"), (curves, "density_curves")):
        with (output/f"{site}_{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "labels", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--site", required=True)
    args = parser.parse_args()
    plot_distributions(args.image, args.labels, args.output, args.site)


if __name__ == "__main__":
    main()
