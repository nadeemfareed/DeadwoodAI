"""Spatial cross-fit ablation of RGB features for provisional label refinement."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask, geometry_window
from rasterio.windows import Window
from scipy import ndimage as ndi
from scipy.stats import rankdata
from shapely.geometry import mapping

from .refinement import FEATURES, fit_proxy, predict_proxy, rgb_features, spatial_fold

RECIPES = {"RGB": (0, 1, 2), "derived": (3, 4, 5, 6, 7, 8),
           "RGB_and_derived": tuple(range(len(FEATURES)))}


def metrics(y, p):
    positive, negative = y == 1, y == 0
    ranks = rankdata(p)
    n, m = positive.sum(), negative.sum()
    auc = (ranks[positive].sum()-n*(n+1)/2)/(n*m)
    p = np.clip(p, 1e-7, 1-1e-7)
    loss = -.5*(np.log(p[positive]).mean()+np.log1p(-p[negative]).mean())
    brier = .5*(((1-p[positive])**2).mean()+(p[negative]**2).mean())
    return dict(auc=float(auc), balanced_log_loss=float(loss), balanced_brier=float(brier))


def evaluate(image_path, sections_path, lines_path, train_path, output_path, site, *, exclude_clipped=False):
    sections = gpd.read_file(sections_path)
    lines = gpd.read_file(lines_path).set_index("section_id").geometry
    xs, ys, groups = [], [], []
    rng = np.random.default_rng(32)
    with rasterio.open(image_path) as image, rasterio.open(train_path) as train:
        if (image.shape, image.transform, image.crs) != (train.shape, train.transform, train.crs):
            raise ValueError("Image and training label grids must match")
        if sections.crs != image.crs or lines.crs != image.crs:
            raise ValueError("Vector and raster CRS must match")
        pad = max(4, int(np.ceil(.5/image.transform.a)))
        extent = Window(0, 0, image.width, image.height)
        for row in sections.itertuples():
            if row.section_id not in lines.index:
                continue
            win = geometry_window(image, [mapping(row.geometry)], pad_x=pad, pad_y=pad).intersection(extent)
            size = (int(win.height), int(win.width))
            tr = image.window_transform(win)
            inside = geometry_mask([mapping(row.geometry)], size, tr, invert=True)
            line = geometry_mask([mapping(lines.loc[row.section_id])], size, tr, invert=True)
            dist = ndi.distance_transform_edt(inside)
            core = inside & (dist >= max(1., float(dist.max())*.5)) & ndi.binary_dilation(line)
            if not core.any():
                core = inside & line
            t = train.read(1, window=win)
            pos = np.flatnonzero(core & (t == 1))
            neg = np.flatnonzero(ndi.binary_dilation(inside, iterations=pad) & ~inside & (t == 0))
            if len(pos) < 3 or len(neg) < 8:
                continue
            pos = rng.choice(pos, min(64, len(pos)), replace=False)
            neg = rng.choice(neg, min(64, len(neg)), replace=False)
            rgb = image.read((1, 2, 3), window=win)
            f = rgb_features(rgb).reshape(-1, len(FEATURES))
            if exclude_clipped:
                valid = np.all((rgb > 0) & (rgb < 255), axis=0).ravel()
                pos, neg = pos[valid[pos]], neg[valid[neg]]
                if not len(pos) or not len(neg):
                    continue
            xs.append(np.concatenate((f[pos], f[neg])))
            ys.append(np.r_[np.ones(len(pos)), np.zeros(len(neg))])
            groups.append(np.full(len(pos)+len(neg), spatial_fold(row.geometry)))
    if not xs:
        raise ValueError("No proxy samples")
    x, y, fold = np.concatenate(xs), np.concatenate(ys), np.concatenate(groups)
    if len(np.unique(fold)) < 2:
        raise ValueError("At least two spatial folds are required")
    results = []
    for name, columns in RECIPES.items():
        p = np.empty(len(y))
        for k in np.unique(fold):
            test = fold == k
            model = fit_proxy(x[~test][:, columns], y[~test])
            p[test] = predict_proxy(x[test][:, columns], model)
            results.append(dict(site=site, recipe=name, fold=int(k), wood_n=int(y[test].sum()),
                                background_n=int((~y[test].astype(bool)).sum()), **metrics(y[test], p[test])))
        results.append(dict(site=site, recipe=name, fold="pooled", wood_n=int(y.sum()),
                            background_n=int((~y.astype(bool)).sum()), **metrics(y, p)))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "sections", "lines", "train-labels", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--site", required=True)
    parser.add_argument("--exclude-clipped", action="store_true",
                        help="Exclude sampled pixels with any RGB channel equal to 0 or 255")
    a = parser.parse_args()
    evaluate(a.image, a.sections, a.lines, a.train_labels, a.output, a.site,
             exclude_clipped=a.exclude_clipped)


if __name__ == "__main__":
    main()
