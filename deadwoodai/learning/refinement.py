"""RGB-guided refinement of provisional SAM labels on a shared raster grid.

Run with python -m deadwoodai.learning.refinement --help.
The input polygons must be merged, non-overlapping candidate sections.
"""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.errors import WindowError
from rasterio.features import geometry_mask, geometry_window, shapes
from rasterio.windows import Window
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.special import expit
from shapely.geometry import mapping, shape

from .labels import rgb_bands

FEATURES = ("R", "G", "B", "r_chroma", "g_chroma", "ExG", "VARI", "NGBDI", "brightness")
RULES = dict(area_min_m2=1.0, line_length_min_m=2.0, width_max_m=1.5,
             elongation_min=6.0, circularity_max=0.25, rectangle_fill_min=0.35,
             line_coverage_min=0.70)


def rgb_features(rgb):
    """Return H×W×F features from three uint8 RGB bands."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[0] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected three uint8 RGB bands in CHW order")
    r, g, b = rgb.astype("float32") / 255
    total = r + g + b
    rc = np.divide(r, total, out=np.zeros_like(r), where=total > 1e-6)
    gc = np.divide(g, total, out=np.zeros_like(g), where=total > 1e-6)
    exg = (2*g-r-b) / np.maximum(total, 1e-6)
    vari = np.divide(g-r, g+r-b, out=np.zeros_like(g), where=np.abs(g+r-b) > 1e-6)
    ngbdi = np.divide(g-b, g+b, out=np.zeros_like(g), where=g+b > 1e-6)
    return np.stack((r, g, b, rc, gc, exg, np.clip(vari, -1, 1), ngbdi,
                     .299*r + .587*g + .114*b), axis=-1)


def fit_proxy(x, y):
    """Fit a balanced, L2-regularized logistic proxy classifier."""
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both proxy classes are required")
    mu = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), .005)
    z = (x-mu)/sd
    weights = np.where(y == 1, .5/(y == 1).sum(), .5/(y == 0).sum())

    def objective(beta):
        v = z @ beta[:-1] + beta[-1]
        loss = np.sum(weights * (np.logaddexp(0, v)-y*v)) + .001*np.dot(beta[:-1], beta[:-1])
        d = weights * (expit(v)-y)
        return loss, np.r_[z.T @ d + .002*beta[:-1], d.sum()]

    result = minimize(objective, np.zeros(z.shape[1]+1), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return mu, sd, result.x


def predict_proxy(features, model):
    mu, sd, beta = model
    return expit(((features-mu)/sd) @ beta[:-1] + beta[-1])


def spatial_fold(geometry):
    """Assign a deterministic fold to the centroid's 50 m grid cell."""
    c = geometry.centroid
    return (int(c.x//50)*73856093 ^ int(c.y//50)*19349663) % 5


def grow_from_line(inside, line, probability):
    """Propagate through four-neighbor pixels within the candidate boundary."""
    seed = inside & line & (probability >= .35)
    allowed = inside & (probability >= .55)
    return ndi.binary_propagation(seed, mask=allowed | seed) & inside


def medial_path(mask):
    """Return an unsmoothed medial path and its fraction of skeleton pixels."""
    from skimage.morphology import medial_axis

    skel = medial_axis(mask, rng=np.random.default_rng(42))
    coords = np.argwhere(skel)
    if not len(coords):
        return coords, 0.0
    ids = np.full(mask.shape, -1, dtype=np.int32)
    ids[coords[:, 0], coords[:, 1]] = np.arange(len(coords))
    adj = [[] for _ in coords]
    h, w = mask.shape
    for i, (r, c) in enumerate(coords):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r+dr, c+dc
                if (dr == dc == 0) or not (0 <= rr < h and 0 <= cc < w):
                    continue
                j = int(ids[rr, cc])
                if j <= i or (dr and dc and (ids[r, cc] >= 0 or ids[rr, c] >= 0)):
                    continue
                weight = math.sqrt(2) if dr and dc else 1.
                adj[i].append((j, weight))
                adj[j].append((i, weight))

    def farthest(start):
        dist = np.full(len(coords), np.inf)
        prev = np.full(len(coords), -1, dtype=np.int32)
        dist[start] = 0
        queue = [(0., start)]
        while queue:
            d, u = heapq.heappop(queue)
            if d != dist[u]:
                continue
            for v, weight in adj[u]:
                if d+weight < dist[v]:
                    dist[v], prev[v] = d+weight, u
                    heapq.heappush(queue, (d+weight, v))
        finite = np.flatnonzero(np.isfinite(dist))
        return int(finite[np.argmax(dist[finite])]), prev

    ends = [i for i, edges in enumerate(adj) if len(edges) == 1]
    a, _ = farthest(ends[0] if ends else int(np.argmax([len(edges) for edges in adj])))
    b, prev = farthest(a)
    path = [b]
    while path[-1] != a and prev[path[-1]] >= 0:
        path.append(int(prev[path[-1]]))
    return coords[path[::-1]], len(path)/len(coords)


def shape_metrics(geom, line_length, coverage):
    rect = geom.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        length = width = 0.
    else:
        xy = np.asarray(rect.exterior.coords)
        edges = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
        edges = edges[edges > 1e-9]
        length, width = (float(edges.max()), float(edges.min())) if len(edges) else (0., 0.)
    area, perimeter = geom.area, geom.length
    return dict(area_m2=area, line_length_m=line_length, mrr_width_m=width,
                elongation=length/width if width else 0.,
                circularity=4*math.pi*area/perimeter**2 if perimeter else 0.,
                rectangle_fill=area/(length*width) if length*width else 0.,
                line_coverage=coverage)


def shape_pass(m):
    return (m["area_m2"] >= RULES["area_min_m2"]
            and m["line_length_m"] >= RULES["line_length_min_m"]
            and m["mrr_width_m"] <= RULES["width_max_m"]
            and m["elongation"] >= RULES["elongation_min"]
            and m["circularity"] <= RULES["circularity_max"]
            and m["rectangle_fill"] >= RULES["rectangle_fill_min"]
            and m["line_coverage"] >= RULES["line_coverage_min"])


def refine(image_path, sections_path, lines_path, full_path, train_path, output_dir):
    """Write distribution and strict shape-pass labels to a new directory."""
    from skimage.morphology import medial_axis  # noqa: F401

    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    sections = gpd.read_file(sections_path)
    lines = gpd.read_file(lines_path).set_index("section_id").geometry
    if not lines.index.is_unique or not sections.section_id.is_unique:
        raise ValueError("section_id must be unique in both vector inputs")
    rows = list(sections.itertuples())
    with rasterio.open(image_path) as image, rasterio.open(full_path) as full, \
            rasterio.open(train_path) as train:
        grid = (image.shape, image.transform, image.crs)
        if any((s.shape, s.transform, s.crs) != grid or s.count != 1 for s in (full, train)):
            raise ValueError("Label rasters must match the image grid")
        if (not image.crs or not image.crs.is_projected
                or abs(image.crs.linear_units_factor[1]-1) > 1e-6
                or image.transform.b or image.transform.d or image.transform.a <= 0
                or image.transform.e >= 0
                or abs(image.transform.a+image.transform.e) / image.transform.a > 1e-3):
            raise ValueError("Use a north-up square-pixel projected grid in metres")
        if sections.crs != image.crs or lines.crs != image.crs:
            raise ValueError("Vector and raster CRS must match")
        px = image.transform.a
        bands = rgb_bands(image)
        pad = max(4, math.ceil(.5/px))
        extent = Window(0, 0, image.width, image.height)

        def local(row):
            win = geometry_window(image, [mapping(row.geometry)], pad_x=pad, pad_y=pad).intersection(extent)
            size = (int(win.height), int(win.width))
            tr = image.window_transform(win)
            inside = geometry_mask([mapping(row.geometry)], size, tr, invert=True)
            line = geometry_mask([mapping(lines.loc[row.section_id])], size, tr, invert=True)
            dist = ndi.distance_transform_edt(inside)
            core = inside & (dist >= max(1., float(dist.max())*.5)) & ndi.binary_dilation(line)
            if not core.any():
                core = inside & line
            return win, inside, line, core

        rng = np.random.default_rng(32)
        xs, ys, groups, active = [], [], [], []
        for row in rows:
            if row.section_id not in lines.index:
                continue
            try:
                win, inside, line, core = local(row)
            except WindowError:
                continue
            active.append(row)
            target = train.read(1, window=win)
            rgb = image.read(bands, window=win)
            valid = np.all(image.read_masks(bands, window=win) > 0, axis=0)
            pos = np.flatnonzero(core & (target == 1) & valid)
            neg = np.flatnonzero(ndi.binary_dilation(inside, iterations=pad) & ~inside
                                 & (target == 0) & valid)
            if len(pos) < 3 or len(neg) < 8:
                continue
            pos = rng.choice(pos, min(64, len(pos)), replace=False)
            neg = rng.choice(neg, min(64, len(neg)), replace=False)
            f = rgb_features(rgb).reshape(-1, len(FEATURES))
            xs.extend((f[pos], f[neg]))
            ys.extend((np.ones(len(pos)), np.zeros(len(neg))))
            groups.append(np.full(len(pos)+len(neg), spatial_fold(row.geometry)))
        if not xs:
            raise ValueError("No usable training proxy samples")
        x, y, group = np.concatenate(xs), np.concatenate(ys), np.concatenate(groups)
        final = fit_proxy(x, y)
        models = {int(k): fit_proxy(x[group != k], y[group != k]) for k in np.unique(group)
                  if len(np.unique(y[group != k])) == 2}
        shutil.copyfile(full_path, out/"labels_full.tif")
        profile = dict(driver="GTiff", width=image.width, height=image.height, count=1,
                       crs=image.crs, transform=image.transform, dtype="float32", nodata=np.nan,
                       tiled=True, blockxsize=256, blockysize=256, compress="deflate", BIGTIFF="IF_SAFER")
        report_rows = []
        with rasterio.open(out/"candidate_rgb_score.tif", "w", **profile) as score:
            for _, win in score.block_windows(1):
                score.write(np.full((int(win.height), int(win.width)), np.nan, "float32"), 1, window=win)
        with rasterio.open(out/"candidate_rgb_score.tif", "r+") as score, \
                rasterio.open(out/"labels_full.tif", "r+") as dst:
            for row in active:
                win, inside, line, _ = local(row)
                rgb = image.read(bands, window=win)
                fold = spatial_fold(row.geometry)
                prob = predict_proxy(rgb_features(rgb), models.get(fold, final))
                valid = np.all(image.read_masks(bands, window=win) > 0, axis=0)
                grown = grow_from_line(inside & valid, line, prob)
                a = dst.read(1, window=win)
                a[inside & (a == 1)] = 255
                a[grown] = 1
                dst.write(a, 1, window=win)
                s = score.read(1, window=win)
                s[inside & valid] = prob[inside & valid]
                score.write(s, 1, window=win)
                report_rows.append(dict(section_id=row.section_id, fold=fold,
                                        candidate_pixels=int(inside.sum()), retained_pixels=int(grown.sum())))
        shutil.copyfile(out/"labels_full.tif", out/"labels_train.tif")
        with rasterio.open(out/"labels_train.tif", "r+") as dst:
            for _, win in dst.block_windows(1):
                a = dst.read(1, window=win)
                a[train.read(1, window=win) == 255] = 255
                dst.write(a, 1, window=win)
        strict_counts = _strict_labels(out, active, local, image)
    with (out/"section_scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(report_rows[0]))
        writer.writeheader()
        writer.writerows(report_rows)
    report = dict(features=FEATURES, rules=RULES, seed_threshold=.35, growth_threshold=.55,
                  proxy_samples=len(y), spatial_cell_m=50, folds=5,
                  cross_fitted_folds=sorted(models), fallback_folds=list(map(int, sorted(set(group)-set(models)))),
                  strict_shape_pass=strict_counts, note="Proxy labels and scores are unverified.")
    (out/"refinement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _strict_labels(out, rows, local, image):
    # Import before copying outputs to give a clear missing-extra error.
    from skimage.morphology import medial_axis  # noqa: F401

    for name in ("full", "train"):
        shutil.copyfile(out/f"labels_{name}.tif", out/f"labels_shape_pass_{name}.tif")
    counts = dict(parts=0, passed=0)
    with rasterio.open(out/"labels_shape_pass_full.tif", "r+") as full, \
            rasterio.open(out/"labels_shape_pass_train.tif", "r+") as train:
        for row in rows:
            win = geometry_window(image, [mapping(row.geometry)]).intersection(
                Window(0, 0, image.width, image.height)
            )
            tr = image.window_transform(win)
            a = full.read(1, window=win)
            inside = geometry_mask([mapping(row.geometry)], a.shape, tr, invert=True)
            mask = (a == 1) & inside
            keep = np.zeros(mask.shape, bool)
            for obj, value in shapes(mask.astype("uint8"), mask=mask, transform=tr, connectivity=4):
                if value != 1:
                    continue
                geom = shape(obj)
                if geom.is_empty or geom.area <= 0:
                    continue
                piece = geometry_mask([obj], mask.shape, tr, invert=True)
                path, coverage = medial_path(piece)
                xy = [tr*(float(c)+.5, float(r)+.5) for r, c in path]
                length = sum(math.hypot(x1-x0, y1-y0) for (x0, y0), (x1, y1) in zip(xy, xy[1:]))
                counts["parts"] += 1
                if shape_pass(shape_metrics(geom, length, coverage)):
                    keep |= piece
                    counts["passed"] += 1
            reject = mask & ~keep
            a[reject] = 255
            full.write(a, 1, window=win)
            t = train.read(1, window=win)
            t[reject & (t == 1)] = 255
            train.write(t, 1, window=win)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "sections", "lines", "full-labels", "train-labels", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(refine(args.image, args.sections, args.lines, args.full_labels,
                            args.train_labels, args.output), indent=2))


if __name__ == "__main__":
    main()
