"""Export full U-Net pools, screened log candidates, and centerlines.

Components are reconciled across raster tiles before measurement. The source
score grid is preserved, including diagonal eight-connected contacts.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

import fiona
import numpy as np
import rasterio
import shapely
from affine import Affine
from pyproj import CRS
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.affinity import affine_transform
from shapely.geometry import LineString, MultiLineString, MultiPolygon, mapping, shape
from shapely.ops import unary_union

from .profiles import get_post_profile

EIGHT = np.ones((3, 3), dtype="uint8")


class UnionFind:
    def __init__(self):
        self.parent = {}

    def root(self, x):
        x = int(x)
        p = self.parent.get(x, x)
        while p != self.parent.get(p, p):
            p = self.parent[p]
        while x != p:
            n = self.parent.get(x, x)
            self.parent[x] = p
            x = n
        return p

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def polygonal(g):
    if g.is_empty:
        return None
    if not g.is_valid:
        g = shapely.make_valid(g)
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g if g.area > 0 else None
    if g.geom_type == "GeometryCollection":
        parts = [polygonal(x) for x in g.geoms]
        parts = [x for x in parts if x is not None]
        return unary_union(parts) if parts else None
    return None


def link(uf, a, b):
    m = (a > 0) & (b > 0)
    if m.any():
        for x, y in np.unique(np.column_stack((a[m], b[m])), axis=0):
            uf.join(x, y)


def components(src, tile, stats):
    uf = UnionFind()
    previous = None
    border = []
    offset = 0
    for r in range(0, src.height, tile):
        h = min(tile, src.height - r)
        bottom = np.zeros(src.width, dtype="int64")
        left = None
        for c in range(0, src.width, tile):
            w = min(tile, src.width - c)
            band = src.read(1, window=rasterio.windows.Window(c, r, w, h), masked=True)
            data = np.asarray(band.data)
            valid = ~np.ma.getmaskarray(band) & np.isfinite(data)
            if np.any(valid & ((data < 0) | (data > 1))):
                raise ValueError("Score outside 0–1")
            mask = valid & (data > 0.5)
            labels, n = ndimage.label(mask, structure=EIGHT)
            stats["tiles"] += 1
            stats["threshold_pixels"] += int(mask.sum())

            def ids(x):
                return np.where(x > 0, x.astype("int64") + offset, 0)

            if previous is not None:
                pad = np.pad(previous, 1)
                top = ids(labels[0])
                for shift in (-1, 0, 1):
                    link(uf, pad[c + 1 + shift : c + 1 + shift + w], top)
            if left is not None:
                pad = np.pad(left, 1)
                cur = ids(labels[:, 0])
                for shift in (-1, 0, 1):
                    link(uf, pad[1 + shift : 1 + shift + h], cur)
            bottom[c : c + w] = ids(labels[-1])
            left = ids(labels[:, -1])
            if n:
                counts = np.bincount(labels.ravel(), minlength=n + 1)
                sums = np.bincount(
                    labels[mask], weights=data[mask].astype("float64"), minlength=n + 1
                )
                edge = np.zeros(n + 1, dtype=bool)
                edge[
                    np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
                ] = True
                edge[0] = False
                pieces = defaultdict(list)
                for geo, val in shapes(
                    labels.astype("int32"),
                    mask=mask,
                    transform=Affine.translation(c, r),
                    connectivity=4,
                ):
                    pieces[int(val)].append(shape(geo))
                for local, parts in pieces.items():
                    geom = parts[0] if len(parts) == 1 else unary_union(parts)
                    if not geom.is_valid:
                        geom = polygonal(geom)
                    if geom is None:
                        raise ValueError("Nonpolygonal threshold component")
                    item = (offset + local, geom, int(counts[local]), float(sums[local]))
                    if edge[local]:
                        border.append(item)
                    else:
                        yield item
            offset += n
            if stats["tiles"] % 100 == 0:
                print("  tiles", stats["tiles"], "components", stats["components"], flush=True)
        previous = bottom
    grouped = defaultdict(list)
    for gid, geom, count, total in border:
        grouped[uf.root(gid)].append((geom, count, total))
    for gid, parts in grouped.items():
        geom = polygonal(unary_union([p[0] for p in parts]))
        if geom is None:
            raise ValueError("Nonpolygonal stitched component")
        yield gid, geom, sum(p[1] for p in parts), sum(p[2] for p in parts)


def line_parts(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "LineString":
        return [g] if g.length > 0 else []
    if g.geom_type in ("MultiLineString", "GeometryCollection"):
        return [p for part in g.geoms for p in line_parts(part)]
    return []


def multiline(g):
    parts = line_parts(g)
    return MultiLineString(parts) if parts else None


def axis_lines(geoms):
    rect = shapely.minimum_rotated_rectangle(geoms)
    xy = shapely.get_coordinates(rect).reshape((-1, 5, 2))
    lengths = np.linalg.norm(np.diff(xy, axis=1), axis=2)
    short = np.argmin(lengths, axis=1)
    i = np.arange(len(xy))
    a = (xy[i, short] + xy[i, short + 1]) / 2
    opp = (short + 2) % 4
    b = (xy[i, opp] + xy[i, opp + 1]) / 2
    return shapely.intersection(shapely.linestrings(np.stack((a, b), axis=1)), geoms)


def skeleton_line(g, res):
    from skimage.morphology import skeletonize

    xmin, ymin, xmax, ymax = g.bounds
    w = max(1, int(np.ceil((xmax - xmin) / res)) + 2)
    h = max(1, int(np.ceil((ymax - ymin) / res)) + 2)
    if w * h > 2000000:
        return None
    transform = from_origin(xmin - res, ymax + res, res, res)
    mask = rasterize(
        [(g, 1)], out_shape=(h, w), transform=transform, all_touched=True, dtype="uint8"
    )
    sk = skeletonize(mask.astype(bool))
    pts = [tuple(p) for p in np.argwhere(sk)]
    if len(pts) < 2:
        return None
    lookup = set(pts)
    adj = {p: [] for p in pts}
    for r, c in pts:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if not (dr or dc):
                    continue
                q = (r + dr, c + dc)
                if q not in lookup:
                    continue
                if dr and dc and ((r + dr, c) in lookup or (r, c + dc) in lookup):
                    continue
                adj[(r, c)].append(q)
    used = set()

    def key(a, b):
        return (a, b) if a < b else (b, a)

    paths = []
    starts = [p for p in pts if len(adj[p]) != 2] + pts
    for start in starts:
        for nxt in adj[start]:
            if key(start, nxt) in used:
                continue
            path = [start, nxt]
            used.add(key(start, nxt))
            prev, cur = start, nxt
            while len(adj[cur]) == 2:
                following = next(q for q in adj[cur] if q != prev)
                if key(cur, following) in used:
                    break
                used.add(key(cur, following))
                path.append(following)
                prev, cur = cur, following
            coords = [
                (transform.c + (c + 0.5) * res, transform.f - (r + 0.5) * res) for r, c in path
            ]
            paths.append(LineString(coords))
    if not paths:
        return None
    return multiline(shapely.intersection(shapely.union_all(paths), g))


def export_unet_products(score_path, output_dir, *, tile_size=2048):
    """Write all >0.50 pools and the SAM-profile log subset to a new folder."""
    score_path, output_dir = Path(score_path), Path(output_dir)
    if tile_size < 2:
        raise ValueError("tile_size must be at least 2")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    profile = get_post_profile("deadwoodai-post-v1")
    fields = dict(
        poly_id="int64",
        n_pixels="int64",
        area_m2="float",
        perim_m="float",
        mbg_len_m="float",
        mbg_wid_m="float",
        lw_ratio="float",
        compact="float",
        rect_fill="float",
        p_mean="float",
    )
    stats = dict(
        tiles=0,
        threshold_pixels=0,
        polygon_pixels=0,
        components=0,
        logs=0,
        skeleton=0,
        axis=0,
        missing=0,
    )
    with tempfile.TemporaryDirectory(prefix=".unet-products-", dir=output_dir.parent) as tmp:
        work = Path(tmp) / "products"
        work.mkdir()
        with rasterio.open(score_path) as src:
            crs, t = CRS.from_user_input(src.crs), src.transform
            if (
                src.count != 1
                or not crs.is_projected
                or any(abs(a.unit_conversion_factor - 1) > 1e-9 for a in crs.axis_info[:2])
                or t.b
                or t.d
                or not np.isclose(abs(t.a), abs(t.e), rtol=1e-4)
            ):
                raise ValueError("Expected a single-band, square, north-up projected metre grid")
            scale = abs(t.a)
            matrix = [t.a, t.b, t.d, t.e, t.c, t.f]
            with ExitStack() as stack:
                pools = stack.enter_context(
                    fiona.open(
                        work / "deadwood_pools_UNet.gpkg",
                        "w",
                        driver="GPKG",
                        layer="deadwood_pools_UNet",
                        crs_wkt=crs.to_wkt(),
                        schema={"geometry": "MultiPolygon", "properties": fields},
                    )
                )
                logs = stack.enter_context(
                    fiona.open(
                        work / "logs_Unet.shp",
                        "w",
                        driver="ESRI Shapefile",
                        crs_wkt=crs.to_wkt(),
                        encoding="UTF-8",
                        schema={"geometry": "Polygon", "properties": fields},
                    )
                )
                lines = stack.enter_context(
                    fiona.open(
                        work / "logs_Unet_centerlines.shp",
                        "w",
                        driver="ESRI Shapefile",
                        crs_wkt=crs.to_wkt(),
                        encoding="UTF-8",
                        schema={
                            "geometry": "LineString",
                            "properties": {
                                "poly_id": "int64",
                                "method": "str:12",
                                "line_m": "float",
                            },
                        },
                    )
                )
                batch = []

                def flush():
                    if not batch:
                        return
                    geoms = np.asarray([x[1] for x in batch], dtype=object)
                    rects = shapely.minimum_rotated_rectangle(geoms)
                    coords = shapely.get_coordinates(rects).reshape((-1, 5, 2))
                    sides = np.linalg.norm(np.diff(coords, axis=1), axis=2)
                    length, width = sides.max(axis=1) * scale, sides.min(axis=1) * scale
                    area = shapely.area(geoms) * scale**2
                    perim = shapely.length(geoms) * scale
                    ratio = length / np.maximum(width, 1e-12)
                    compact = 4 * np.pi * area / np.maximum(perim**2, 1e-12)
                    fill = shapely.area(geoms) / np.maximum(shapely.area(rects), 1e-12)
                    world = [affine_transform(g, matrix) for g in geoms]
                    keep = (
                        (area >= profile["min_area"])
                        & (length >= profile["min_len"])
                        & (width <= profile["log_max_wid"])
                        & (ratio >= profile["min_lw"])
                        & (compact <= profile["max_compact"])
                        & (area < profile["max_area"])
                        & (length < profile["max_len"])
                        & (width < profile["max_wid"])
                        & ~(
                            (fill >= profile["rect_fill_min"])
                            & (ratio <= profile["box_max_elong"])
                            & (area >= profile["box_min_area"])
                        )
                    )
                    pool_records, log_records, line_records = [], [], []
                    axes = axis_lines(np.asarray(world, dtype=object)[keep]) if keep.any() else []
                    axis_index = 0
                    for i, (_, _, count, total) in enumerate(batch):
                        ident = stats["components"] + i + 1
                        geom = world[i]
                        multi = geom if geom.geom_type == "MultiPolygon" else MultiPolygon([geom])
                        props = dict(
                            poly_id=ident,
                            n_pixels=count,
                            area_m2=float(area[i]),
                            perim_m=float(perim[i]),
                            mbg_len_m=float(length[i]),
                            mbg_wid_m=float(width[i]),
                            lw_ratio=float(ratio[i]),
                            compact=float(compact[i]),
                            rect_fill=float(fill[i]),
                            p_mean=total / count,
                        )
                        record = {"geometry": mapping(multi), "properties": props}
                        pool_records.append(record)
                        if not keep[i]:
                            continue
                        log_records.append(record)
                        line = None
                        if count > 20:
                            try:
                                line = skeleton_line(geom, scale)
                            except ImportError:
                                pass
                        method = "skeleton" if line is not None else "axis"
                        if line is None:
                            line = multiline(axes[axis_index])
                        axis_index += 1
                        if line is None or line.is_empty or line.length <= 0:
                            stats["missing"] += 1
                        else:
                            stats[method] += 1
                            line_records.append(
                                {
                                    "geometry": mapping(line),
                                    "properties": {
                                        "poly_id": ident,
                                        "method": method,
                                        "line_m": float(line.length),
                                    },
                                }
                            )
                    pools.writerecords(pool_records)
                    logs.writerecords(log_records)
                    lines.writerecords(line_records)
                    stats["components"] += len(batch)
                    stats["polygon_pixels"] += sum(item[2] for item in batch)
                    stats["logs"] += len(log_records)
                    batch.clear()

                for item in components(src, tile_size, stats):
                    batch.append(item)
                    if len(batch) >= 10000:
                        flush()
                flush()
            if stats["polygon_pixels"] != stats["threshold_pixels"]:
                raise RuntimeError("Polygonized pixels do not match the thresholded raster")
        report = dict(
            threshold=0.5,
            comparison=">",
            connectivity=8,
            profile=profile,
            centerline="Native-grid skeleton; clipped major axis fallback",
            note="Scores and polygons are candidates requiring independent review.",
            **stats,
        )
        (work / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        work.rename(output_dir)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tile-size", type=int, default=2048)
    args = parser.parse_args()
    print(
        json.dumps(
            export_unet_products(args.score, args.output, tile_size=args.tile_size), indent=2
        )
    )


if __name__ == "__main__":
    main()
