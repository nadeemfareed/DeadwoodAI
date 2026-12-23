"""Consolidate overlapping SAM–GIS and U-Net log candidates."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import tempfile

import fiona
import geopandas as gpd
import numpy as np
import rasterio
import shapely
from shapely.geometry import MultiPolygon, mapping

from .unet_products import UnionFind, axis_lines, multiline, skeleton_line


def overlap_pairs(left, right, tree, *, same=False, threshold=0.70):
    for start in range(0, len(left), 50000):
        pairs = tree.query(left[start : start + 50000], predicate="intersects")
        if not pairs.shape[1]:
            continue
        a, b = pairs[0] + start, pairs[1]
        if same:
            keep = a < b
            a, b = a[keep], b[keep]
        if not len(a):
            continue
        denominator = np.minimum(shapely.area(left[a]), shapely.area(right[b]))
        intersection = shapely.area(shapely.intersection(left[a], right[b]))
        keep = (denominator > 0) & (intersection >= threshold * denominator)
        yield from zip(a[keep].tolist(), b[keep].tolist())


def representatives(sam, unet, threshold=0.70):
    """Keep the largest original polygon per connected overlap group."""
    sg = np.asarray(sam.geometry.array, dtype=object)
    ug = np.asarray(unet.geometry.array, dtype=object)
    ns = len(sg)
    geoms = np.concatenate((sg, ug))
    tree = shapely.STRtree(sg)
    uf = UnionFind()
    cross = same = 0
    for a, b in overlap_pairs(ug, sg, tree, threshold=threshold):
        uf.join(a + ns, b)
        cross += 1
    for a, b in overlap_pairs(sg, sg, tree, same=True, threshold=threshold):
        uf.join(a, b)
        same += 1
    groups = defaultdict(list)
    for i in set(uf.parent) | set(uf.parent.values()):
        groups[uf.root(i)].append(i)
    areas = shapely.area(geoms)
    rep = np.arange(len(geoms))
    for members in groups.values():
        winner = max(members, key=lambda i: (areas[i], i >= ns, -i))
        rep[members] = winner
    winners = np.flatnonzero(rep == np.arange(len(geoms)))
    return geoms, rep, winners, dict(cross_links=cross, sam_links=same)


def combine_logs(sam_path, unet_path, score_path, output_dir, *, threshold=0.70):
    """Write combined candidates and centerlines to a new directory."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if not 0 < threshold <= 1:
        raise ValueError("Overlap threshold must be in (0, 1]")
    sam, unet = gpd.read_file(sam_path), gpd.read_file(unet_path)
    with rasterio.open(score_path) as src:
        crs, res = src.crs, abs(src.transform.a)
    if crs is None or sam.crs != crs or unet.crs != crs:
        raise ValueError("SAM, U-Net and score must share a projected CRS")
    if not crs.is_projected or not np.isclose(crs.linear_units_factor[1], 1):
        raise ValueError("Projected metre coordinates are required")
    if not sam.geometry.is_valid.all() or not unet.geometry.is_valid.all():
        raise ValueError("Repair invalid source geometries before consolidation")
    geoms, rep, winners, counts = representatives(sam, unet, threshold)
    ns, n = len(sam), len(geoms)
    ids = np.concatenate((sam.get("log_id", np.arange(1, ns + 1)), unet["poly_id"])).astype("int64")
    scores = np.concatenate((np.full(ns, np.nan), unet["p_mean"].to_numpy()))
    n_sam = np.bincount(rep[:ns], minlength=n)
    n_unet = np.bincount(rep[ns:], minlength=n)
    fields = dict(
        cid="int64",
        source="str:8",
        src_id="int64",
        n_sam="int64",
        n_unet="int64",
        area_m2="float",
        perim_m="float",
        mbg_len_m="float",
        mbg_wid_m="float",
        lw_ratio="float",
        compact="float",
        rect_fill="float",
        p_mean="float",
    )
    stats = dict(skeleton=0, axis=0, missing=0)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".combined-logs-", dir=output_dir.parent) as tmp:
        work = Path(tmp) / "products"
        work.mkdir()
        with (work / "dedup_links.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["removed_source", "removed_id", "kept_source", "kept_id", "combined_id"]
            )
            for i in np.flatnonzero(rep != np.arange(n)):
                j = rep[i]
                writer.writerow(
                    [
                        "SAM" if i < ns else "UNET",
                        int(ids[i]),
                        "SAM" if j < ns else "UNET",
                        int(ids[j]),
                        int(j + 1),
                    ]
                )
        with ExitStack() as stack:
            polygons = stack.enter_context(
                fiona.open(
                    work / "polygons.shp",
                    "w",
                    driver="ESRI Shapefile",
                    crs_wkt=crs.to_wkt(),
                    encoding="UTF-8",
                    schema={"geometry": "Polygon", "properties": fields},
                )
            )
            lines = stack.enter_context(
                fiona.open(
                    work / "centerlines.shp",
                    "w",
                    driver="ESRI Shapefile",
                    crs_wkt=crs.to_wkt(),
                    encoding="UTF-8",
                    schema={
                        "geometry": "LineString",
                        "properties": {
                            "cid": "int64",
                            "source": "str:8",
                            "method": "str:12",
                            "line_m": "float",
                        },
                    },
                )
            )
            for start in range(0, len(winners), 10000):
                idx = winners[start : start + 10000]
                geom = geoms[idx]
                rect = shapely.minimum_rotated_rectangle(geom)
                xy = shapely.get_coordinates(rect).reshape((-1, 5, 2))
                sides = np.linalg.norm(np.diff(xy, axis=1), axis=2)
                lengths, widths = sides.max(axis=1), sides.min(axis=1)
                areas, perims = shapely.area(geom), shapely.length(geom)
                axes = axis_lines(geom)
                polys, line_records = [], []
                for k, i in enumerate(idx):
                    g = geom[k]
                    multi = g if g.geom_type == "MultiPolygon" else MultiPolygon([g])
                    source = "SAM" if i < ns else "UNET"
                    props = dict(
                        cid=int(i + 1),
                        source=source,
                        src_id=int(ids[i]),
                        n_sam=int(n_sam[i]),
                        n_unet=int(n_unet[i]),
                        area_m2=float(areas[k]),
                        perim_m=float(perims[k]),
                        mbg_len_m=float(lengths[k]),
                        mbg_wid_m=float(widths[k]),
                        lw_ratio=float(lengths[k] / max(widths[k], 1e-12)),
                        compact=float(4 * np.pi * areas[k] / max(perims[k] ** 2, 1e-12)),
                        rect_fill=float(areas[k] / max(rect[k].area, 1e-12)),
                        p_mean=float(scores[i]) if np.isfinite(scores[i]) else None,
                    )
                    polys.append({"geometry": mapping(multi), "properties": props})
                    line = None
                    if areas[k] > 20 * res**2:
                        try:
                            line = skeleton_line(g, res)
                        except ImportError:
                            pass
                    method = "skeleton" if line is not None else "axis"
                    if line is None:
                        line = multiline(axes[k])
                    if line is None or line.is_empty or line.length <= 0:
                        stats["missing"] += 1
                    else:
                        stats[method] += 1
                        line_records.append(
                            {
                                "geometry": mapping(line),
                                "properties": {
                                    "cid": int(i + 1),
                                    "source": source,
                                    "method": method,
                                    "line_m": float(line.length),
                                },
                            }
                        )
                polygons.writerecords(polys)
                lines.writerecords(line_records)
        report = dict(
            threshold=threshold,
            sam_input=ns,
            unet_input=len(unet),
            combined=len(winners),
            kept_sam=int((winners < ns).sum()),
            kept_unet=int((winners >= ns).sum()),
            centerlines=stats,
            **counts,
            rule="Largest original polygon in each overlap group; U-Net wins exact ties.",
        )
        (work / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        work.rename(output_dir)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam", required=True, type=Path)
    parser.add_argument("--unet", required=True, type=Path)
    parser.add_argument("--score", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(combine_logs(args.sam, args.unet, args.score, args.output), indent=2))


if __name__ == "__main__":
    main()
