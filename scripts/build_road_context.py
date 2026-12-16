"""Build a review-only road buffer on a wood probability raster's grid.

Example: python build_road_context.py --probability wood.tif --roads roads.gpkg --layer roads --output new_folder
"""
import argparse
import json
from pathlib import Path

import fiona
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.windows import Window, bounds as window_bounds
from rasterio.warp import transform_bounds
from shapely.geometry import box, mapping, shape
from shapely.ops import transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probability", required=True, type=Path)
    parser.add_argument("--roads", required=True, type=Path)
    parser.add_argument("--layer")
    parser.add_argument("--buffer-m", type=float, default=5.0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.buffer_m) or args.buffer_m <= 0:
        parser.error("--buffer-m must be a positive distance in metres")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be new or empty")
    args.output.mkdir(parents=True, exist_ok=True)

    with rasterio.open(args.probability) as src, fiona.open(args.roads, layer=args.layer) as roads:
        tr = src.transform
        if (not src.crs or not src.crs.is_projected
                or abs(src.crs.linear_units_factor[1] - 1) > 1e-6
                or abs(tr.b) + abs(tr.d) > 1e-10 or tr.a <= 0 or tr.e >= 0):
            raise ValueError("Probability must use a north-up projected grid in metres")
        if not roads.crs_wkt and not roads.crs:
            raise ValueError("Road layer requires a CRS")
        road_crs = roads.crs_wkt or roads.crs
        project = Transformer.from_crs(road_crs, src.crs, always_xy=True).transform
        to_wgs = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True).transform
        extent = box(*src.bounds)
        search = extent.buffer(args.buffer_m)
        query_bounds = transform_bounds(src.crs, road_crs, *search.bounds, densify_pts=21)
        lines, buffers = [], []
        for feature in roads.filter(bbox=query_bounds):
            if not feature["geometry"]:
                continue
            geom = transform(project, shape(feature["geometry"]))
            if geom.geom_type not in ("LineString", "MultiLineString") or not geom.intersects(search):
                continue
            clipped = geom.intersection(search)
            buf = geom.buffer(args.buffer_m).intersection(extent)
            if buf.is_empty:
                continue
            props = {str(k): v for k, v in dict(feature["properties"]).items()
                     if v is None or isinstance(v, (str, int, float, bool))}
            lines.append({"type": "Feature", "geometry": mapping(transform(to_wgs, clipped)),
                          "properties": props})
            buffers.append(buf)
        profile = dict(driver="GTiff", width=src.width, height=src.height, count=1,
                       dtype="uint8", crs=src.crs, transform=tr, nodata=255,
                       tiled=True, compress="deflate", BIGTIFF="IF_SAFER")
        road_pixels = valid_pixels = 0
        with rasterio.open(args.output / "road_buffer_mask.tif", "w", **profile) as dst:
            dst.set_band_description(1, "Mapped road buffer: 1 inside, 0 outside, 255 nodata")
            for row in range(0, src.height, 512):
                for col in range(0, src.width, 512):
                    win = Window(col, row, min(512, src.width-col), min(512, src.height-row))
                    tile_box = box(*window_bounds(win, tr))
                    hits = [mapping(g) for g in buffers if g.intersects(tile_box)]
                    tile = (rasterize(hits, out_shape=(int(win.height), int(win.width)),
                                      transform=src.window_transform(win), fill=0, dtype="uint8")
                            if hits else np.zeros((int(win.height), int(win.width)), dtype="uint8"))
                    valid = ~np.ma.getmaskarray(src.read(1, window=win, masked=True))
                    valid &= np.isfinite(src.read(1, window=win))
                    road_pixels += int(np.count_nonzero((tile == 1) & valid))
                    valid_pixels += int(valid.sum())
                    tile[~valid] = 255
                    dst.write(tile, 1, window=win)
        for name, features in (
            ("road_centerlines.geojson", lines),
            ("road_buffers.geojson", [{"type": "Feature", "geometry": mapping(transform(to_wgs, g)),
                                       "properties": {"buffer_m": args.buffer_m}} for g in buffers]),
        ):
            (args.output / name).write_text(json.dumps({"type": "FeatureCollection", "features": features}),
                                            encoding="utf-8")
        report = dict(probability=str(args.probability), roads=str(args.roads), layer=args.layer,
                      buffer_m=args.buffer_m, mapped_segments=len(lines),
                      valid_pixels=valid_pixels, road_pixels=road_pixels,
                      interpretation="Mapped-road context only. Unmapped roads may be present. "
                                     "No wood scores were changed.")
        if not lines:
            report["warning"] = "No mapped road segments intersect the buffered raster extent. This mask cannot identify roads."
        (args.output / "road_context_report.json").write_text(json.dumps(report, indent=2)+"\n",
                                                               encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
