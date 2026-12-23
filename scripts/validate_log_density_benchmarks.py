"""Validate exported log-density benchmark grids and candidate layers."""

import argparse
import csv
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "index.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    results = []
    for row in rows:
        folder = root / row["folder"]
        with (
            rasterio.open(folder / "rgb.tif") as rgb,
            rasterio.open(folder / "wood_score.tif") as score,
            rasterio.open(folder / "wood_probability_classes_jenks.tif") as classes,
        ):
            if any(
                (r.crs, r.transform, r.shape) != (score.crs, score.transform, score.shape)
                for r in (rgb, classes)
            ):
                raise ValueError(f"Grid mismatch: {folder}")
            values = score.read(1, masked=True)
            valid = ~np.ma.getmaskarray(values) & np.isfinite(np.ma.filled(values, np.nan))
            raw = (np.ma.filled(values, 0) > 0.5) & valid
            pools = gpd.read_file(folder / "deadwood_pools_UNet.shp")
            logs = gpd.read_file(folder / "logs_Unet.shp")
            if any(x.crs != score.crs for x in (pools, logs)):
                raise ValueError(f"Vector CRS mismatch: {folder}")
            if len(logs) and not set(logs.poly_id).issubset(set(pools.poly_id)):
                raise ValueError(f"Log IDs outside pools: {folder}")
            mask = (
                rasterize(
                    ((g, 1) for g in pools.geometry),
                    out_shape=score.shape,
                    transform=score.transform,
                    dtype="uint8",
                ).astype(bool)
                if len(pools)
                else np.zeros(score.shape, dtype=bool)
            )
            mismatch = int(((mask ^ raw) & valid).sum())
            if mismatch:
                raise ValueError(f"Pool/score mismatch: {folder}: {mismatch} pixels")
            for name in (
                "sam_logs.shp",
                "sam_centerlines.shp",
                "logs_Unet_centerlines.shp",
                "combined_logs.shp",
                "combined_centerlines.shp",
            ):
                frame = gpd.read_file(folder / name)
                if frame.crs != score.crs:
                    raise ValueError(f"Vector CRS mismatch: {folder / name}")
            codes = set(np.unique(classes.read(1)).tolist())
            if not codes.issubset({0, 1, 2, 3, 255}):
                raise ValueError(f"Unexpected class codes: {folder}: {codes}")
            results.append(
                dict(
                    site=row["site"],
                    region=row["region"],
                    pools=len(pools),
                    unet_logs=len(logs),
                    pool_score_mismatch_pixels=mismatch,
                    class_codes=sorted(codes),
                )
            )
        print("Validated", row["site"], row["region"], flush=True)
    for site in sorted({r["site"] for r in rows}):
        subset = sorted(
            (r for r in rows if r["site"] == site),
            key=lambda r: ("low", "medium", "high").index(r["region"]),
        )
        counts = [int(r["candidate_count"]) for r in subset]
        if len(counts) != 3 or not counts[0] < counts[1] < counts[2]:
            raise ValueError(f"Density strata not distinct: {site}: {counts}")
    (root / "validation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
