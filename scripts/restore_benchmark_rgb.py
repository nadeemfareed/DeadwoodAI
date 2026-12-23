"""Restore RGB benchmark clips from aligned original mosaics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from deadwoodai.assessment.clips import _write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path, help="Sites with site and rgb fields")
    args = parser.parse_args()
    root = args.root.resolve()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    rgb_paths = {
        s["site"]: (args.config.resolve().parent / s["rgb"]).resolve() for s in config["sites"]
    }
    with (root / "index.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        folder = root / row["folder"]
        target = folder / "rgb.tif"
        if target.exists():
            continue
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        win = Window(*meta["score_window"])
        with (
            rasterio.open(rgb_paths[row["site"]]) as rgb,
            rasterio.open(folder / "wood_score.tif") as score,
        ):
            if (
                rgb.crs != score.crs
                or rgb.window_transform(win) != score.transform
                or (int(win.height), int(win.width)) != score.shape
                or rgb.count < 3
            ):
                raise ValueError(f"RGB grid does not match benchmark: {row['site']}")
            values = score.read(1, masked=True)
            valid = ~np.ma.getmaskarray(values) & np.isfinite(np.ma.filled(values, np.nan))
            _write(target, rgb.read([1, 2, 3], window=win), score.crs, score.transform, mask=valid)
        print("Restored", target, flush=True)


if __name__ == "__main__":
    main()
