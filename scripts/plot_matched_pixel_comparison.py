"""Render matched 250 m U-Net score comparisons for the study windows."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject

ROOT = OUT = None
IMAGES = {
    "Lubrecht_RGB": "Lubrecht/Lubrecht_RGB.tif",
    "Sycan_Grass": "Sycan_Grass/Sycan_Grass_rgb_uint8.tif",
    "TH_A": "TH_A/TH_A_rgb_uint8.tif",
    "5cd": "5cd/5cd_rgb_uint8.tif",
    "6b3": "6b3/6b3_rgb_uint8.tif",
}


def render(site):
    folder = OUT / "windows" / site
    meta = json.loads((folder / "window.json").read_text(encoding="utf-8"))
    bounds = meta["bounds"]
    n = 1000
    transform = from_bounds(*bounds, n, n)
    def warp(path, bands):
        result = np.full((bands,n,n), np.nan, dtype="float32")
        with rasterio.open(path) as src:
            for b in range(bands):
                reproject(rasterio.band(src,b+1), result[b], src_transform=src.transform,
                          src_crs=src.crs, dst_transform=transform, dst_crs=meta["crs"],
                          dst_nodata=np.nan, resampling=Resampling.average)
        return result
    rgb = np.moveaxis(warp(ROOT / "01_inputs" / IMAGES[site], 3), 0, -1)
    if np.nanmax(rgb) > 1.5:
        rgb /= 255
    rgb = np.nan_to_num(rgb).clip(0,1)
    fig, axes = plt.subplots(2,2,figsize=(10,10),layout="constrained")
    axes[0,0].imshow(rgb)
    axes[0,0].set_title("Original RGB")
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#dddddd")
    for ax, model in zip(list(axes.flat)[1:], ("section", "distribution", "strict")):
        a = warp(folder / (model + "_probability.tif"), 1)[0]
        ax.imshow(np.ma.masked_invalid(a), cmap=cmap, norm=Normalize(0,1))
        ax.set_title(model.capitalize() + " U-Net")
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap=cmap), ax=list(axes.flat),
                 shrink=.75, label="Wood score")
    fig.suptitle(site + " · matched 250 m window")
    fig.savefig(folder / "matched_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path)
    args = parser.parse_args()
    ROOT = args.study_root.resolve()
    OUT = args.comparison_dir.resolve() if args.comparison_dir else ROOT / "24_matched_pixel_comparison_20261215"
    for site in IMAGES:
        if (OUT / "windows" / site / "metrics.json").exists():
            render(site)
            print("Rendered", site, flush=True)
