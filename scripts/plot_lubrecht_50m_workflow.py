"""Create a matched 50 m Lubrecht workflow illustration from actual study products."""
from pathlib import Path
import argparse
import json
import math

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import rasterio
from scipy.ndimage import binary_dilation
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import reproject

SITE = "Lubrecht_RGB"
OUT = PILOT = SEC = DIST = PROBS = None


def select_bounds():
    # A deliberately illustrative window, selected from the pilot label products.
    with rasterio.open(DIST / "labels_shape_pass_full.tif") as src:
        h, w = math.ceil(src.height * abs(src.transform.e)), math.ceil(src.width * abs(src.transform.a))
        # Use nearest labels for class membership to avoid averaging categorical values.
        a = src.read(1, out_shape=(h, w), resampling=Resampling.nearest)
        with rasterio.open(DIST / "labels_full.tif") as d:
            b = d.read(1, out_shape=(h, w), resampling=Resampling.nearest)
        best = None
        for r in range(0, h-50+1, 5):
            for c in range(0, w-50+1, 5):
                n = int(np.count_nonzero(a[r:r+50,c:c+50] == 1))
                m = int(np.count_nonzero(b[r:r+50,c:c+50] == 1))
                # Require examples of both versions and avoid selecting a single tiny patch.
                score = min(n, 0.5*m) if m else 0
                if best is None or score > best[0]:
                    best = (score, r, c, n, m)
        if not best or best[0] <= 0:
            raise ValueError("No suitable illustrative window")
        _, r, c, n, m = best
        x = src.bounds.left + c * (src.bounds.right - src.bounds.left)/w
        y = src.bounds.top - r * (src.bounds.top - src.bounds.bottom)/h
        return (x, y-50, x+50, y), src.crs, dict(preview_strict_cells=n, preview_distribution_cells=m)


def warp(path, bounds, crs, bands=1, categorical=False, n=1000):
    transform = from_bounds(*bounds, n, n)
    with rasterio.open(path) as src:
        dst = np.full((bands,n,n), np.nan, dtype=np.float32)
        for i in range(bands):
            reproject(rasterio.band(src, i+1), dst[i], src_transform=src.transform,
                      src_crs=src.crs, dst_transform=transform, dst_crs=crs,
                      dst_nodata=np.nan,
                      resampling=Resampling.nearest if categorical else Resampling.bilinear)
    return dst if bands > 1 else dst[0]


def outlines(path, bounds, crs, n=1000, lines=False):
    g = gpd.read_file(path, bbox=bounds)
    if g.crs != crs:
        g = g.to_crs(crs)
    geoms = list(g.geometry if lines else g.geometry.boundary)
    if not geoms:
        return np.zeros((n,n), dtype=bool)
    return rasterize(((geom, 1) for geom in geoms if geom is not None and not geom.is_empty),
                     out_shape=(n,n), transform=from_bounds(*bounds,n,n), fill=0,
                     all_touched=True, dtype="uint8").astype(bool)


def main():
    global OUT, PILOT, SEC, DIST, PROBS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bounds", nargs=4, type=float, metavar=("LEFT", "BOTTOM", "RIGHT", "TOP"))
    parser.add_argument("--crs", default="EPSG:26912", help="CRS for explicit bounds")
    args = parser.parse_args()
    root = args.study_root.resolve()
    OUT = args.output_dir or root / "24_matched_pixel_comparison_20261215" / "manuscript"
    PILOT = root / "02_pipeline/RGB_Label_Refinement_Pilot_20261213_v3" / SITE
    SEC = root / "07_section_refinement_blended_20261214" / SITE
    DIST = root / "09_rgb_distribution_label_refinement_20261215" / SITE
    PROBS = [root / f / SITE / "wood_probability_blended.tif" for f in (
        "07_section_refinement_blended_20261214", "12_distribution_unet_full_20261214",
        "11_strict_shape_unet_20261214")]
    OUT.mkdir(parents=True, exist_ok=True)
    if args.bounds:
        bounds, crs, selection = tuple(args.bounds), rasterio.crs.CRS.from_string(args.crs), {"explicit_bounds": True}
        if abs((bounds[2]-bounds[0])-50) > .01 or abs((bounds[3]-bounds[1])-50) > .01:
            raise ValueError("Explicit bounds must describe a 50 m by 50 m window")
        with rasterio.open(PILOT / "input_rgb_pilot.tif") as src:
            if crs != src.crs:
                raise ValueError("Explicit bounds must use the pilot CRS")
    else:
        bounds, crs, selection = select_bounds()
    rgb = np.moveaxis(warp(PILOT / "input_rgb_pilot.tif", bounds, crs, bands=3), 0, -1)
    if np.nanmax(rgb) > 1.5:
        rgb = rgb/255
    rgb = np.nan_to_num(rgb).clip(0,1)
    growth = warp(PILOT / "region_grown_candidate_labels.tif", bounds, crs, categorical=True) == 1
    section = warp(SEC / "labels_full.tif", bounds, crs, categorical=True) == 1
    dist = warp(DIST / "labels_full.tif", bounds, crs, categorical=True) == 1
    strict = warp(DIST / "labels_shape_pass_full.tif", bounds, crs, categorical=True) == 1
    outline = outlines(SEC / "raw_merged_polygons.gpkg", bounds, crs)
    center = outlines(SEC / "raw_centerlines.gpkg", bounds, crs, lines=True)
    pred = [warp(p, bounds, crs) for p in PROBS]
    fig, axes = plt.subplots(3,3,figsize=(12,12), layout="constrained")
    extent=(0,50,0,50)
    for ax in axes.flat:
        ax.imshow(rgb, extent=extent)
        ax.set_xticks([]); ax.set_yticks([])
    titles = ["(a) Original RGB", "(b) Merged polygons and centerlines",
              "(c) Initial constrained growth", "(d) Section labels",
              "(e) RGB-refined labels", "(f) Strict shape-pass labels",
              "(g) Section U-Net", "(h) Distribution U-Net", "(i) Strict U-Net"]
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, fontsize=11, loc="left")
    def overlay(ax, mask, color, alpha=0.8):
        layer = np.zeros((*mask.shape,4), dtype=np.float32)
        layer[mask,:3] = color
        layer[mask,3] = alpha
        ax.imshow(layer, extent=extent)
    # Widen strokes for print display only. Source geometry remains unchanged.
    overlay(axes.flat[1], binary_dilation(outline, iterations=2), (1,0.22,0.10))
    overlay(axes.flat[1], binary_dilation(center, iterations=1), (0.1,1,0.9))
    for ax, mask in zip(list(axes.flat)[2:6], [growth,section,dist,strict]):
        overlay(ax, mask, (1,0.5,0.05))
    cmap=plt.get_cmap("magma")
    for ax, a in zip(list(axes.flat)[6:], pred):
        ax.imshow(np.ma.masked_less(a, .10), extent=extent, cmap=cmap,
                  norm=Normalize(0,1), alpha=.8)
    axes.flat[0].plot([2,12],[2,2],color="white",linewidth=3)
    axes.flat[0].text(7,3.5,"10 m",color="white",ha="center",fontsize=9)
    fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap=cmap),
                 ax=list(axes.flat)[6:], shrink=.75, label="U-Net wood score")
    fig.savefig(OUT / "Lubrecht_50m_workflow.png", dpi=250)
    plt.close(fig)
    info=dict(site=SITE, bounds=list(bounds), crs=crs.to_string(), size_m=[50,50],
              selection=selection, note="Illustrative high-label-density pilot window. "
              "Red boundaries and cyan centerlines in panel b. Orange shows wood labels in c-f. "
              "Boundary and line strokes are widened for display only. "
              "Scores below 0.10 are transparent in g-i for display. Models were trained on pilot data.")
    (OUT / "Lubrecht_50m_window.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print("Created Lubrecht 50 m workflow figure", flush=True)


if __name__ == "__main__":
    main()
