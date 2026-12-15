"""Render a matched, georeferenced Lubrecht label-refinement figure."""
import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from pyproj import Transformer

SITE = "Lubrecht_RGB"
CRS = "EPSG:26912"
CENTER = (314719.225, 5196682.738)
WIDTH, HEIGHT = 50, 24
NX, NY = 1200, 576
BOUNDS = (CENTER[0]-WIDTH/2, CENTER[1]-HEIGHT/2,
          CENTER[0]+WIDTH/2, CENTER[1]+HEIGHT/2)
TRANSFORM = from_bounds(*BOUNDS, NX, NY)
EXTENT = (0, WIDTH, 0, HEIGHT)
SCORES = LinearSegmentedColormap.from_list(
    "wood_score", ["#fff9a6", "#f7d450", "#d98124", "#a33b14", "#67150d"])
RED, CYAN, ORANGE, EXCLUDED = "#e62824", "#00e5e5", "#ff8b22", "#b544dc"


def read_raster(path, bands=1, continuous=False):
    with rasterio.open(path) as src:
        destination = np.full((bands, NY, NX), np.nan, dtype="float32")
        for band in range(bands):
            reproject(rasterio.band(src, band+1), destination[band],
                      src_transform=src.transform, src_crs=src.crs,
                      dst_transform=TRANSFORM, dst_crs=CRS, dst_nodata=np.nan,
                      resampling=Resampling.bilinear if continuous else Resampling.nearest)
    return destination if bands > 1 else destination[0]


def vector_segments(path, boundary=False):
    frame = gpd.read_file(path, bbox=BOUNDS)
    if frame.crs is None:
        raise ValueError(f"Missing CRS for {path}")
    if frame.crs.to_string() != CRS:
        frame = frame.to_crs(CRS)
    segments = []
    def add(geom):
        if geom is None or geom.is_empty:
            return
        if geom.geom_type in ("Polygon", "MultiPolygon"):
            add(geom.boundary)
        elif geom.geom_type in ("LineString", "LinearRing"):
            xy = np.asarray(geom.coords)
            segments.append(xy[:, :2] - np.array(BOUNDS[:2]))
        elif hasattr(geom, "geoms"):
            for part in geom.geoms:
                add(part)
    for geom in frame.geometry:
        add(geom.boundary if boundary and geom is not None else geom)
    return segments


def render(root, out):
    PILOT = root / "02_pipeline/RGB_Label_Refinement_Pilot_20261213_v3" / SITE
    SECTION = root / "07_section_refinement_blended_20261214" / SITE
    REFINED = root / "09_rgb_distribution_label_refinement_20261215" / SITE
    PROB = root / "24_matched_pixel_comparison_20261215/final_probability_rasters" / SITE / "wood_probability_blended.tif"
    SAM = root / "02_pipeline" / SITE / "SAM/deadwood/logs_merged.shp"
    out.mkdir(parents=True, exist_ok=True)
    rgb = np.moveaxis(read_raster(PILOT/"input_rgb_pilot.tif", 3, True), 0, -1)
    if not np.isfinite(rgb).all():
        raise ValueError("The selected window extends outside the pilot image")
    rgb = np.clip(rgb / 255, 0, 1)
    grown = read_raster(PILOT/"region_grown_candidate_labels.tif")
    sections = read_raster(SECTION/"labels_full.tif")
    proxy = read_raster(REFINED/"candidate_rgb_score.tif", continuous=True)
    refined = read_raster(REFINED/"labels_full.tif")
    strict = read_raster(REFINED/"labels_shape_pass_full.tif")
    probability = read_raster(PROB, continuous=True)
    sam = vector_segments(SAM, boundary=True)
    merged = vector_segments(SECTION/"raw_merged_polygons.gpkg", boundary=True)
    lines = vector_segments(SECTION/"raw_centerlines.gpkg")

    fig = plt.figure(figsize=(22, 14), dpi=100, facecolor="white")
    fig.text(.035, .964, "Lubrecht  |  SAM label refinement and U-Net prediction",
             fontsize=25, weight="bold", color="#182a37", va="top")
    fig.text(.035, .926,
             "Matched 50 × 24 m window  •  46.897828° N, 113.432499° W  •  NAD83 / UTM 12N",
             fontsize=13, color="#425661", va="top")
    grid = fig.add_gridspec(3, 3, left=.025, right=.975, bottom=.135, top=.885,
                            wspace=.045, hspace=.20)
    axes = [fig.add_subplot(grid[r, c]) for r in range(3) for c in range(3)]
    titles = [
        "(a) Original RGB",
        "(b) Selected SAM polygons",
        "(c) Exact merge and centerlines",
        "(d) Constrained region growth",
        "(e) Screened section labels",
        "(f) RGB proxy score",
        "(g) RGB-refined wood labels",
        "(h) Strict shape-pass labels",
        "(i) U-Net wood score",
    ]
    for ax, title in zip(axes, titles):
        ax.imshow(rgb, extent=EXTENT, origin="upper", interpolation="nearest")
        ax.set(xlim=(0, WIDTH), ylim=(0, HEIGHT), xticks=[], yticks=[])
        ax.set_title(title, loc="left", fontsize=16, fontweight="bold",
                     color="#182a37", pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)

    def outlines(ax, segments, color, width):
        ax.add_collection(LineCollection(segments, colors=color, linewidths=width,
                                         clip_on=True))

    def wood(ax, array, previous=None):
        rgba = np.zeros((NY, NX, 4), dtype="float32")
        if previous is not None:
            rgba[(previous == 1) & (array != 1)] = (.71, .20, .86, .76)
        rgba[array == 1] = (1, .48, .06, .78)
        ax.imshow(rgba, extent=EXTENT, origin="upper", interpolation="nearest")

    outlines(axes[1], sam, RED, 1.0)
    outlines(axes[2], merged, RED, 1.0)
    outlines(axes[2], lines, CYAN, 1.0)
    wood(axes[3], grown)
    wood(axes[4], sections, grown)
    wood(axes[6], refined, sections)
    wood(axes[7], strict, refined)
    # The proxy exists within the candidate regions. Scores outside them are transparent.
    axes[5].imshow(np.ma.masked_invalid(proxy),
                   extent=EXTENT, origin="upper", cmap=SCORES, norm=Normalize(0, 1),
                   alpha=.88, interpolation="nearest")
    axes[8].imshow(np.ma.masked_invalid(probability), extent=EXTENT, origin="upper",
                   cmap=SCORES, norm=Normalize(0, 1), interpolation="nearest")
    # Scale bar in the same ground coordinate system as every panel.
    ax = axes[0]
    ax.plot([2, 12], [2, 2], color="black", lw=5, solid_capstyle="butt")
    ax.plot([2, 12], [2, 2], color="white", lw=2.5, solid_capstyle="butt")
    ax.text(7, 2.8, "10 m", color="white", fontsize=11, ha="center",
            bbox=dict(facecolor="#1b2832", alpha=.65, edgecolor="none", pad=1.5))

    handles = [
        Line2D([0], [0], color=RED, lw=2.5, label="Polygon boundary"),
        Line2D([0], [0], color=CYAN, lw=2.5, label="Unsmoothed centerline"),
        Patch(facecolor=ORANGE, alpha=.78, label="Retained wood label"),
        Patch(facecolor=EXCLUDED, alpha=.76, label="Prior label not retained"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.032, .068),
               ncol=4, frameon=False, fontsize=11, handlelength=1.8, columnspacing=1.1)
    cax = fig.add_axes([.715, .083, .18, .013])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=SCORES), cax=cax,
                      orientation="horizontal", ticks=[0, .5, 1])
    cb.ax.tick_params(labelsize=10, length=2)
    fig.text(.715, .105, "Score scale for (f) and (i)", fontsize=11, color="#425661")
    fig.text(.035, .031,
             "U-Net in (i) uses the RGB-refined labels in (g). The strict screen in (h) is an alternative training set.",
             fontsize=12, color="#425661")
    png, pdf = out/"Lubrecht_SAM_refinement_workflow.png", out/"Lubrecht_SAM_refinement_workflow.pdf"
    fig.savefig(png, dpi=100, facecolor="white")
    fig.savefig(pdf, dpi=160, facecolor="white")
    plt.close(fig)
    lon, lat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(*CENTER)
    metadata = dict(site=SITE, crs=CRS, center_utm=list(CENTER),
                    center_longitude_latitude=[lon, lat], bounds_utm=list(BOUNDS),
                    width_m=WIDTH, height_m=HEIGHT, png_pixels=[2200, 1400],
                    source_layers=[p.relative_to(root).as_posix() for p in (PILOT/"input_rgb_pilot.tif", SAM,
                        SECTION/"raw_merged_polygons.gpkg", SECTION/"raw_centerlines.gpkg",
                        PILOT/"region_grown_candidate_labels.tif", SECTION/"labels_full.tif",
                        REFINED/"candidate_rgb_score.tif", REFINED/"labels_full.tif",
                        REFINED/"labels_shape_pass_full.tif", PROB)],
                    note="Center uses the coordinate shown in the supplied identify screenshot. "
                         "The 50 × 24 m footprint is illustrative. Raster resampling and line widths "
                         "are for display. Scores are uncalibrated. The strict screen is an alternative.")
    (out/"window_and_sources.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print(f"Created {png} and {pdf}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True, help="Root of the study products")
    parser.add_argument("--output", type=Path, required=True, help="Figure output directory")
    args = parser.parse_args()
    render(args.study_root, args.output)


if __name__ == "__main__":
    main()
