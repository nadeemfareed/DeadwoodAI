"""Render an eight-panel Lubrecht label-refinement detail figure."""
import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import array_bounds
from rasterio.warp import reproject, Resampling
from rasterio.windows import from_bounds
from pyproj import Transformer

SITE = "Lubrecht_RGB"
CENTER = (314711.511, 5196667.141)
SIZE = 20
CRS = "EPSG:26912"
SCORE_CMAP = LinearSegmentedColormap.from_list(
    "wood_score", ["#fff9a6", "#f7d450", "#d98124", "#a33b14", "#67150d"])


def raster_on_grid(path, shape, transform, crs):
    with rasterio.open(path) as src:
        out = np.full(shape, np.nan, dtype="float32")
        reproject(rasterio.band(src, 1), out, src_transform=src.transform,
                  src_crs=src.crs, dst_transform=transform, dst_crs=crs,
                  dst_nodata=np.nan, resampling=Resampling.nearest)
    return out


def vectors(path, bounds, crs):
    frame = gpd.read_file(path, bbox=bounds)
    if frame.crs is None or frame.crs != crs:
        raise ValueError(f"Vector CRS must match the image: {path}")
    return frame.geometry


def boundary_segments(geometries, left, bottom):
    segments = []
    def add(geom):
        if geom is None or geom.is_empty:
            return
        if geom.geom_type in ("Polygon", "MultiPolygon"):
            add(geom.boundary)
        elif geom.geom_type in ("LineString", "LinearRing"):
            segments.append(np.asarray(geom.coords)[:, :2] - [left, bottom])
        elif hasattr(geom, "geoms"):
            for part in geom.geoms:
                add(part)
    for geometry in geometries:
        add(geometry)
    return segments


def indices(rgb):
    r, g, b = rgb
    total = r+g+b
    exg = (2*g-r-b) / np.maximum(total, 1e-6)
    vari = np.divide(g-r, g+r-b, out=np.zeros_like(g), where=np.abs(g+r-b) > 1e-6)
    ngbdi = np.divide(g-b, g+b, out=np.zeros_like(g), where=g+b > 1e-6)
    return exg, np.clip(vari, -1, 1), ngbdi


def render(root, output, center=CENTER):
    pilot = root / "02_pipeline/RGB_Label_Refinement_Pilot_20261213_v3" / SITE
    section = root / "07_section_refinement_blended_20261214" / SITE
    refined = root / "09_rgb_distribution_label_refinement_20261215" / SITE
    sam_path = root / "02_pipeline" / SITE / "SAM/deadwood/logs_merged.shp"
    prob_path = root / "24_matched_pixel_comparison_20261215/final_probability_rasters" / SITE / "wood_probability_blended.tif"
    output.mkdir(parents=True, exist_ok=True)
    with rasterio.open(pilot / "input_rgb_pilot.tif") as src:
        requested = (center[0]-SIZE/2, center[1]-SIZE/2,
                     center[0]+SIZE/2, center[1]+SIZE/2)
        window = from_bounds(*requested, transform=src.transform).round_offsets().round_lengths()
        if (window.col_off < 0 or window.row_off < 0 or
                window.col_off+window.width > src.width or
                window.row_off+window.height > src.height):
            raise ValueError("The requested window extends outside the pilot")
        rgb = src.read((1, 2, 3), window=window).astype("float32") / 255
        transform, crs = src.window_transform(window), src.crs
        if crs.to_string() != CRS:
            raise ValueError(f"Expected {CRS}")
    shape = rgb.shape[1:]
    bounds = array_bounds(*shape, transform)
    left, bottom, right, top = bounds
    extent = (0, right-left, 0, top-bottom)
    image = np.moveaxis(rgb, 0, -1)
    def read(path):
        return raster_on_grid(path, shape, transform, crs)

    grown = read(pilot / "region_grown_candidate_labels.tif") == 1
    score = read(refined / "candidate_rgb_score.tif")
    labels = read(refined / "labels_train.tif")
    probability = read(prob_path)
    sam = vectors(sam_path, bounds, crs)
    merged_lines = vectors(section / "raw_centerlines.gpkg", bounds, crs)
    kept = vectors(section / "retained_sections.gpkg", bounds, crs)
    kept_lines = vectors(section / "retained_centerlines.gpkg", bounds, crs)
    line_mask = rasterize(((g, 1) for g in kept_lines if g is not None and not g.is_empty),
                          out_shape=shape, transform=transform, fill=0, dtype="uint8") == 1
    seed = np.isfinite(score) & line_mask & (score >= .35)
    retained = labels == 1
    if not retained.any() or not np.isfinite(score).any():
        raise ValueError("The window has no refined training labels or proxy scores")
    exg, vari, ngbdi = indices(rgb)

    # Four square panels per row. The only text in the figure is the panel letters.
    fig = plt.figure(figsize=(22, 14), dpi=100, facecolor="white")
    axes = []
    for i in range(8):
        row, col = divmod(i, 4)
        x, y = 22+542*col, 159+546*(1-row)
        ax = fig.add_axes([x/2200, y/1400, 530/2200, 530/1400])
        ax.set_axis_off()
        ax.set(xlim=extent[:2], ylim=extent[2:])
        axes.append(ax)
    def base(ax):
        ax.imshow(image, extent=extent, origin="upper", interpolation="nearest")
    def lines(ax, geometry, color, width):
        ax.add_collection(LineCollection(boundary_segments(geometry, left, bottom),
                                         colors=color, linewidths=width, clip_on=True))
    def overlay(ax, mask, color, alpha):
        layer = np.zeros((*shape, 4), dtype="float32")
        layer[mask, :3] = matplotlib.colors.to_rgb(color)
        layer[mask, 3] = alpha
        ax.imshow(layer, extent=extent, origin="upper", interpolation="nearest")

    base(axes[0])
    lines(axes[0], sam, "#ff342d", .85)
    lines(axes[0], merged_lines, "#00e6e6", .9)
    base(axes[1])
    overlay(axes[1], grown, "#ff8b22", .68)
    lines(axes[1], [g.boundary for g in kept if g is not None], "#00e6e6", 1.)
    for ax, values, vmax in zip(axes[2:5], (exg, vari, ngbdi), (.4, .5, .4)):
        ax.imshow(values, extent=extent, origin="upper", cmap="BrBG",
                  norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax), interpolation="nearest")
    base(axes[5])
    axes[5].imshow(np.ma.masked_invalid(score), extent=extent, origin="upper",
                   cmap=SCORE_CMAP, vmin=0, vmax=1, interpolation="nearest")
    base(axes[6])
    overlay(axes[6], np.isfinite(score) & ~retained, "#b544dc", .72)
    overlay(axes[6], retained, "#ff8b22", .75)
    overlay(axes[6], seed & retained, "#00e6e6", .95)
    axes[7].imshow(np.ma.masked_invalid(probability), extent=extent, origin="upper",
                   cmap=SCORE_CMAP, vmin=0, vmax=1, interpolation="nearest")
    for letter, ax in zip("abcdefgh", axes):
        ax.text(.025, .975, f"({letter})", transform=ax.transAxes, va="top", ha="left",
                fontsize=16, color="black",
                bbox=dict(facecolor="white", edgecolor="none", alpha=.94, pad=2.5))

    png = output / "Lubrecht_SAM_refinement_detail.png"
    pdf = output / "Lubrecht_SAM_refinement_detail.pdf"
    fig.savefig(png, dpi=100, facecolor="white")
    fig.savefig(pdf, dpi=160, facecolor="white")
    plt.close(fig)
    actual_center = ((left+right)/2, (bottom+top)/2)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(*actual_center)
    metadata = dict(site=SITE, crs=CRS, bounds_utm=list(bounds),
                    center_utm=list(actual_center), center_longitude_latitude=[lon, lat],
                    png_pixels=[2200, 1400], approximate_window_m=[right-left, top-bottom],
                    panels={
                        "a": "Selected SAM boundaries (red), unsmoothed merged centerlines (cyan)",
                        "b": "Pilot region growth (orange), screened section boundaries (cyan)",
                        "c": "Normalized ExG, (2G-R-B)/(R+G+B)",
                        "d": "VARI, (G-R)/(G+R-B), clipped to [-1,1]",
                        "e": "NGBDI, (G-B)/(G+B)",
                        "f": "Cross-fitted RGB proxy score within screened sections",
                        "g": "Training labels: orange grown wood, cyan retained seed, purple ignored candidate",
                        "h": "Full U-Net wood score from the RGB-refined-label model"},
                    display=dict(index_limits=[[-.4,.4],[-.5,.5],[-.4,.4]],
                                 score_limits=[0,1], index_colors="BrBG centered at zero",
                                 note="Index display values beyond limits are clipped. No labels or scores are changed."))
    (output / "window_and_panels.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print(f"Created {png} and {pdf}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--center-x", type=float, default=CENTER[0])
    parser.add_argument("--center-y", type=float, default=CENTER[1])
    args = parser.parse_args()
    render(args.study_root, args.output, (args.center_x, args.center_y))


if __name__ == "__main__":
    main()
